#include "memory/budget.hpp"

#include "memory/resident_ledger.hpp"
#include "memory/shared_uploads.hpp"

#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <unordered_map>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace sirius::memory::budget {
namespace {

using clock = std::chrono::steady_clock;

constexpr std::size_t kGiB       = std::size_t{1} << 30;
constexpr std::size_t kMarginMin = kGiB;
constexpr std::size_t kMarginMax = std::size_t{16} << 30;

struct state {
  std::atomic<const cucascade::memory::memory_space*> gpu{nullptr};
  std::atomic<std::size_t> predicted{0};
  std::mutex mu;  // margin
  std::size_t margin = kMarginMin;
  clock::time_point last_pressure{};
  clock::time_point last_double{};
  std::size_t margin_peak = kMarginMin;
  std::atomic<std::uint64_t> gate_calls{0}, gate_holds{0}, gate_reclaims{0}, gate_reclaimed{0};
  std::atomic<std::uint64_t> retain_ok{0}, retain_skip{0};
  std::atomic<std::uint64_t> p_oom{0}, p_down{0}, p_refuse{0}, doublings{0}, halvings{0};
  // SIRIUS_CONTROLLER=2: protected cache floor T, ghost list, upload-rate meter, recent task estimates.
  std::mutex fmu;
  std::size_t floor     = 0;
  std::size_t floor_max = 0;
  struct ghost_rec {
    std::uint64_t key;
    std::uint64_t seq;
  };
  std::deque<ghost_rec> ghost_q;  // FIFO; entries whose seq no longer matches ghost_map are tombstones
  std::unordered_map<std::uint64_t, std::pair<std::uint64_t, std::size_t>> ghost_map;  // key -> (seq, bytes)
  std::size_t ghost_bytes  = 0;
  std::uint64_t ghost_seq  = 0;
  std::array<std::size_t, 10> bucket{};  // upload bytes per 100 ms, the last 1 s
  long long bucket_tick = -1;
  std::size_t peak_1s   = 0;
  std::deque<std::pair<clock::time_point, std::size_t>> est_win;  // decreasing est, last 60 s
  std::atomic<std::uint64_t> ghost_adds{0}, ghost_hits{0}, r3_raises{0}, r4_lowers{0}, r5_halves{0};
  std::atomic<std::uint64_t> holds_floor{0}, gate_drops{0}, bytes_dropped{0};
};

state* g_state = nullptr;  // leaked on purpose: read from an atexit handler

void print_stats()
{
  if (g_state == nullptr || !enabled()) { return; }
  auto& y = *g_state;
  std::fprintf(stderr,
               "[budget] gate calls=%llu holds=%llu reclaims=%llu reclaimed=%llu retain ok=%llu skip=%llu "
               "pressure oom=%llu down=%llu refuse=%llu doublings=%llu halvings=%llu margin_peak=%zu\n",
               static_cast<unsigned long long>(y.gate_calls.load()),
               static_cast<unsigned long long>(y.gate_holds.load()),
               static_cast<unsigned long long>(y.gate_reclaims.load()),
               static_cast<unsigned long long>(y.gate_reclaimed.load()),
               static_cast<unsigned long long>(y.retain_ok.load()),
               static_cast<unsigned long long>(y.retain_skip.load()),
               static_cast<unsigned long long>(y.p_oom.load()),
               static_cast<unsigned long long>(y.p_down.load()),
               static_cast<unsigned long long>(y.p_refuse.load()),
               static_cast<unsigned long long>(y.doublings.load()),
               static_cast<unsigned long long>(y.halvings.load()), y.margin_peak);
  if (!floor_enabled()) { return; }
  std::size_t t_final = 0, t_max = 0, peak = 0;
  {
    std::lock_guard lk(y.fmu);
    t_final = y.floor;
    t_max   = y.floor_max;
    peak    = y.peak_1s;
  }
  std::fprintf(stderr,
               "[controller2] summary T_final=%zu T_max=%zu ghost_adds=%llu ghost_hits=%llu r3_raises=%llu "
               "r4_lowers=%llu r5_halves=%llu gate_holds_floor=%llu gate_drops=%llu bytes_dropped=%llu "
               "peak_upload_1s=%zu\n",
               t_final, t_max, static_cast<unsigned long long>(y.ghost_adds.load()),
               static_cast<unsigned long long>(y.ghost_hits.load()),
               static_cast<unsigned long long>(y.r3_raises.load()),
               static_cast<unsigned long long>(y.r4_lowers.load()),
               static_cast<unsigned long long>(y.r5_halves.load()),
               static_cast<unsigned long long>(y.holds_floor.load()),
               static_cast<unsigned long long>(y.gate_drops.load()),
               static_cast<unsigned long long>(y.bytes_dropped.load()), peak);
}

state& S()
{
  static state* s = [] {
    g_state = new state;
    std::atexit(print_stats);
    return g_state;
  }();
  return *s;
}

std::size_t real_pool_used(const cucascade::memory::memory_space* gpu) noexcept
{
  if (gpu == nullptr) { return 0; }
  auto const* mr = gpu->get_memory_resource_of<cucascade::memory::Tier::GPU>();
  if (mr == nullptr) { return 0; }
  auto upstream = mr->get_upstream_resource();
  if (auto* amr = ::cuda::mr::resource_cast<rmm::mr::cuda_async_memory_resource>(&upstream)) {
    std::uint64_t u = 0;
    cudaMemPoolGetAttribute(amr->pool_handle(), cudaMemPoolAttrUsedMemCurrent, &u);
    return static_cast<std::size_t>(u);
  }
  return mr->get_total_allocated_bytes();
}

// Caller holds s.mu.
std::size_t margin_locked(state& s) noexcept
{
  auto const now = clock::now();
  if (s.margin > kMarginMin && now - s.last_pressure > std::chrono::seconds(30)) {
    s.margin /= 2;
    s.last_pressure = now;
    s.halvings.fetch_add(1, std::memory_order_relaxed);
  }
  return s.margin;
}

// SIRIUS_CONTROLLER: 0 off, 1 one budget (s30), 2 one budget + protected cache floor (s31).
int mode() noexcept
{
  static int const m = [] {
    auto const* e = std::getenv("SIRIUS_CONTROLLER");
    if (e != nullptr && *e == '1') { return 1; }
    if (e != nullptr && *e == '2') { return 2; }
    return 0;
  }();
  return m;
}

// Caller holds s.fmu. Moves the 100 ms buckets to `now`; returns the bytes uploaded in the last 1 s.
std::size_t meter_locked(state& s, clock::time_point now) noexcept
{
  auto const tick =
    static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() / 100);
  if (s.bucket_tick < 0 || tick - s.bucket_tick >= static_cast<long long>(s.bucket.size())) {
    s.bucket.fill(0);
  } else {
    for (long long t = s.bucket_tick + 1; t <= tick; ++t) { s.bucket[static_cast<std::size_t>(t) % s.bucket.size()] = 0; }
  }
  if (tick > s.bucket_tick) { s.bucket_tick = tick; }
  std::size_t sum = 0;
  for (auto b : s.bucket) { sum += b; }
  return sum;
}

// Caller holds s.fmu. u >= 1/2 (u = last-1 s upload bytes / highest 1-s upload bytes seen).
bool busy_locked(state& s, std::size_t last_1s) noexcept { return s.peak_1s > 0 && 2 * last_1s >= s.peak_1s; }

// Caller holds s.fmu. Largest task estimate of the last 60 s (gate calls).
std::size_t max_est_locked(state& s, clock::time_point now) noexcept
{
  while (!s.est_win.empty() && now - s.est_win.front().first > std::chrono::seconds(60)) { s.est_win.pop_front(); }
  return s.est_win.empty() ? 0 : s.est_win.front().second;
}

// Upper bound of T: max(0, B - P - M - largest est of the last 60 s), P = resident - retained.
std::size_t floor_bound(view const& v, std::size_t max_est) noexcept
{
  auto const p   = v.resident > v.retained ? v.resident - v.retained : 0;
  auto const sub = p + v.margin + max_est;
  return v.limit > sub ? v.limit - sub : 0;
}

}  // namespace

bool enabled() noexcept
{
  static bool const on = [] {
    bool const v = mode() != 0;
    if (v) {
      std::fprintf(stderr, "[budget] one-budget controller on: margin %zu..%zu, x2 per pressure (<= 1/s), /2 per 30 s quiet\n",
                   kMarginMin, kMarginMax);
    }
    if (mode() == 2) {
      std::fprintf(stderr, "[budget] mode 2: protected cache floor T (R1 all-or-nothing gate, R3 ghost hit at u>=1/2 "
                           "raises T, R4 floor-only hold at u<1/2 lowers T, R5 pressure halves T)\n");
    }
    return v;
  }();
  return on;
}

bool floor_enabled() noexcept { return enabled() && mode() == 2; }

void bind(const cucascade::memory::memory_space* gpu) noexcept
{
  const cucascade::memory::memory_space* expected = nullptr;
  S().gpu.compare_exchange_strong(expected, gpu);
}

void add_predicted(std::size_t bytes) noexcept { S().predicted.fetch_add(bytes, std::memory_order_relaxed); }

void sub_predicted(std::size_t bytes) noexcept
{
  auto& p  = S().predicted;
  auto cur = p.load(std::memory_order_relaxed);
  while (!p.compare_exchange_weak(cur, cur - std::min(cur, bytes), std::memory_order_relaxed)) {}
}

std::size_t view::used() const noexcept
{
  auto const pred = resident + predicted;
  return std::max(pool_used, pred < resident ? resident : pred);
}

std::size_t view::avail() const noexcept
{
  auto const u = used();
  return limit > u ? limit - u : 0;
}

view snapshot() noexcept
{
  auto& s       = S();
  auto const* g = s.gpu.load(std::memory_order_acquire);
  view v;
  v.limit     = g ? g->get_max_memory() : 0;
  v.pool_used = real_pool_used(g);
  v.resident  = g ? resident_bytes(g) : 0;
  v.retained  = retained_bytes();
  v.predicted = s.predicted.load(std::memory_order_relaxed);
  {
    std::lock_guard lk(s.mu);
    v.margin = margin_locked(s);
  }
  return v;
}

std::size_t margin() noexcept
{
  auto& s = S();
  std::lock_guard lk(s.mu);
  return margin_locked(s);
}

void pressure(char why) noexcept
{
  auto& s = S();
  switch (why) {
    case 'O': s.p_oom.fetch_add(1, std::memory_order_relaxed); break;
    case 'D': s.p_down.fetch_add(1, std::memory_order_relaxed); break;
    default: s.p_refuse.fetch_add(1, std::memory_order_relaxed); break;
  }
  {
    std::lock_guard lk(s.mu);
    auto const now  = clock::now();
    s.last_pressure = now;
    if (now - s.last_double >= std::chrono::seconds(1) && s.margin < kMarginMax) {
      s.margin      = std::min(s.margin * 2, kMarginMax);
      s.last_double = now;
      s.margin_peak = std::max(s.margin_peak, s.margin);
      s.doublings.fetch_add(1, std::memory_order_relaxed);
    }
  }
  if (floor_enabled()) {  // R5
    std::lock_guard lk(s.fmu);
    s.floor /= 2;
    s.r5_halves.fetch_add(1, std::memory_order_relaxed);
  }
}

bool make_room(std::size_t est, bool nothing_running) noexcept
{
  auto& s = S();
  s.gate_calls.fetch_add(1, std::memory_order_relaxed);
  auto const v    = snapshot();
  auto const need = est + (nothing_running ? 0 : v.margin);
  auto const a    = v.avail();
  if (a >= need) { return true; }
  std::size_t freed = 0;
  if (v.retained > 0) {
    freed = reclaim_retained(need - a);
    if (freed > 0) {
      s.gate_reclaims.fetch_add(1, std::memory_order_relaxed);
      s.gate_reclaimed.fetch_add(freed, std::memory_order_relaxed);
    }
  }
  if (nothing_running || a + freed >= need) { return true; }
  s.gate_holds.fetch_add(1, std::memory_order_relaxed);
  return false;
}

bool may_retain() noexcept
{
  auto& s      = S();
  auto const v = snapshot();
  if (v.avail() >= v.margin) {
    s.retain_ok.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  s.retain_skip.fetch_add(1, std::memory_order_relaxed);
  return false;
}

bool make_room_floor(std::size_t est, bool nothing_running, bool& lowered) noexcept
{
  auto& s = S();
  s.gate_calls.fetch_add(1, std::memory_order_relaxed);
  auto const now = clock::now();
  {
    std::lock_guard lk(s.fmu);  // recent estimates (bound of T)
    while (!s.est_win.empty() && s.est_win.back().second <= est) { s.est_win.pop_back(); }
    s.est_win.emplace_back(now, est);
  }
  auto const v    = snapshot();
  auto const need = est + (nothing_running ? 0 : v.margin);
  auto const a    = v.avail();
  if (a >= need) { return true; }
  auto const shortfall = need - a;
  auto note_drop       = [&](std::size_t freed) {
    if (freed == 0) { return; }
    s.gate_reclaims.fetch_add(1, std::memory_order_relaxed);
    s.gate_reclaimed.fetch_add(freed, std::memory_order_relaxed);
    s.gate_drops.fetch_add(1, std::memory_order_relaxed);
    s.bytes_dropped.fetch_add(freed, std::memory_order_relaxed);
  };
  std::size_t unheld = 0;
  if (nothing_running) {  // progress: any unheld copy may drop (as mode 1)
    if (v.retained > 0) { note_drop(reclaim_retained_above(shortfall, 0, false, unheld)); }
    return true;
  }
  if (v.retained == 0) {
    s.gate_holds.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  std::size_t floor = 0;
  {
    std::lock_guard lk(s.fmu);
    s.floor = std::min(s.floor, floor_bound(v, max_est_locked(s, now)));
    floor   = s.floor;
  }
  auto freed = reclaim_retained_above(shortfall, floor, true, unheld);  // R1: all or nothing
  if (freed > 0) {  // freed < shortfall only if a copy gained a holder during the drop (then hold)
    note_drop(freed);
    if (freed >= shortfall) { return true; }
    s.gate_holds.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  if (unheld >= shortfall) {  // held only because of T
    s.holds_floor.fetch_add(1, std::memory_order_relaxed);
    bool lowered_now = false;
    if (!lowered) {
      std::lock_guard lk(s.fmu);
      if (!busy_locked(s, meter_locked(s, now))) {  // R4: the link is not busy, concurrency is worth more
        s.floor     = s.floor > est ? s.floor - est : 0;
        floor       = s.floor;
        lowered     = true;
        lowered_now = true;
        s.r4_lowers.fetch_add(1, std::memory_order_relaxed);
      }
    }
    if (lowered_now) {  // R1 again with the lowered floor
      freed = reclaim_retained_above(shortfall, floor, true, unheld);
      if (freed > 0) {
        note_drop(freed);
        if (freed >= shortfall) { return true; }
      }
    }
  }
  s.gate_holds.fetch_add(1, std::memory_order_relaxed);
  return false;
}

void note_upload(std::uint64_t key, std::size_t bytes) noexcept
{
  if (!floor_enabled()) { return; }
  auto& s        = S();
  auto const now = clock::now();
  bool raise     = false;
  {
    std::lock_guard lk(s.fmu);
    meter_locked(s, now);
    s.bucket[static_cast<std::size_t>(s.bucket_tick) % s.bucket.size()] += bytes;
    std::size_t last = 0;
    for (auto b : s.bucket) { last += b; }
    s.peak_1s = std::max(s.peak_1s, last);
    auto it   = s.ghost_map.find(key);
    if (it == s.ghost_map.end()) { return; }
    s.ghost_bytes -= std::min(s.ghost_bytes, it->second.second);
    s.ghost_map.erase(it);  // its queue entry is now a tombstone
    s.ghost_hits.fetch_add(1, std::memory_order_relaxed);
    raise = busy_locked(s, last);
  }
  if (!raise) { return; }
  auto const v = snapshot();  // R3: outside fmu (the view takes other locks)
  std::lock_guard lk(s.fmu);
  s.floor     = std::min(s.floor + bytes, floor_bound(v, max_est_locked(s, now)));
  s.floor_max = std::max(s.floor_max, s.floor);
  s.r3_raises.fetch_add(1, std::memory_order_relaxed);
}

void note_ghost(std::uint64_t key, std::size_t bytes) noexcept
{
  if (!floor_enabled()) { return; }
  auto& s       = S();
  auto const* g = s.gpu.load(std::memory_order_acquire);
  auto const b  = g ? g->get_max_memory() : 0;
  std::lock_guard lk(s.fmu);
  if (auto it = s.ghost_map.find(key); it != s.ghost_map.end()) {  // re-dropped: newest position
    s.ghost_bytes -= std::min(s.ghost_bytes, it->second.second);
    s.ghost_map.erase(it);
  }
  auto const seq = ++s.ghost_seq;
  s.ghost_q.push_back(state::ghost_rec{key, seq});
  s.ghost_map[key] = {seq, bytes};
  s.ghost_bytes += bytes;
  s.ghost_adds.fetch_add(1, std::memory_order_relaxed);
  while (!s.ghost_q.empty()) {  // FIFO, total bytes <= B; tombstones at the front are discarded
    auto const r = s.ghost_q.front();
    auto it      = s.ghost_map.find(r.key);
    bool const live = it != s.ghost_map.end() && it->second.first == r.seq;
    if (live && s.ghost_bytes <= b) { break; }
    s.ghost_q.pop_front();
    if (live) {
      s.ghost_bytes -= std::min(s.ghost_bytes, it->second.second);
      s.ghost_map.erase(it);
    }
  }
}

}  // namespace sirius::memory::budget
