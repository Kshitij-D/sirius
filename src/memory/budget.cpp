#include "memory/budget.hpp"

#include "memory/resident_ledger.hpp"
#include "memory/shared_uploads.hpp"

#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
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

}  // namespace

bool enabled() noexcept
{
  static bool const on = [] {
    auto const* e = std::getenv("SIRIUS_CONTROLLER");
    bool const v  = e != nullptr && *e == '1';
    if (v) {
      std::fprintf(stderr, "[budget] one-budget controller on: margin %zu..%zu, x2 per pressure (<= 1/s), /2 per 30 s quiet\n",
                   kMarginMin, kMarginMax);
    }
    return v;
  }();
  return on;
}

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

}  // namespace sirius::memory::budget
