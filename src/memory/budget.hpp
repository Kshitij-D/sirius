/*
 * One-budget controller for the concurrency study (env-gated, SIRIUS_CONTROLLER=1; off = no change).
 *
 * Today GPU memory is judged by separate counters that never agree: cuCascade accounting, the real
 * pool, the resident ledger, the shared-upload cache and the scheduler's predicted grants. The task
 * gate ignores the cache, the cache ignores what running tasks will still allocate, and the margin
 * guards only cache retention. The controller keeps one view and one margin for all decisions:
 *
 *   used = max(real pool used, resident + predicted working bytes of running tasks)
 *   avail = B - used                 (B = the space limit; resident includes retained cache copies)
 *   invariant: used + M <= B         (M = one adaptive margin)
 *
 *   - task gate: a task dispatches iff est + M <= avail, after first dropping unheld cache copies for
 *     the shortfall; M is ignored when nothing runs (progress);
 *   - cache retention: keep a new copy iff avail >= M (the copy is already counted); no fixed cap;
 *   - pressure (OOM reschedule, downgrade trigger, reservation refused after the gate admitted):
 *     M doubles (at most once per second, up to 16 GiB); it halves after 30 s without pressure
 *     (floor 1 GiB). An OOM drops M bytes of cache; the downgrade monitor drops cache before it
 *     spills working batches.
 *
 * SIRIUS_CONTROLLER=2 (E116 Amendment 2) = all of the above plus a protected cache floor T (start 0):
 *   R1 gate: while other tasks run, a task may drop unheld cache copies only down to T (allowance =
 *      max(0, C_unheld - T)), all or nothing: if the allowance cannot make it fit, nothing is dropped
 *      and the task holds; when nothing runs, any unheld copy may drop (as in mode 1).
 *   R2 retention: unchanged (keep a copy iff avail >= M).
 *   R3 an upload whose key is in the ghost list (copies dropped by the gate or not kept by retention,
 *      FIFO, total bytes <= B) while u >= 1/2 -> T += its bytes. u = bytes uploaded in the last 1 s /
 *      highest 1-s upload bytes seen in the process.
 *   R4 a task held only because of T (it would fit if every unheld copy could drop) while u < 1/2
 *      -> T -= its est, at most once per held task.
 *   R5 pressure -> T /= 2 (M doubles as in mode 1).
 *   Bounds: 0 <= T <= max(0, B - P - M - largest est of the last 60 s), P = resident - retained.
 */
#pragma once

#include <cstddef>
#include <cstdint>

namespace cucascade::memory {
class memory_space;
}

namespace sirius::memory::budget {

/// SIRIUS_CONTROLLER=1 or 2.
bool enabled() noexcept;

/// SIRIUS_CONTROLLER=2: the protected cache floor (rules R1-R5 above) is on.
bool floor_enabled() noexcept;

/// The GPU space the budget governs (called once at startup).
void bind(const cucascade::memory::memory_space* gpu) noexcept;

/// Predicted working bytes of running tasks (the scheduler's grants).
void add_predicted(std::size_t bytes) noexcept;
void sub_predicted(std::size_t bytes) noexcept;

struct view {
  std::size_t limit     = 0;  // B
  std::size_t pool_used = 0;  // real pool bytes in use
  std::size_t resident  = 0;  // ledger resident (pinned + live uploads, incl. retained copies)
  std::size_t retained  = 0;  // retained cache copies (subset of resident)
  std::size_t predicted = 0;  // sum of predicted footprints of running tasks
  std::size_t margin    = 0;  // M
  [[nodiscard]] std::size_t used() const noexcept;
  [[nodiscard]] std::size_t avail() const noexcept;  // B - used, saturating
};

/// Current view (applies the margin decay).
view snapshot() noexcept;

/// Current margin M (applies the decay).
std::size_t margin() noexcept;

/// A pressure event: M doubles (at most once per second). `why`: 'O' OOM, 'D' downgrade, 'R' refusal.
void pressure(char why) noexcept;

/// Task gate: true iff `est` (+ M unless `nothing_running`) fits, dropping unheld cache copies for
/// the shortfall first.
bool make_room(std::size_t est, bool nothing_running) noexcept;

/// Cache retention: true iff a just-uploaded copy (already counted) can stay with M free.
bool may_retain() noexcept;

/// Mode-2 task gate (R1, R4): as make_room, but while other tasks run, unheld cache copies drop only down
/// to the floor T, all or nothing. `lowered` is the task's R4 flag (T is lowered at most once per task).
bool make_room_floor(std::size_t est, bool nothing_running, bool& lowered) noexcept;

/// Mode 2: a cache column of `bytes` was uploaded (`key` = cache key hash): upload-rate meter and R3.
void note_upload(std::uint64_t key, std::size_t bytes) noexcept;

/// Mode 2: a copy was dropped by the gate or not kept by retention: it joins the ghost list.
void note_ghost(std::uint64_t key, std::size_t bytes) noexcept;

}  // namespace sirius::memory::budget
