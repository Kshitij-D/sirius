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
 */
#pragma once

#include <cstddef>

namespace cucascade::memory {
class memory_space;
}

namespace sirius::memory::budget {

/// SIRIUS_CONTROLLER=1.
bool enabled() noexcept;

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

}  // namespace sirius::memory::budget
