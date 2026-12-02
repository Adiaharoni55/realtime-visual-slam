#pragma once

#include <chrono>

namespace rtvm {

// Times a block of code: adds the milliseconds between its construction and its destruction
// to `target_ms`. Like Python's `with timer():`, but the end of the block is the end of scope:
//
//     {
//         ScopedTimer t(stats.ms_orb);
//         features = detectOrb(gray);
//     }   // <- elapsed time added to stats.ms_orb here
//
// It adds (+=) rather than assigns, so several timers on the same target sum up (e.g. a stage
// that runs twice in one frame). The target must outlive the timer.
// steady_clock: never jumps (unlike the wall clock, which can be adjusted while running).
class ScopedTimer {
public:
    explicit ScopedTimer(double& target_ms)
        : target_ms_(target_ms), start_(std::chrono::steady_clock::now()) {}

    ~ScopedTimer() {
        target_ms_ += std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start_).count();
    }

    // One timer, one measurement: copying would add the same interval twice.
    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;

private:
    double& target_ms_;
    std::chrono::steady_clock::time_point start_;
};

}  // namespace rtvm
