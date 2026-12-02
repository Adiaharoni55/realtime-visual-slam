#include <gtest/gtest.h>

#include <chrono>
#include <thread>

#include "rtvm/timing.hpp"

using namespace std::chrono_literals;

// Timing tests are flaky on a busy machine (CI, sanitizers): sleep_for waits *at least* the
// given time, so the lower bound is tight, but the upper bound is loose.

TEST(ScopedTimer, AddsElapsedTimeOnDestruction) {
    double ms = 0.0;
    {
        rtvm::ScopedTimer t(ms);
        std::this_thread::sleep_for(10ms);
        EXPECT_EQ(ms, 0.0);   // nothing added while the timer is alive
    }
    EXPECT_GE(ms, 9.5);
    EXPECT_LT(ms, 100.0);
}

TEST(ScopedTimer, TwoTimersOnTheSameTargetAddUp) {
    double ms = 0.0;
    {
        rtvm::ScopedTimer t(ms);
        std::this_thread::sleep_for(10ms);
    }
    {
        rtvm::ScopedTimer t(ms);
        std::this_thread::sleep_for(10ms);
    }
    EXPECT_GE(ms, 19.5);
    EXPECT_LT(ms, 200.0);
}

TEST(ScopedTimer, KeepsWhatTheTargetAlreadyHeld) {
    double ms = 1000.0;
    { rtvm::ScopedTimer t(ms); }
    EXPECT_GE(ms, 1000.0);
    EXPECT_LT(ms, 1100.0);
}
