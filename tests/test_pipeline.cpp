#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "rtvm/pipeline.hpp"

// runPipeline with fake stages (numbers instead of images). These are the bugs that are hard
// to find in a real run: lost or reordered items, an error that vanishes or kills the
// program, and a shutdown that hangs. A hang shows up as a test that never finishes.

namespace {

// A producer that counts 0, 1, 2, ... up to n (exclusive); n < 0 = never stops.
auto counter(int n) {
    return [i = 0, n]() mutable -> std::optional<int> {
        if (n >= 0 && i >= n) return std::nullopt;
        return i++;
    };
}

}  // namespace

TEST(Pipeline, KeepsEveryItemInOrder) {
    std::vector<int> received;
    rtvm::runPipeline<int>(
        2, counter(1000),
        [](int& x) { x *= 10; },
        [&](int&& x, rtvm::PipelineFill fill) {
            EXPECT_LE(fill.q1, 2u);
            EXPECT_LE(fill.q2, 2u);
            received.push_back(x);
            return true;
        });

    ASSERT_EQ(received.size(), 1000u);
    for (int i = 0; i < 1000; ++i) {
        EXPECT_EQ(received[i], 10 * i);
    }
}

TEST(Pipeline, NoItems) {
    int consumed = 0;
    rtvm::runPipeline<int>(
        4, counter(0), [](int&) {},
        [&](int&&, rtvm::PipelineFill) { ++consumed; return true; });
    EXPECT_EQ(consumed, 0);
}

TEST(Pipeline, MovesItemsWithoutCopying) {
    // unique_ptr can only be moved: compiles only if every stage hands the item on with a move.
    int next = 0;
    std::vector<int> received;
    rtvm::runPipeline<std::unique_ptr<int>>(
        2,
        [&]() -> std::optional<std::unique_ptr<int>> {
            if (next == 5) return std::nullopt;
            return std::make_unique<int>(next++);
        },
        [](std::unique_ptr<int>& p) { *p += 100; },
        [&](std::unique_ptr<int>&& p, rtvm::PipelineFill) {
            received.push_back(*p);
            return true;
        });
    EXPECT_EQ(received, (std::vector<int>{100, 101, 102, 103, 104}));
}

TEST(Pipeline, StopsEarlyWithoutHanging) {
    // The producer never ends on its own, so it's blocked on a full q1 when the consumer
    // stops: only closing the queues gets it out.
    int consumed = 0;
    rtvm::runPipeline<int>(
        2, counter(-1), [](int&) {},
        [&](int&&, rtvm::PipelineFill) { return ++consumed < 5; });
    EXPECT_EQ(consumed, 5);
}

TEST(Pipeline, ErrorInProducerReachesCaller) {
    int consumed = 0;
    auto produce = [i = 0]() mutable -> std::optional<int> {
        if (i == 50) throw std::runtime_error("load failed");
        return i++;
    };
    EXPECT_THROW(rtvm::runPipeline<int>(
                     2, produce, [](int&) {},
                     [&](int&&, rtvm::PipelineFill) { ++consumed; return true; }),
                 std::runtime_error);
    EXPECT_EQ(consumed, 50);   // everything produced before the error still went through
}

TEST(Pipeline, ErrorInMiddleStageReachesCaller) {
    // The producer never ends: the error must also stop it, not just the consumer.
    try {
        rtvm::runPipeline<int>(
            2, counter(-1),
            [](int& x) { if (x == 20) throw std::runtime_error("segmentation failed"); },
            [](int&&, rtvm::PipelineFill) { return true; });
        FAIL() << "expected an exception";
    } catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "segmentation failed");   // the original exception, unchanged
    }
}

TEST(Pipeline, ErrorInConsumerReachesCaller) {
    EXPECT_THROW(rtvm::runPipeline<int>(
                     2, counter(-1), [](int&) {},
                     [](int&& x, rtvm::PipelineFill) {
                         if (x == 10) throw std::logic_error("tracking failed");
                         return true;
                     }),
                 std::logic_error);
}

TEST(Pipeline, RepeatedRunsDontHang) {
    // Start and stop many small pipelines: shutdown races show up as a rare hang or crash.
    for (int run = 0; run < 200; ++run) {
        int consumed = 0;
        rtvm::runPipeline<int>(
            1, counter(-1), [](int&) {},
            [&](int&&, rtvm::PipelineFill) { return ++consumed < run % 7 + 1; });
        ASSERT_EQ(consumed, run % 7 + 1);
    }
}
