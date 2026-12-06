#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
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

TEST(Pipeline, DropOldestKeepsOrderAndCountsDrops) {
    // A slow consumer behind a fast producer: with drop_oldest, the producer never waits, and
    // the consumer sees fewer items, still in increasing order. Every item is either consumed
    // or counted as dropped, and the newest one is never lost.
    std::vector<int> received;
    std::size_t dropped = 0;
    rtvm::runPipeline<int>(
        1, counter(200), [](int&) {},
        [&](int&& x, rtvm::PipelineFill fill) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            received.push_back(x);
            dropped = fill.dropped;
            return true;
        },
        /*drop_oldest=*/true);

    ASSERT_FALSE(received.empty());
    EXPECT_LT(received.size(), 200u);   // the producer is far faster: some must be dropped
    for (std::size_t i = 1; i < received.size(); ++i) EXPECT_GT(received[i], received[i - 1]);
    EXPECT_EQ(received.back(), 199);    // the last item is never dropped (nothing comes after it)
    // fill.dropped is read when an item is taken; the last item's count is final.
    EXPECT_EQ(received.size() + dropped, 200u);
}

TEST(Pipeline, DropOldestWithAFastConsumerDropsNothingInTheEnd) {
    // Same items as KeepsEveryItemInOrder, but the producer is slow: no queue is ever full.
    std::vector<int> received;
    rtvm::runPipeline<int>(
        2,
        [i = 0]() mutable -> std::optional<int> {
            if (i == 20) return std::nullopt;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return i++;
        },
        [](int&) {},
        [&](int&& x, rtvm::PipelineFill fill) {
            EXPECT_EQ(fill.dropped, 0u);
            received.push_back(x);
            return true;
        },
        /*drop_oldest=*/true);
    EXPECT_EQ(received.size(), 20u);
}
