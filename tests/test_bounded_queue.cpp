#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

#include "rtvm/bounded_queue.hpp"

using namespace std::chrono_literals;

// The waiting tests sleep ~50 ms and then check that the other thread is still blocked.
// "Still blocked after 50 ms" can't prove it would block forever, but a queue that doesn't
// wait at all fails these checks every time. Every thread is joined before its test ends: a
// std::thread destroyed without join() terminates the program.

// ---- One thread: the queue's logic ----

TEST(BoundedQueue, KeepsFifoOrder) {
    rtvm::BoundedQueue<int> q(3);
    EXPECT_TRUE(q.push(1));
    EXPECT_TRUE(q.push(2));
    EXPECT_TRUE(q.push(3));
    EXPECT_EQ(q.size(), 3u);
    EXPECT_EQ(q.capacity(), 3u);

    EXPECT_EQ(q.pop(), 1);
    EXPECT_EQ(q.pop(), 2);
    EXPECT_EQ(q.pop(), 3);
    EXPECT_EQ(q.size(), 0u);
}

TEST(BoundedQueue, ZeroCapacityThrows) {
    // A queue that can hold nothing would make every push wait forever.
    EXPECT_THROW(rtvm::BoundedQueue<int>(0), std::invalid_argument);
}

TEST(BoundedQueue, DrainsAfterClose) {
    // Items pushed before close() still come out; only then does pop return "no more".
    rtvm::BoundedQueue<int> q(4);
    q.push(1);
    q.push(2);
    q.close();

    EXPECT_EQ(q.pop(), 1);
    EXPECT_EQ(q.pop(), 2);
    EXPECT_EQ(q.pop(), std::nullopt);
    EXPECT_EQ(q.pop(), std::nullopt);   // and stays that way
}

TEST(BoundedQueue, PushAfterCloseFails) {
    rtvm::BoundedQueue<int> q(4);
    q.close();
    q.close();   // twice is harmless
    EXPECT_FALSE(q.push(1));
    EXPECT_EQ(q.size(), 0u);
}

TEST(BoundedQueue, MovesItemsWithoutCopying) {
    // unique_ptr can only be moved: this compiles only if push and pop std::move the item.
    rtvm::BoundedQueue<std::unique_ptr<int>> q(2);
    EXPECT_TRUE(q.push(std::make_unique<int>(7)));

    std::optional<std::unique_ptr<int>> item = q.pop();
    ASSERT_TRUE(item.has_value());
    ASSERT_NE(*item, nullptr);
    EXPECT_EQ(**item, 7);
}

TEST(BoundedQueue, TryPopReturnsAtOnceWhenEmpty) {
    rtvm::BoundedQueue<int> q(2);
    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(q.tryPop(), std::nullopt);   // a version that waits would hang here
    EXPECT_LT(std::chrono::steady_clock::now() - start, 50ms);
}

TEST(BoundedQueue, TryPopTakesTheOldestItem) {
    rtvm::BoundedQueue<int> q(2);
    q.push(1);
    q.push(2);
    EXPECT_EQ(q.tryPop(), 1);
    EXPECT_EQ(q.tryPop(), 2);
    EXPECT_EQ(q.tryPop(), std::nullopt);
}

TEST(BoundedQueue, TryPopAfterClose) {
    // Like pop(): items pushed before close() still come out.
    rtvm::BoundedQueue<int> q(2);
    q.push(1);
    q.close();
    EXPECT_EQ(q.tryPop(), 1);
    EXPECT_EQ(q.tryPop(), std::nullopt);
}

TEST(BoundedQueue, TryPopFreesASlotForAWaitingPush) {
    // tryPop must notify not_full_ like pop(), or a producer waiting on a full queue sleeps on.
    rtvm::BoundedQueue<int> q(1);
    q.push(1);   // now full
    std::thread producer([&] { q.push(2); });   // blocks until a slot frees up
    std::this_thread::sleep_for(50ms);
    EXPECT_EQ(q.tryPop(), 1);
    producer.join();   // hangs here if tryPop() didn't wake it
    EXPECT_EQ(q.tryPop(), 2);
}

TEST(BoundedQueue, PushDropOldestDropsTheOldestWhenFull) {
    rtvm::BoundedQueue<int> q(2);
    EXPECT_TRUE(q.pushDropOldest(1));
    EXPECT_TRUE(q.pushDropOldest(2));
    EXPECT_EQ(q.dropped(), 0u);
    EXPECT_TRUE(q.pushDropOldest(3));   // full: 1 goes
    EXPECT_EQ(q.dropped(), 1u);
    EXPECT_EQ(q.size(), 2u);
    EXPECT_EQ(q.pop(), 2);
    EXPECT_EQ(q.pop(), 3);
}

TEST(BoundedQueue, PushDropOldestNeverWaits) {
    rtvm::BoundedQueue<int> q(1);
    q.push(1);   // full
    const auto start = std::chrono::steady_clock::now();
    for (int i = 2; i <= 100; ++i) {
        q.pushDropOldest(i);   // push() would wait here forever
    }
    EXPECT_LT(std::chrono::steady_clock::now() - start, 50ms);
    EXPECT_EQ(q.dropped(), 99u);
    EXPECT_EQ(q.pop(), 100);   // only the newest is left
}

TEST(BoundedQueue, PushDropOldestAfterCloseFails) {
    rtvm::BoundedQueue<int> q(1);
    q.push(1);
    q.close();
    EXPECT_FALSE(q.pushDropOldest(2));
    EXPECT_EQ(q.dropped(), 0u);   // refused, so nothing was dropped to make room
    EXPECT_EQ(q.pop(), 1);
    EXPECT_EQ(q.pop(), std::nullopt);
}

// ---- Two threads: waiting and waking ----

TEST(BoundedQueue, PopWaitsForPush) {
    rtvm::BoundedQueue<int> q(2);
    std::atomic<bool> done{false};   // atomic: written by one thread, read by another
    std::optional<int> result;       // read only after join(), which synchronizes

    std::thread consumer([&] {
        result = q.pop();            // the queue is empty: blocks
        done = true;
    });

    std::this_thread::sleep_for(50ms);
    EXPECT_FALSE(done);              // still waiting for an item

    q.push(42);                      // wakes it
    consumer.join();
    EXPECT_TRUE(done);
    EXPECT_EQ(result, 42);
}

TEST(BoundedQueue, PushWaitsWhenFull) {
    rtvm::BoundedQueue<int> q(2);
    std::atomic<int> pushed{0};

    std::thread producer([&] {
        for (int i = 1; i <= 3; ++i) {
            q.push(i);               // the third push blocks: the queue holds 2
            ++pushed;
        }
    });

    std::this_thread::sleep_for(50ms);
    EXPECT_EQ(pushed, 2);            // the third push is still waiting
    EXPECT_EQ(q.size(), 2u);

    EXPECT_EQ(q.pop(), 1);           // frees a slot: the third push completes
    producer.join();
    EXPECT_EQ(pushed, 3);
    EXPECT_EQ(q.pop(), 2);
    EXPECT_EQ(q.pop(), 3);
}

TEST(BoundedQueue, CloseWakesWaitingPop) {
    rtvm::BoundedQueue<int> q(2);
    std::atomic<bool> done{false};
    std::optional<int> result = 99;  // anything but nullopt, to see that pop overwrote it

    std::thread consumer([&] {
        result = q.pop();            // empty: blocks until close()
        done = true;
    });

    std::this_thread::sleep_for(50ms);
    EXPECT_FALSE(done);

    q.close();                       // without notify_all in close(), join() hangs here
    consumer.join();
    EXPECT_EQ(result, std::nullopt);
}

TEST(BoundedQueue, CloseWakesWaitingPush) {
    rtvm::BoundedQueue<int> q(1);
    q.push(1);                       // now full
    std::atomic<bool> done{false};
    bool accepted = true;            // read only after join()

    std::thread producer([&] {
        accepted = q.push(2);        // full: blocks until close()
        done = true;
    });

    std::this_thread::sleep_for(50ms);
    EXPECT_FALSE(done);

    q.close();
    producer.join();
    EXPECT_FALSE(accepted);          // refused: the queue closed while it waited
    EXPECT_EQ(q.pop(), 1);           // the item from before close() is still there
    EXPECT_EQ(q.pop(), std::nullopt);
}

TEST(BoundedQueue, PushDropOldestWakesWaitingPop) {
    rtvm::BoundedQueue<int> q(1);
    std::optional<int> result;   // read only after join()
    std::thread consumer([&] { result = q.pop(); });   // empty: blocks
    std::this_thread::sleep_for(50ms);
    q.pushDropOldest(7);   // without notify_one, join() hangs here
    consumer.join();
    EXPECT_EQ(result, 7);
}

// ---- Many threads: nothing lost, nothing duplicated ----

TEST(BoundedQueue, StressTwoProducersTwoConsumers) {
    static constexpr int kProducers = 2;
    static constexpr int kConsumers = 2;
    static constexpr int kPerProducer = 10000;
    // Small capacity: producers and consumers block on each other thousands of times.
    rtvm::BoundedQueue<int> q(8);

    // Producer p pushes p * kPerProducer + 0, 1, 2, ...: every value is unique, and its
    // producer is value / kPerProducer.
    std::vector<std::thread> producers;
    for (int p = 0; p < kProducers; ++p) {
        producers.emplace_back([&q, p] {
            for (int i = 0; i < kPerProducer; ++i) {
                q.push(p * kPerProducer + i);
            }
        });
    }

    // Each consumer writes only its own vector: no sharing between them, so no lock needed.
    // The vectors are created before any thread starts, so they don't move while in use.
    std::vector<std::vector<int>> received(kConsumers);
    std::vector<std::thread> consumers;
    for (int c = 0; c < kConsumers; ++c) {
        consumers.emplace_back([&q, &mine = received[c]] {
            while (std::optional<int> item = q.pop()) {   // until closed and drained
                mine.push_back(*item);
                // Reads items_ while the other threads push and pop: under ThreadSanitizer,
                // this reports a data race if size() forgets its lock. (The result must be
                // used: the optimizer deletes a read whose value is thrown away.)
                EXPECT_LE(q.size(), q.capacity());
            }
        });
    }

    for (std::thread& t : producers) t.join();
    q.close();   // only after every producer is done, or their last pushes would be refused
    for (std::thread& t : consumers) t.join();

    // Every value exactly once: sorted, all values together must be 0, 1, ..., N-1.
    std::vector<int> all;
    long long sum = 0;
    for (const std::vector<int>& mine : received) {
        all.insert(all.end(), mine.begin(), mine.end());
        for (int v : mine) sum += v;
    }
    const int n = kProducers * kPerProducer;
    ASSERT_EQ(static_cast<int>(all.size()), n);   // none lost
    std::sort(all.begin(), all.end());
    std::vector<int> expected(n);
    std::iota(expected.begin(), expected.end(), 0);
    EXPECT_EQ(all, expected);                      // none duplicated or changed
    EXPECT_EQ(sum, static_cast<long long>(n) * (n - 1) / 2);

    // FIFO across threads: one consumer sees each producer's values in increasing order.
    for (const std::vector<int>& mine : received) {
        std::vector<int> last(kProducers, -1);
        for (int v : mine) {
            const int p = v / kPerProducer;
            EXPECT_GT(v, last[p]);
            last[p] = v;
        }
    }
}
