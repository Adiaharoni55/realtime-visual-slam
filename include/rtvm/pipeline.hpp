#pragma once

#include <cstddef>
#include <exception>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "rtvm/bounded_queue.hpp"

namespace rtvm {

// How full the two queues were when the consumer took an item (q.size() right after pop).
// q2 almost always empty: the consumer waits for the middle stage (the middle is the
// bottleneck). q2 almost always full: the consumer is the bottleneck.
struct PipelineFill {
    std::size_t q1 = 0;   // produced, waiting for the middle stage
    std::size_t q2 = 0;   // transformed, waiting for the consumer
    std::size_t dropped = 0;   // drop_oldest: items dropped so far, in both queues together
};

namespace detail {

// On every way out of runPipeline (normal end, early stop, exception): closes both queues, so
// a stage blocked in push() or pop() wakes up and exits, then joins every thread.
// A std::thread destroyed while still joinable terminates the program, so this must run
// even when something throws: a destructor does.
template <typename T>
class StopAndJoin {
public:
    StopAndJoin(BoundedQueue<T>& q1, BoundedQueue<T>& q2, std::vector<std::thread>& threads)
        : q1_(q1), q2_(q2), threads_(threads) {}

    ~StopAndJoin() {
        q1_.close();   // harmless if already closed
        q2_.close();
        for (std::thread& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

    StopAndJoin(const StopAndJoin&) = delete;
    StopAndJoin& operator=(const StopAndJoin&) = delete;

private:
    BoundedQueue<T>& q1_;
    BoundedQueue<T>& q2_;
    std::vector<std::thread>& threads_;
};

}  // namespace detail

// Runs three stages at the same time, connected by two bounded queues:
//
//     [produce] --q1--> [transform] --q2--> [consume]
//     own thread        own thread          the calling thread
//
//   produce():                   returns the next item, or std::nullopt when there are no more.
//   transform(T& item):          changes the item in place.
//   consume(T&& item, PipelineFill fill): returns false to stop early.
//
// Items keep their order (each queue is FIFO and each stage is one thread), so consume sees
// exactly the sequence that produce made, as in a plain loop. Throughput is set by the
// slowest stage; the latency of one item is still the sum of all three.
//
// Ownership: an item is moved from stage to stage, never shared. Whatever a stage function
// uses besides the item must be used by that stage only (or be read-only), or it needs a lock.
//
// drop_oldest: a stage never waits for a full queue; the oldest waiting item is dropped
// instead (BoundedQueue::pushDropOldest). For a live source, e.g. a camera: it can't be told to
// wait, and a stale frame is worth less than a fresh one. Then consume sees a subsequence, in
// order. Default: every item is kept, and a stage waits while the next queue is full.
//
// Errors: an exception in any stage stops the pipeline and is rethrown here, on the calling
// thread, after every thread has been joined. If several stages throw, the earliest stage's
// exception wins (a later stage often fails only because of it).
// capacity: of each queue (> 0).
template <typename T, typename Produce, typename Transform, typename Consume>
void runPipeline(std::size_t capacity, Produce produce, Transform transform, Consume consume,
                 bool drop_oldest = false) {
    BoundedQueue<T> q1(capacity);
    BoundedQueue<T> q2(capacity);

    // An exception thrown out of a std::thread's function terminates the program, so each
    // thread catches everything and stores it here. Written by one thread each, and read only
    // after join(), which makes the thread's writes visible: no lock needed.
    std::exception_ptr produce_error;
    std::exception_ptr transform_error;
    std::exception_ptr consume_error;

    {
        std::vector<std::thread> threads;
        threads.reserve(2);
        // Declared before the threads start, so it also runs if starting the second one throws.
        detail::StopAndJoin<T> stop_and_join(q1, q2, threads);

        threads.emplace_back([&] {
            try {
                while (std::optional<T> item = produce()) {
                    const bool pushed = drop_oldest ? q1.pushDropOldest(std::move(*item))
                                                    : q1.push(std::move(*item));
                    if (!pushed) break;   // q1 closed: the consumer stopped
                }
            } catch (...) {
                produce_error = std::current_exception();
            }
            q1.close();   // in every case: the middle stage drains q1, then finishes
        });

        threads.emplace_back([&] {
            try {
                while (std::optional<T> item = q1.pop()) {   // until q1 is closed and drained
                    transform(*item);
                    const bool pushed = drop_oldest ? q2.pushDropOldest(std::move(*item))
                                                    : q2.push(std::move(*item));
                    if (!pushed) break;   // q2 closed: the consumer stopped
                }
            } catch (...) {
                transform_error = std::current_exception();
            }
            q2.close();   // the consumer drains q2, then finishes
            q1.close();   // after an error: wake the producer if it waits on a full q1
        });

        // The consumer runs here, on the calling thread.
        try {
            while (std::optional<T> item = q2.pop()) {
                const PipelineFill fill{q1.size(), q2.size(), q1.dropped() + q2.dropped()};
                if (!consume(std::move(*item), fill)) break;   // stop early
            }
        } catch (...) {
            consume_error = std::current_exception();
        }
    }   // stop_and_join: closes both queues (wakes any blocked stage), joins both threads

    if (produce_error) std::rethrow_exception(produce_error);
    if (transform_error) std::rethrow_exception(transform_error);
    if (consume_error) std::rethrow_exception(consume_error);
}

}  // namespace rtvm
