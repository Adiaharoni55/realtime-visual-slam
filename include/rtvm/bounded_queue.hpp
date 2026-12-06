#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace rtvm {

// A fixed-capacity FIFO queue for passing items between threads.
// `push` waits while it's full, and `pop` waits while it's empty.
// After `close()`, `push` refuses new items, and `pop` still returns the remaining ones
// before it returns empty.
template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(std::size_t capacity) : capacity_(capacity) {
        if (capacity == 0) {
            throw std::invalid_argument("BoundedQueue: capacity must be > 0");
        }
    }

    // No copies: a mutex and condition variables can't be copied, and two copies of a queue
    // that threads share would make no sense.
    BoundedQueue(const BoundedQueue&) = delete;
    BoundedQueue& operator=(const BoundedQueue&) = delete;

    // Adds an item at the back. Waits while the queue is full. Returns false (and drops the
    // item) if the queue is closed, also if it gets closed while waiting.
    // Taken by value: the caller copies or std::moves it in.
    bool push(T item) {
        // unique_lock: wait() must unlock it while sleeping.
        std::unique_lock<std::mutex> lock(mutex_);
        // Sleep until there's room or the queue is closed (the predicate also guards against
        // spurious wakeups, and runs with the lock held).
        not_full_.wait(lock, [&] { return items_.size() < capacity_ || closed_; });
        if (closed_) {
            return false;   // nobody will take it
        }
        items_.push_back(std::move(item));
        not_empty_.notify_one();   // a pop may be sleeping on an empty queue: wake one
        return true;
    }

    // Takes the oldest item. Waits while the queue is empty. Returns std::nullopt only when the
    // queue is closed and empty: items pushed before close() still come out first.
    std::optional<T> pop() {
        // unique_lock: wait() must unlock it while sleeping.
        std::unique_lock<std::mutex> lock(mutex_);
        // Sleep until there's an item or the queue is closed.
        not_empty_.wait(lock, [&] { return !items_.empty() || closed_; });
        if (items_.empty()) {
            return std::nullopt;   // closed and drained: no more items, ever
        }
        // Move the item out first: pop_front() returns nothing.
        T item = std::move(items_.front());
        items_.pop_front();
        not_full_.notify_one();   // a slot is free: wake one waiting push
        return item;
    }

    // After close(), push returns false, pop hands out what's left and then returns empty, and
    // every waiting thread wakes up. Calling it twice is harmless.
    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);   // other threads read closed_ in wait()
            closed_ = true;
        }
        // All waiters, on both sides: each must wake up and see closed_.
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    // How many items are waiting: a snapshot that may be out of date by the time the caller
    // uses it. Fine for tests and logging, but never use it to decide whether to push.
    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);   // mutable mutex: lockable in a const method
        return items_.size();
    }

    // No lock: capacity_ is set in the constructor and never changes.
    std::size_t capacity() const {
        return capacity_;
    }

private:
    // The items waiting to be taken: front = oldest, back = newest.
    std::deque<T> items_;
    // The most items the queue holds at once; push waits while it's full.
    std::size_t capacity_;
    // true after close(): no new items are accepted.
    bool closed_ = false;
    // protects items_ and closed_
    mutable std::mutex mutex_;
    // `pop` waits on it, and `push` signals it
    std::condition_variable not_empty_;
    // `push` waits on it, and `pop` signals it
    std::condition_variable not_full_;
};

} // namespace rtvm