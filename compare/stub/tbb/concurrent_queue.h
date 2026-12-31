// Stand-in for TBB's concurrent_queue (a plain queue with a mutex). Only used to hand out work
#pragma once
#include <mutex>
#include <queue>
namespace tbb {
template <class T> struct concurrent_queue {
    std::queue<T> q;
    mutable std::mutex m;
    using L = std::lock_guard<std::mutex>;
    template <class U> void push(U&& x) { L l(m); q.push(static_cast<U&&>(x)); }
    template <class... A> void emplace(A&&... a) { L l(m); q.emplace(static_cast<A&&>(a)...); }
    bool try_pop(T& x) { L l(m); if (q.empty()) return false; x = std::move(q.front()); q.pop(); return true; }
    bool empty() const { L l(m); return q.empty(); }
    size_t unsafe_size() const { L l(m); return q.size(); }
};
}
