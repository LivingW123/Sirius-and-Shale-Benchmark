// Minimal stand-in for boost::circular_buffer (only the API used by Shale's
// node.cpp: set_capacity, push_back, push_back(), front, back, pop_front,
// iteration). Backed by std::deque; overwrites oldest element when full,
// matching boost semantics.
#pragma once
#include <deque>
#include <cstddef>

namespace boost {
template <class T>
class circular_buffer {
   std::deque<T> q_;
   size_t cap_ = 0;
 public:
   void set_capacity(size_t c) { cap_ = c; while (cap_ && q_.size() > cap_) q_.pop_front(); }
   void push_back(const T& v) { if (cap_ && q_.size() == cap_) q_.pop_front(); q_.push_back(v); }
   void push_back() { if (cap_ && q_.size() == cap_) q_.pop_front(); q_.emplace_back(); }
   T& front() { return q_.front(); }
   T& back() { return q_.back(); }
   void pop_front() { q_.pop_front(); }
   size_t size() const { return q_.size(); }
   bool empty() const { return q_.empty(); }
   auto begin() { return q_.begin(); }
   auto end() { return q_.end(); }
   auto begin() const { return q_.begin(); }
   auto end() const { return q_.end(); }
};
}  // namespace boost
