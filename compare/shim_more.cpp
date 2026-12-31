// Other C++ sorts (names starting with p are parallel versions)
#include <algorithm>
#include <functional>
#include <cstddef>
#include <cstdint>
#include "ips4o.hpp"
#include "ips2ra.hpp"
#include "ska_sort.hpp"
#include <boost/sort/spreadsort/integer_sort.hpp>
#include <boost/sort/spreadsort/float_sort.hpp>
static int THREADS = 1;
extern "C" void set_threads(int n) { THREADS = n; }
#define F(T, N) \
    extern "C" void std_##N(T* p, size_t n) { std::sort(p, p + n); } \
    extern "C" void ips4o_##N(T* p, size_t n) { ips4o::sort(p, p + n); } \
    extern "C" void pips4o_##N(T* p, size_t n) { ips4o::parallel::sort(p, p + n, std::less<>{}, THREADS); } \
    extern "C" void ska_##N(T* p, size_t n) { ska_sort(p, p + n); }
F(uint64_t, u64) F(uint32_t, u32) F(double, f64) F(float, f32)
extern "C" void ips2ra_u64(uint64_t* p, size_t n) { ips2ra::sort(p, p + n); }
extern "C" void ips2ra_u32(uint32_t* p, size_t n) { ips2ra::sort(p, p + n); }
extern "C" void pips2ra_u64(uint64_t* p, size_t n) { ips2ra::parallel::sort(p, p + n, [](uint64_t x) { return x; }, THREADS); }
extern "C" void pips2ra_u32(uint32_t* p, size_t n) { ips2ra::parallel::sort(p, p + n, [](uint32_t x) { return x; }, THREADS); }
extern "C" void spread_u64(uint64_t* p, size_t n) { boost::sort::spreadsort::integer_sort(p, p + n); }
extern "C" void spread_u32(uint32_t* p, size_t n) { boost::sort::spreadsort::integer_sort(p, p + n); }
extern "C" void spread_f64(double* p, size_t n) { boost::sort::spreadsort::float_sort(p, p + n); }
extern "C" void spread_f32(float* p, size_t n) { boost::sort::spreadsort::float_sort(p, p + n); }
