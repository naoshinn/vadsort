// x86-simd-sort (header-only version). -march decides the instruction set
#include <cstddef>
#include <cstdint>
#include "x86simdsort-static-incl.h"
#define F(T, N) extern "C" void XSS_NAME(N)(T* p, size_t n) { x86simdsortStatic::qsort(p, n, false, false); }
#define CAT2(a, b) a##_##b
#define CAT(a, b) CAT2(a, b)
#define XSS_NAME(N) CAT(PREFIX, N)
F(uint64_t, u64) F(uint32_t, u32) F(double, f64) F(float, f32)
