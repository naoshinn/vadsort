#include "hwy/contrib/sort/vqsort.h"
#include "hwy/targets.h"
#define F(T, N) extern "C" void vq_##N(T* p, size_t n) { hwy::VQSort(p, n, hwy::SortAscending()); }
F(uint64_t, u64) F(uint32_t, u32) F(double, f64) F(float, f32)
extern "C" const char* vq_target() { return hwy::TargetName(HWY_STATIC_TARGET); }
