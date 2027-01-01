//! Fast sorting for primitive numeric types. Use [`sort`] normally, or [`sort_parallel`] to use all cores.
//!
//! Code paths of [`sort_quick`]:
//!
//! * AVX-512F: in-place vectorized quicksort + sorting networks (no allocation)
//! * AVX2: the same design with 256-bit vectors. 64-bit types are split only down to about 2,000 elements and finished by tana sort on the stack
//! * Neither: LSD radix sort for 512 to 2^20 elements of 32-bit types (O(n) working memory), `sort_unstable` otherwise
//!
//! The worst case is O(n log n) (falls back to `sort_unstable` if the recursion gets too deep).

pub mod hybrid;
mod tana;
pub mod radix;
#[macro_use]
pub mod networks;
#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
pub mod avx512;
#[cfg(target_arch = "x86_64")]
mod rank;

mod sealed {
    pub trait Sealed {}
}

/// Types that [`sort`] and friends can sort. Floating-point numbers use the order of `total_cmp`.
pub trait Key: Copy + sealed::Sealed {
    fn sort_quick_slice(v: &mut [Self]);
    fn sort_slice(v: &mut [Self]);
    fn sort_parallel_slice(v: &mut [Self], threads: usize);
}

/// Sorts in ascending order without allocating (except without SIMD). Same result as `v.sort_unstable()` (`total_cmp` for floating point).
/// For 64-bit types on AVX2, uses roughly 50 KB of stack.
#[inline]
pub fn sort_quick<T: Key>(v: &mut [T]) {
    T::sort_quick_slice(v)
}

/// Sorts in ascending order. Same result as [`sort_quick`]. Allocates working memory (about 1.8 MB + 0.4% of the input).
/// If a sorted prefix gets merged, it also needs as much memory as the rest of the input.
/// Pays off for u64 / i64 / f64 from a few hundred elements on.
/// If allocation fails, sorts the same way as [`sort_quick`].
#[inline]
pub fn sort<T: Key>(v: &mut [T]) {
    T::sort_slice(v)
}

/// Sorts in ascending order using all available cores. Same result as [`sort_quick`]. Allocates working memory as large as the input.
/// Below about 130,000 elements it is the same as [`sort`].
pub fn sort_parallel<T: Key>(v: &mut [T]) {
    sort_parallel_with(v, std::thread::available_parallelism().map_or(1, |x| x.get()))
}

/// [`sort_parallel`] with a given number of threads.
pub fn sort_parallel_with<T: Key>(v: &mut [T], threads: usize) {
    T::sort_parallel_slice(v, threads)
}

#[cfg(target_arch = "x86_64")]
const AVX512: u8 = 3;
#[cfg(target_arch = "x86_64")]
const AVX2: u8 = 2;

/// The instruction set to use. Checking every feature is not negligible for small inputs, so the result is cached in one byte.
#[cfg(target_arch = "x86_64")]
#[inline]
fn simd_level() -> u8 {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static LEVEL: AtomicU8 = AtomicU8::new(0); // 0: not detected yet, 1: no SIMD
    #[cold]
    fn detect() -> u8 {
        let level = if cfg!(feature = "no_simd") { 1 }
            else if !cfg!(feature = "no_avx512") && avx512::available() { AVX512 }
            else if avx2::available() { AVX2 }
            else { 1 };
        LEVEL.store(level, Relaxed);
        level
    }
    match LEVEL.load(Relaxed) { 0 => detect(), l => l }
}

// Paths without SIMD.
// LSD radix sort takes 8 passes for u64 and did not reliably beat the standard library, so use the latter.
fn fallback64(v: &mut [u64]) {
    v.sort_unstable()
}
// For u32, radix sort is faster from 512 elements up to what fits in cache.
fn fallback32(v: &mut [u32]) {
    if v.len() <= 1 << 20 { radix::u32s(v) } else { v.sort_unstable() }
}

/// Sorts $t as the unsigned integer $u, mapped by the order-preserving bijection $enc/$dec.
macro_rules! key {
    ($t:ty, $u:ident, $h:ident, $hv:ident, $m:ident, $m2:ident, $kind:expr, $fallback:ident, $enc:expr, $dec:expr) => {
        impl sealed::Sealed for $t {}
        impl Key for $t {
            #[inline]
            fn sort_quick_slice(v: &mut [$t]) {
                if v.len() < 2 {
                    return;
                }
                // SAFETY: $t and $u have the same size and alignment, and every bit pattern is valid for both.
                let u = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<$u>(), v.len()) };
                #[cfg(target_arch = "x86_64")]
                match simd_level() {
                    // SAFETY: simd_level has checked the required instruction set.
                    AVX512 => return unsafe { avx512::$m::sort::<$kind>(u) },
                    // SAFETY: as above. Reinterpreting as signed integers is valid for every bit pattern.
                    AVX2 => return unsafe {
                        avx2::$m2::sort::<$kind>(std::slice::from_raw_parts_mut(u.as_mut_ptr().cast(), u.len()))
                    },
                    _ => {}
                }
                u.iter_mut().for_each(|x| *x = $enc(*x));
                $fallback(u);
                u.iter_mut().for_each(|x| *x = $dec(*x));
            }
            fn sort_slice(v: &mut [$t]) {
                Self::sort_parallel_slice(v, 1)
            }
            fn sort_parallel_slice(v: &mut [$t], threads: usize) {
                if v.len() < hybrid::$h::SMALL {
                    return Self::sort_quick_slice(v);
                }
                // SAFETY: same as sort_quick_slice.
                let u = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<$u>(), v.len()) };
                // Bridge that sorts as $t when called with the type $u
                fn raw(u: &mut [$u]) {
                    // SAFETY: again only a reinterpretation.
                    <$t as Key>::sort_quick_slice(unsafe { std::slice::from_raw_parts_mut(u.as_mut_ptr().cast::<$t>(), u.len()) })
                }
                // For 32-bit types the SIMD quicksort is fast enough, so a single thread adds only counting sort.
                let radix = size_of::<$u>() == 8;
                #[cfg(target_arch = "x86_64")]
                if simd_level() >= AVX2 {
                    // SAFETY: AVX2 has been checked (AVX-512 machines also have AVX2).
                    return unsafe { hybrid::$hv::sort_parallel::<$kind>(u, raw, <$u as Key>::sort_quick_slice, radix, threads, 4) };
                }
                hybrid::$h::sort_parallel::<$kind>(u, raw, <$u as Key>::sort_quick_slice, radix, threads, 4);
            }
        }
    };
}
key!(u64, u64, h64, h64v, u64s, s64, 0, fallback64, |x| x, |x| x);
key!(u32, u32, h32, h32v, u32s, s32, 0, fallback32, |x| x, |x| x);
key!(i64, u64, h64, h64v, u64s, s64, 1, fallback64, |x: u64| x ^ (1 << 63), |x: u64| x ^ (1 << 63));
key!(i32, u32, h32, h32v, u32s, s32, 1, fallback32, |x: u32| x ^ (1 << 31), |x: u32| x ^ (1 << 31));
key!(f64, u64, h64, h64v, u64s, s64, 2, fallback64,
    |x: u64| x ^ (((x as i64 >> 63) as u64) | (1 << 63)),
    |x: u64| x ^ (((!x as i64 >> 63) as u64) | (1 << 63)));
key!(f32, u32, h32, h32v, u32s, s32, 2, fallback32,
    |x: u32| x ^ (((x as i32 >> 31) as u32) | (1 << 31)),
    |x: u32| x ^ (((!x as i32 >> 31) as u32) | (1 << 31)));
