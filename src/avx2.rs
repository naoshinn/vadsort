//! AVX2 version of the in-place quicksort. Same algorithm as `avx512`.
//!
//! AVX2 has no compress, no mask registers and no 64-bit min/max, so instead:
//! * Partition: look up the comparison bits in a table and pack lanes to both sides with a permute
//! * Comparison: only signed exists, so map every type to signed integers

use std::arch::x86_64::*;

#[inline]
pub fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt")
        && is_x86_feature_detected!("bmi1") && is_x86_feature_detected!("bmi2")
}

type V = __m256i;

/// Reads the mask that enables the first k lanes from `MASK[8 - k * (32-bit words per lane)]`.
static MASK: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];

/// Permutation that moves lanes with a 1 bit to the front and 0 to the back (L lanes, one lane = 32 bits x 8/L).
const fn part_table<const L: usize, const M: usize>() -> [[u8; 8]; M] {
    let mut t = [[0u8; 8]; M];
    let w = 8 / L;
    let mut m = 0;
    while m < M {
        let (mut k, mut i) = (0, 0);
        while i < 2 * L {
            let lane = i % L;
            if ((m >> lane) & 1 == 1) == (i < L) {
                let mut j = 0;
                while j < w {
                    t[m][k] = (lane * w + j) as u8;
                    k += 1;
                    j += 1;
                }
            }
            i += 1;
        }
        m += 1;
    }
    t
}

/// Basic operations for 8 lanes of 32 bits
mod p32 {
    use super::*;
    pub const N: usize = 8;
    static PART: [[u8; 8]; 256] = part_table::<8, 256>();
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn set1(x: i32) -> V { _mm256_set1_epi32(x) }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn gt(a: V, b: V) -> V { _mm256_cmpgt_epi32(a, b) }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn bits(m: V) -> u32 { _mm256_movemask_ps(_mm256_castsi256_ps(m)) as u32 }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn cas(a: V, b: V) -> (V, V) { (_mm256_min_epi32(a, b), _mm256_max_epi32(a, b)) }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn part(m: u32, v: V) -> V {
        // SAFETY: m < 256
        let i = unsafe { _mm_loadl_epi64(PART.get_unchecked(m as usize).as_ptr().cast()) };
        _mm256_permutevar8x32_epi32(v, _mm256_cvtepu8_epi32(i))
    }
    /// Reverse the lanes
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn rev(v: V) -> V { _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0)) }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn zip(a: V, b: V) -> (V, V) {
        let (l, h) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
        (_mm256_permute2x128_si256::<0x20>(l, h), _mm256_permute2x128_si256::<0x31>(l, h))
    }
    /// Compare-exchange with the partner in reversed blocks of width 2D
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn mirror<const D: usize>(v: V) -> V {
        let w = match D {
            1 => _mm256_shuffle_epi32::<0xB1>(v),
            2 => _mm256_shuffle_epi32::<0x1B>(v),
            _ => rev(v),
        };
        blend::<D>(v, w)
    }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn blend<const D: usize>(v: V, w: V) -> V {
        let (l, h) = cas(v, w);
        match D {
            1 => _mm256_blend_epi32::<0xAA>(l, h),
            2 => _mm256_blend_epi32::<0xCC>(l, h),
            _ => _mm256_blend_epi32::<0xF0>(l, h),
        }
    }
    /// Compare-exchange at distances FROM/2, .., 1 (one vector)
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn finish<const FROM: usize>(mut v: V) -> V {
        if FROM > 4 { v = blend::<4>(v, _mm256_permute4x64_epi64::<0x4E>(v)) }
        if FROM > 2 { v = blend::<2>(v, _mm256_shuffle_epi32::<0x4E>(v)) }
        if FROM > 1 { v = blend::<1>(v, _mm256_shuffle_epi32::<0xB1>(v)) }
        v
    }
    /// `finish::<N>` for two vectors at once. Repacks so that partners share a lane.
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn finish2(a: V, b: V) -> (V, V) {
        let (x, y) = cas(_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b));
        let (x, y) = cas(_mm256_unpacklo_epi64(x, y), _mm256_unpackhi_epi64(x, y));
        let (fx, fy) = (_mm256_castsi256_ps(x), _mm256_castsi256_ps(y));
        let (e, o) = cas(
            _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(fx, fy)),
            _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(fx, fy)),
        );
        let (x, y) = (_mm256_unpacklo_epi32(e, o), _mm256_unpackhi_epi32(e, o));
        let (x, y) = (_mm256_unpacklo_epi64(x, y), _mm256_unpackhi_epi64(x, y));
        (_mm256_permute2x128_si256::<0x20>(x, y), _mm256_permute2x128_si256::<0x31>(x, y))
    }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub unsafe fn mload(p: *const i32, m: V) -> V { unsafe { _mm256_maskload_epi32(p, m) } }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub unsafe fn mstore(p: *mut i32, m: V, v: V) { unsafe { _mm256_maskstore_epi32(p, m, v) } }
}

/// Basic operations for 4 lanes of 64 bits
mod p64 {
    use super::*;
    pub const N: usize = 4;
    static PART: [[u8; 8]; 16] = part_table::<4, 16>();
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn set1(x: i64) -> V { _mm256_set1_epi64x(x) }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn gt(a: V, b: V) -> V { _mm256_cmpgt_epi64(a, b) }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn bits(m: V) -> u32 { _mm256_movemask_pd(_mm256_castsi256_pd(m)) as u32 }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn cas(a: V, b: V) -> (V, V) {
        // Swap only lanes with a > b by XOR. vblendvpd (ymm) takes several uops on Intel, and this was faster
        let d = _mm256_and_si256(_mm256_xor_si256(a, b), gt(a, b));
        (_mm256_xor_si256(a, d), _mm256_xor_si256(b, d))
    }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn part(m: u32, v: V) -> V {
        // SAFETY: m < 16
        let i = unsafe { _mm_loadl_epi64(PART.get_unchecked(m as usize).as_ptr().cast()) };
        _mm256_permutevar8x32_epi32(v, _mm256_cvtepu8_epi32(i))
    }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn rev(v: V) -> V { _mm256_permute4x64_epi64::<0x1B>(v) }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn zip(a: V, b: V) -> (V, V) {
        let (l, h) = (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
        (_mm256_permute2x128_si256::<0x20>(l, h), _mm256_permute2x128_si256::<0x31>(l, h))
    }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn mirror<const D: usize>(v: V) -> V {
        if D == 1 { blend::<1>(v, _mm256_shuffle_epi32::<0x4E>(v)) } else { blend::<2>(v, rev(v)) }
    }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn blend<const D: usize>(v: V, w: V) -> V {
        let (l, h) = cas(v, w);
        if D == 1 { _mm256_blend_epi32::<0xCC>(l, h) } else { _mm256_blend_epi32::<0xF0>(l, h) }
    }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn finish<const FROM: usize>(mut v: V) -> V {
        if FROM > 2 { v = blend::<2>(v, _mm256_permute4x64_epi64::<0x4E>(v)) }
        if FROM > 1 { v = blend::<1>(v, _mm256_shuffle_epi32::<0x4E>(v)) }
        v
    }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub fn finish2(a: V, b: V) -> (V, V) {
        let (x, y) = cas(_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b));
        let (x, y) = cas(_mm256_unpacklo_epi64(x, y), _mm256_unpackhi_epi64(x, y));
        let (x, y) = (_mm256_unpacklo_epi64(x, y), _mm256_unpackhi_epi64(x, y));
        (_mm256_permute2x128_si256::<0x20>(x, y), _mm256_permute2x128_si256::<0x31>(x, y))
    }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub unsafe fn mload(p: *const i64, m: V) -> V { unsafe { _mm256_maskload_epi64(p, m) } }
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    pub unsafe fn mstore(p: *mut i64, m: V, v: V) { unsafe { _mm256_maskstore_epi64(p, m, v) } }
}

macro_rules! simd_sort {
    ($m:ident, $t:ident, $prim:ident, $rows:expr) => {
        pub mod $m {
            use super::{*, $prim::*};
            /// Up to this size, sort directly with networks
            const BASE: usize = $rows * N;
            /// From this size on, partition with 8-vector unrolling
            const WIDE: usize = 32 * N;
            const PF: isize = 2048;

            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            unsafe fn load(p: *const $t) -> V { unsafe { _mm256_loadu_si256(p.cast()) } }
            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            unsafe fn store(p: *mut $t, v: V) { unsafe { _mm256_storeu_si256(p.cast(), v) } }
            /// The first k lanes (k <= N)
            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            fn low(k: usize) -> V {
                debug_assert!(k <= N);
                // SAFETY: 0 <= 8 - k*(8/N) <= 8
                unsafe { _mm256_loadu_si256(MASK.as_ptr().add(8 - k * (8 / N)).cast()) }
            }

            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            fn cs<const R: usize>(a: &mut [V; R], i: usize, j: usize) { (a[i], a[j]) = cas(a[i], a[j]) }

            /// Sorts n elements, at most R vectors (n > R/2 vectors).
            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            unsafe fn net<const R: usize>(p: *mut $t, n: usize) { unsafe {
                debug_assert!(n <= R * N && (R == 1 || n > (R / 2) * N));
                let inf = set1($t::MAX);
                let mut a = [inf; R];
                let mask = |i: usize| low(n.saturating_sub(i * N).min(N));
                for i in 0..R / 2 { a[i] = load(p.add(i * N)) }
                for i in R / 2..R {
                    let m = mask(i);
                    a[i] = _mm256_blendv_epi8(inf, mload(p.wrapping_add(i * N), m), m);
                }
                {
                    let a = &mut a;
                    if R == 2 { cs(a, 0, 1) }
                    if R == 4 { net4_list!(run_net cs a) }
                    if R == 8 { net8_list!(run_net cs a) }
                    if R == 16 { net16_list!(run_net cs a) }
                }
                transpose(&mut a);
                // Grow the runs to N within each vector
                macro_rules! grow { ($d:literal) => {
                    if R <= $d && N > $d { for v in a.iter_mut() { *v = finish::<$d>(mirror::<$d>(*v)) } }
                }}
                grow!(1); grow!(2); grow!(4);
                if R >= 2 && R <= N { merge::<1, R>(&mut a) }
                if R >= 4 && R <= 2 * N { merge::<2, R>(&mut a) }
                if R >= 8 && R <= 4 * N { merge::<4, R>(&mut a) }
                if R >= 16 { merge::<8, R>(&mut a) }
                for i in 0..R / 2 { store(p.add(i * N), a[i]) }
                for i in R / 2..R { mstore(p.wrapping_add(i * N), mask(i), a[i]) }
            }}

            /// Turns R rows sorted by column into consecutive ascending runs of length R.
            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            fn transpose<const R: usize>(a: &mut [V; R]) {
                let g = if R > N { R / N } else { 1 }; // number of groups of N rows
                let h = R / g;
                let mut out = *a;
                for k in 0..g {
                    let mut t = [a[0]; 8];
                    for i in 0..h { t[i] = a[k * h + i] }
                    macro_rules! round { () => {{
                        let b = t;
                        for i in 0..h / 2 { (t[2 * i], t[2 * i + 1]) = zip(b[i], b[i + h / 2]) }
                    }}}
                    if h >= 2 { round!() }
                    if h >= 4 { round!() }
                    if h >= 8 { round!() }
                    for i in 0..h { out[i * g + k] = t[i] }
                }
                *a = out;
            }

            /// Merges pairs of ascending runs of L vectors.
            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            fn merge<const L: usize, const R: usize>(a: &mut [V; R]) {
                for b in 0..R / (2 * L) {
                    for i in 0..L {
                        let (i, j) = (2 * L * b + i, 2 * L * b + 2 * L - 1 - i);
                        (a[i], a[j]) = cas(a[i], rev(a[j]));
                    }
                }
                if L >= 8 { cross::<4, R>(a) }
                if L >= 4 { cross::<2, R>(a) }
                if L >= 2 { cross::<1, R>(a) }
                for i in 0..R / 2 { (a[2 * i], a[2 * i + 1]) = finish2(a[2 * i], a[2 * i + 1]) }
            }
            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            fn cross<const D: usize, const R: usize>(a: &mut [V; R]) {
                for i in 0..R { if i & D == 0 { cs(a, i, i + D) } }
            }

            #[inline(never)]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            unsafe fn net8(p: *mut $t, n: usize) { unsafe { net::<8>(p, n) } }
            #[inline(never)]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            unsafe fn net16(p: *mut $t, n: usize) { unsafe { net::<16>(p, n) } }

            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            unsafe fn small(p: *mut $t, n: usize) { unsafe {
                debug_assert!(n <= BASE);
                if n < 2 { return }
                if n <= N { net::<1>(p, n) }
                else if n <= 2 * N { net::<2>(p, n) }
                else if n <= 4 * N { net::<4>(p, n) }
                else if n <= 8 * N { net8(p, n) }
                else { net16(p, n) }
            }}

            /// Bits of the lanes with `< piv` (`<=` if LE)
            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            fn below<const LE: bool>(v: V, piv: V) -> u32 {
                if LE { bits(gt(v, piv)) ^ ((1 << N) - 1) } else { bits(gt(piv, v)) }
            }

            /// Moves `< piv` (`<=` if LE) to the front and returns the count. Requires n >= 2UN.
            #[inline(never)]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            unsafe fn partition<const LE: bool, const U: usize>(p: *mut $t, n: usize, piv: $t) -> usize { unsafe {
                debug_assert!(n >= 2 * U * N);
                let b: usize = const { U * N };
                let pv = set1(piv);
                // The 2U vectors set aside + the tail (less than U vectors)
                let mut buf = [[std::mem::MaybeUninit::<V>::uninit(); U]; 3];
                let bp = buf.as_mut_ptr().cast::<$t>();
                std::ptr::copy_nonoverlapping(p, bp, b);
                std::ptr::copy_nonoverlapping(p.add(n - b), bp.add(b), b);
                let (mut rl, mut rr) = (b, n - b); // unread: [rl, rr)
                let (mut wl, mut wr) = (0, n);     // written: [0, wl) and [wr, n)
                while rr - rl >= b {
                    // The free space always totals 2UN. Reading from the tighter side leaves at least UN on both sides.
                    let left = rl - wl <= b;
                    let src = p.add(std::hint::select_unpredictable(left, rl, rr - b));
                    if U == 8 {
                        let ahead = src.cast::<u8>().wrapping_offset(if left { PF } else { -PF });
                        for i in 0..U / 2 { _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(64 * i).cast()) }
                    }
                    rl += b * left as usize;
                    rr -= b * !left as usize;
                    let mut vs = [pv; U];
                    for (i, v) in vs.iter_mut().enumerate() { *v = load(src.add(i * N)) }
                    for v in vs {
                        let m = below::<LE>(v, pv);
                        let c = m.count_ones() as usize;
                        let x = part(m, v);
                        store(p.add(wl), x);
                        store(p.add(wr - N), x);
                        wl += c;
                        wr -= N - c;
                    }
                }
                let r = rr - rl;
                // rl + UN <= rr + UN <= n, so a fixed length can be read
                std::ptr::copy_nonoverlapping(p.add(rl), bp.add(2 * b), b);
                let total = 2 * b + r;
                let mut i = 0;
                // The gap [wl, wr) equals the number of remaining elements. With 2N or more, full-width writes to both ends do not overlap.
                while total - i >= 2 * N {
                    let v = load(bp.add(i));
                    let m = below::<LE>(v, pv);
                    let c = m.count_ones() as usize;
                    let x = part(m, v);
                    store(p.add(wl), x);
                    store(p.add(wr - N), x);
                    wl += c;
                    wr -= N - c;
                    i += N;
                }
                // Write the last N..2N elements with masks, exactly as wide as needed
                while i < total {
                    let valid = (1u32 << (total - i).min(N)) - 1;
                    let v = load(bp.add(i));
                    let m = below::<LE>(v, pv);
                    let (lo, hi) = (m & valid, !m & valid);
                    let (cl, ch) = (lo.count_ones() as usize, hi.count_ones() as usize);
                    mstore(p.add(wl), low(cl), part(lo, v));
                    wl += cl;
                    wr -= ch;
                    mstore(p.add(wr), low(ch), part(hi, v));
                    i += N;
                }
                debug_assert_eq!(wl, wr);
                wl
            }}

            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            unsafe fn pivot(p: *const $t, n: usize, rng: &mut u64) -> $t { unsafe {
                if n < 256 * N {
                    // Read 8 lanes each from 3 (or 9) distant places, column-wise median of 3 / ninther -> 8 medians
                    const G: usize = 8 / N;
                    let med3 = |a: V, b: V, c: V| { let (l, h) = cas(a, b); cas(l, cas(h, c).0).1 };
                    let k = if n < 64 * N { 3 } else { 9 };
                    let w = (n - 8) / k;
                    let mut a = [[set1(0); G]; 9];
                    for (i, v) in a[..k].iter_mut().enumerate() {
                        *rng = rng.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1);
                        let o = ((*rng >> 32) * w as u64) >> 32;
                        for j in 0..G { v[j] = load(p.add(i * w + o as usize + j * N)) }
                    }
                    let mut s = [0 as $t; 8];
                    for j in 0..G {
                        let mut m = med3(a[0][j], a[1][j], a[2][j]);
                        if k == 9 { m = med3(m, med3(a[3][j], a[4][j], a[5][j]), med3(a[6][j], a[7][j], a[8][j])) }
                        store(s.as_mut_ptr().add(j * N), m);
                    }
                    small(s.as_mut_ptr(), 8);
                    return s[4];
                }
                const S: usize = 32;
                let mut s = [0 as $t; S];
                let w = n / S;
                let mut x = *rng;
                for i in 0..S / 2 {
                    x = x.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1);
                    let o1 = ((x >> 32) * w as u64) >> 32;
                    let o2 = (((x >> 16) & 0xFFFF_FFFF) * w as u64) >> 32;
                    s[2 * i] = *p.add(2 * i * w + o1 as usize);
                    s[2 * i + 1] = *p.add((2 * i + 1) * w + o2 as usize);
                }
                *rng = x;
                small(s.as_mut_ptr(), S);
                s[S / 2]
            }}

            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            unsafe fn quick(mut p: *mut $t, mut n: usize, mut anc: Option<$t>, mut limit: u32, rng: &mut u64) { unsafe {
                while n > BASE {
                    if limit == 0 {
                        return std::slice::from_raw_parts_mut(p, n).sort_unstable();
                    }
                    limit -= 1;
                    let piv = pivot(p, n, rng);
                    if anc == Some(piv) {
                        // The ancestor pivot is a lower bound, so everything `<= piv` equals piv
                        let k = if n >= WIDE { partition::<true, 8>(p, n, piv) } else { partition::<true, 4>(p, n, piv) };
                        p = p.add(k);
                        n -= k;
                        anc = None;
                        continue;
                    }
                    let k = if n >= WIDE { partition::<false, 8>(p, n, piv) } else { partition::<false, 4>(p, n, piv) };
                    quick(p, k, anc, limit, rng);
                    p = p.add(k);
                    n -= k;
                    anc = Some(piv);
                }
                small(p, n);
            }}

            /// Order-preserving conversion to signed (applying any of them twice gives the original).
            /// KIND = 0: unsigned / 1: signed / 2: floating point (total_cmp)
            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            fn enc<const KIND: u8>(v: V) -> V {
                match KIND {
                    0 => _mm256_xor_si256(v, set1($t::MIN)),
                    1 => v,
                    // If negative, flip all bits except the sign
                    _ => _mm256_xor_si256(v, _mm256_and_si256(gt(set1(0), v), set1($t::MAX))),
                }
            }
            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            unsafe fn map<const KIND: u8>(p: *mut $t, n: usize) { unsafe {
                if KIND == 1 { return }
                let mut i = 0;
                while i + N <= n {
                    store(p.add(i), enc::<KIND>(load(p.add(i))));
                    i += N;
                }
                let m = low(n - i);
                mstore(p.add(i), m, enc::<KIND>(mload(p.add(i), m)));
            }}

            /// Whether the input is a single run. Some(false): non-decreasing, Some(true): strictly decreasing. n >= 2.
            #[inline]
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            unsafe fn single_run<const KIND: u8>(p: *const $t, n: usize) -> Option<bool> { unsafe {
                const ALL: u32 = (1 << N) - 1;
                // There are m = n-1 adjacent pairs. Bit i of lt(k) = (p[k+i+1] < p[k+i])
                let m = n - 1;
                if m < N {
                    let k = low(m);
                    let r = bits(gt(enc::<KIND>(mload(p, k)), enc::<KIND>(mload(p.add(1), k)))) & ((1 << m) - 1);
                    return if r == 0 { Some(false) } else if r == (1 << m) - 1 { Some(true) } else { None };
                }
                let g = |k: usize| gt(enc::<KIND>(load(p.add(k))), enc::<KIND>(load(p.add(k + 1))));
                let first = bits(g(0));
                let desc = first & 1 == 1;
                if first != if desc { ALL } else { 0 } { return None }
                let flip = set1(-(desc as $t)); // for a decreasing run, invert the comparison so that 0 always means OK
                let bad = |k: usize| _mm256_xor_si256(g(k), flip);
                let mut i = N;
                while i + 4 * N <= m {
                    let x = _mm256_or_si256(
                        _mm256_or_si256(bad(i), bad(i + N)),
                        _mm256_or_si256(bad(i + 2 * N), bad(i + 3 * N)),
                    );
                    if bits(x) != 0 { return None }
                    i += 4 * N;
                }
                while i + N <= m {
                    if bits(bad(i)) != 0 { return None }
                    i += N;
                }
                // Read the tail as one last, overlapping vector
                if bits(bad(m - N)) != 0 { return None }
                Some(desc)
            }}

            /// For crate::rank. Used only for 64-bit types
            struct Ranked;
            impl crate::rank::Quick for Ranked {
                const FLIP: u64 = 1 << 63;
                #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
                unsafe fn partition(p: *mut u64, n: usize, piv: u64) -> usize { unsafe { partition::<false, 8>(p.cast(), n, piv as $t) } }
                #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
                unsafe fn sort(p: *mut u64, n: usize) { unsafe {
                    quick(p.cast(), n, None, 2 * n.ilog2(), &mut (0x9E37_79B9_7F4A_7C15 ^ n as u64))
                }}
            }

            /// Checks the fallback path taken at the depth limit
            #[cfg(test)]
            #[test]
            fn depth_limit() {
                if !available() { return }
                for limit in 0..6 {
                    let mut x = 1u64;
                    let mut v: Vec<$t> = (0..50_000).map(|_| { x = x.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1); (x >> 20) as $t }).collect();
                    let mut e = v.clone();
                    e.sort();
                    unsafe { quick(v.as_mut_ptr(), v.len(), None, limit, &mut 7) };
                    assert_eq!(v, e);
                }
            }

            /// Sorts bit patterns interpreted as the type KIND.
            /// # Safety
            /// `avx2::available()` must be true.
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            pub unsafe fn sort<const KIND: u8>(v: &mut [$t]) {
                let (p, n) = (v.as_mut_ptr(), v.len());
                if n < 2 { return }
                unsafe {
                    match single_run::<KIND>(p, n) {
                        Some(true) => return v.reverse(),
                        Some(false) => return,
                        None => {}
                    }
                    let mut rng = 0x9E37_79B9_7F4A_7C15 ^ n as u64;
                    map::<KIND>(p, n);
                    // Bit patterns of f64 are spread less evenly, so small inputs rarely suit the shelves
                    if size_of::<$t>() == 8 && n >= if KIND == 2 { 1000 } else { crate::rank::MIN } { crate::rank::sort::<Ranked>(p.cast(), n) }
                    else { quick(p, n, None, 2 * n.ilog2(), &mut rng) }
                    map::<KIND>(p, n);
                }
            }
        }
    };
}

simd_sort!(s64, i64, p64, 16);
simd_sort!(s32, i32, p32, 16);
