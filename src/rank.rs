//! In-place tana sort: splits the array by approximate rank with the SIMD partition of the quicksort,
//! then sorts each part of up to [`LEAF`] elements on one small set of shelves that lives on the stack.
//!
//! Splitting at the median of a sorted sample makes the parts equally large however skewed the values are,
//! and the values within one part are then close to evenly spread, which is what the shelves need.
//! One sample serves many splits: each half of it is a sample of one half of the array.

use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Up to this size, a part goes on the shelves
const LEAF: usize = 2048;
/// Below this, the quicksort alone is faster
pub const MIN: usize = 384;
/// Largest sample (4 KB)
const SAMPLE: usize = 512;
/// Shelves and spilled values for LEAF elements (38 KB)
const ROOM: usize = LEAF / 4 * 9 + 160;

/// What is needed from the quicksort. Arrays hold keys: x ^ FLIP is an unsigned integer in sorting order
pub trait Quick {
    const FLIP: u64;
    /// Moves the keys below piv to the front and returns how many there are. n >= 64
    unsafe fn partition(p: *mut u64, n: usize, piv: u64) -> usize;
    unsafe fn sort(p: *mut u64, n: usize);
}

#[repr(C, align(64))]
struct Work([MaybeUninit<u64>; ROOM]);
struct Ctx {
    work: *mut u64,
    /// Trust in the shelves. Grows a little on success, drops a lot on failure; negative means stop trying
    trust: i32,
}

/// Sorts p[..n].
/// # Safety
/// AVX2 / BMI1 / BMI2 / POPCNT and whatever Q needs must be available. n >= MIN.
#[inline(never)]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
pub unsafe fn sort<Q: Quick>(p: *mut u64, n: usize) { unsafe {
    // Small inputs are probed in `leaf`
    if n > LEAF && probe::<Q>(p, n).is_none() { return Q::sort(p, n) }
    let mut work = Work([MaybeUninit::uninit(); ROOM]);
    let mut cx = Ctx { work: work.0.as_mut_ptr().cast(), trust: 8 };
    split::<Q>(p, n, &mut [], 2 * n.ilog2(), &mut cx);
}}

/// A sorted sample of 32 keys as unsigned integers, or None if it has too many duplicates
#[inline]
unsafe fn probe<Q: Quick>(p: *const u64, n: usize) -> Option<[u64; 32]> { unsafe {
    let w = n / 32;
    let mut s: [u64; 32] = std::array::from_fn(|i| *p.add(i * w + i * 7 % w));
    Q::sort(s.as_mut_ptr(), 32);
    (s.windows(2).filter(|a| a[0] == a[1]).count() < 3).then(|| s.map(|x| x ^ Q::FLIP))
}}

/// s: a sorted sample of p[..n] (may be too small)
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
unsafe fn split<Q: Quick>(mut p: *mut u64, mut n: usize, mut s: &mut [u64], mut depth: u32, cx: &mut Ctx) { unsafe {
    while n > LEAF {
        if s.len() < 8 { return resample::<Q>(p, n, depth, cx) }
        let h = s.len() / 2;
        let piv = s[h];
        // If the median is also an end of the sample, there are many equal values
        if depth == 0 || s[0] == piv || s[s.len() - 1] == piv { return Q::sort(p, n) }
        depth -= 1;
        let k = Q::partition(p, n, piv);
        let c = s.partition_point(|&x| (x ^ Q::FLIP) < (piv ^ Q::FLIP));
        let (a, b) = s.split_at_mut(c);
        split::<Q>(p, k, a, depth, cx);
        (p, n, s) = (p.add(k), n - k, b);
    }
    leaf::<Q>(p, n, cx)
}}

#[inline(never)]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
unsafe fn resample<Q: Quick>(p: *mut u64, n: usize, depth: u32, cx: &mut Ctx) { unsafe {
    let mut s = [0u64; SAMPLE];
    let c = (n / (LEAF / 16)).next_power_of_two().clamp(32, SAMPLE);
    let (s, w, mut x) = (&mut s[..c], n / c, n as u64);
    for (i, s) in s.iter_mut().enumerate() {
        x = x.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1);
        *s = *p.add(i * w + (((x >> 32) * w as u64) >> 32) as usize);
    }
    Q::sort(s.as_mut_ptr(), c);
    if s.windows(2).filter(|a| a[0] == a[1]).count() >= c / 16 { return Q::sort(p, n) }
    split::<Q>(p, n, s, depth, cx)
}}

#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
unsafe fn leaf<Q: Quick>(mut p: *mut u64, mut n: usize, cx: &mut Ctx) { unsafe {
    while n >= MIN && cx.trust >= 0 && let Some(s) = probe::<Q>(p, n) {
        // Values in tight clumps overflow the shelves no matter how often they are split.
        // Of evenly spread values, about one of the 31 gaps is this small
        let spread = s[31] - s[0];
        if s.windows(2).filter(|a| a[1] - a[0] <= spread >> 10).count() >= 6 { break }
        let window = crate::tana::WINDOW;
        let narrowest = s.windows(window + 1).map(|s| s[window] - s[0]).min().unwrap_or(0);
        let skewed = |range: u64| crate::tana::crowding(narrowest as f64, range as f64) > 2.0;
        let small = n < 2 * MIN;
        // The true range is at least that of the sample, so this often saves looking for it
        let mut skew = skewed(spread);
        if skew && small { break }
        // Nearly sorted: neighbors land on the same shelf in a row and have to wait for the previous store
        let (w, close) = (n / 32, spread / n as u64 * 16);
        if (0..32).filter(|i| (*p.add(i * w) ^ Q::FLIP).abs_diff(*p.add(i * w + 1) ^ Q::FLIP) < close).count() >= 12 { break }
        let (mut lo, mut hi) = (0, 0);
        if !skew {
            (lo, hi) = min_max::<Q>(p, n);
            skew = skewed(hi - lo);
        }
        if skew {
            // Split by rank once more
            if small { break }
            let k = Q::partition(p, n, s[16] ^ Q::FLIP);
            leaf::<Q>(p, k, cx);
            (p, n) = (p.add(k), n - k);
            continue;
        }
        if crate::tana::sort(p, n, p, (Q::FLIP, Q::FLIP), (lo, hi), cx.work, ROOM) {
            cx.trust = (cx.trust + 1).min(32);
            return;
        }
        cx.trust -= 8;
        break;
    }
    Q::sort(p, n)
}}

/// Minimum and maximum as unsigned integers
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn min_max<Q: Quick>(p: *const u64, n: usize) -> (u64, u64) { unsafe {
    const SIGN: u64 = 1 << 63;
    // There is only a signed comparison
    let flip = _mm256_set1_epi64x((Q::FLIP ^ SIGN) as i64);
    let load = |i: usize| _mm256_xor_si256(_mm256_loadu_si256(p.add(i).cast()), flip);
    let (mut l, mut h) = ([load(0), load(4)], [load(0), load(4)]);
    let mut add = |i: usize, j: usize| {
        let x = load(i);
        l[j] = _mm256_blendv_epi8(l[j], x, _mm256_cmpgt_epi64(l[j], x));
        h[j] = _mm256_blendv_epi8(h[j], x, _mm256_cmpgt_epi64(x, h[j]));
    };
    for i in (0..n & !7).step_by(8) { add(i, 0); add(i + 4, 1) }
    add(n - 8, 0);
    add(n - 4, 1);
    let all = |v| std::mem::transmute::<[__m256i; 2], [i64; 8]>(v);
    let lo = all(l).into_iter().fold(i64::MAX, i64::min);
    let hi = all(h).into_iter().fold(i64::MIN, i64::max);
    (lo as u64 ^ SIGN, hi as u64 ^ SIGN)
}}

#[cfg(test)]
mod tests {
    /// Distributions that reach each path: shelves, further splits, clumps, duplicates, lost trust, sample used up.
    /// Calls the AVX2 code directly, so it is also tested on AVX-512 machines
    #[test]
    fn distributions() {
        if !crate::avx2::available() { return }
        let mut s = 3u64;
        let mut next = || { s = s.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1); (s ^ s >> 29).wrapping_mul(0xBF58_476D_1CE4_E5B9) };
        for round in 0..1500 {
            let n = match round % 50 { 0 => 200_000, 1..10 => 2048 + next() as usize % 40_000, _ => 2 + next() as usize % 5000 };
            let (kind, k) = (next() % 9, 1 + next() % 100);
            const G: usize = 8;
            let mut v: Vec<i64> = (0..n + 2 * G).map(|i| {
                let (x, u) = (next(), (next() >> 11) as f64 / (1u64 << 53) as f64);
                (match kind {
                    0 => x,
                    1 => (u.powi(6) * u64::MAX as f64) as u64,
                    2 => x % k * (u64::MAX / 100) + (x >> 40),
                    3 => if x % k == 0 { next() } else { x >> 40 },
                    4 => x >> (x % 64),
                    5 => x % k,
                    6 => i as u64 * k + x % 64,
                    7 => if i == n / 2 { u64::MAX } else { x >> 20 },
                    _ => (if (i as u64) < n as u64 / 2 { x } else { x % 5 << 62 }) ^ 1 << 63,
                }) as i64
            }).collect();
            let mut want = v.clone();
            // SAFETY: AVX2 has been checked
            unsafe {
                match round % 3 {
                    0 => { want[G..G + n].sort_unstable_by_key(|&x| x as u64); crate::avx2::s64::sort::<0>(&mut v[G..G + n]) }
                    1 => { want[G..G + n].sort_unstable(); crate::avx2::s64::sort::<1>(&mut v[G..G + n]) }
                    _ => { want[G..G + n].sort_unstable_by(|&a, &b| f64::from_bits(a as u64).total_cmp(&f64::from_bits(b as u64))); crate::avx2::s64::sort::<2>(&mut v[G..G + n]) }
                }
            }
            assert!(v == want, "n {n} kind {kind} k {k}");
        }
    }
}
