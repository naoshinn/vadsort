//! Tana sort (tana: Japanese for "shelf"): scatters and sorts with a single write.
//!
//! The value range is cut into intervals of 4 elements on average, each with a shelf of 8 slots (one cache line).
//! A shelf is always in ascending order, and empty slots hold infinity. Inserting x into the sorted shelf v updates all slots at once:
//!     v'[i] = min(v[i], max(v[i-1], x))      (v[-1] = -∞)
//! so there is no count to maintain and no branch. A full shelf spills its maximum, max(v[7], x).
//! The maximum of a full shelf only ever decreases, so a spilled value is at least as large as everything left on the shelf.
//! Spilled values can therefore be sorted separately and put right after their shelf.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// An empty slot: positive infinity
const INF: u64 = 0x7FF0_0000_0000_0000;
/// The low 61 bits, used for comparison. The bits above are restored from the shelf number
const LOW: u64 = (1 << 61) - 1;
/// AVX2 has no 64-bit integer min/max, so make keys look like positive normal numbers and compare them as f64
const TAG: u64 = 1 << 62;
/// Average number of elements per shelf
const LOAD: usize = 4;

/// Inserts x (disguised as f64) into shelf k. The maximum of a full shelf goes to `spill`
#[cfg(target_arch = "x86_64")]
macro_rules! insert { ($shelf:expr, $spill:expr, $spilled:ident, $k:expr, $x:expr) => {{
    let (k, x): (usize, __m256d) = ($k, $x);
    let p = $shelf.add(k * 8).cast::<f64>();
    let last = *p.add(7);
    if last.to_bits() != INF {
        let x = _mm256_cvtsd_f64(x);
        *$spill.add($spilled) = (k as u64, if last > x { last } else { x }.to_bits());
        $spilled += 1;
    }
    let (a, b) = (_mm256_load_pd(p), _mm256_load_pd(p.add(4)));
    // The shelf shifted by one slot. With x as the first one, max(x, x) = x
    let a1 = _mm256_blend_pd::<1>(_mm256_permute4x64_pd::<0b10_01_00_00>(a), x);
    let b1 = _mm256_loadu_pd(p.add(3));
    _mm256_store_pd(p, _mm256_min_pd(a, _mm256_max_pd(a1, x)));
    _mm256_store_pd(p.add(4), _mm256_min_pd(b, _mm256_max_pd(b1, x)));
}}}

/// Writes shelf k and its spilled values to out[o..]. back, one: restore the original value (four at a time, one at a time)
#[cfg(target_arch = "x86_64")]
macro_rules! collect { ($shelf:expr, $k:expr, $n:expr, $out:expr, $o:ident, $s:ident, $back:expr, $one:expr) => {{
    let (p, back, one) = ($shelf.add($k * 8), $back, $one);
    let (a, b) = (_mm256_load_si256(p.cast()), _mm256_load_si256(p.add(4).cast()));
    let inf = _mm256_set1_epi64x(INF as i64);
    let empty = |y| _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(y, inf))) as u32;
    let count = (empty(a) | empty(b) << 4 | 1 << 8).trailing_zeros() as usize;
    if $o + 8 <= $n {
        _mm256_storeu_si256($out.add($o).cast(), back(a));
        _mm256_storeu_si256($out.add($o + 4).cast(), back(b));
    } else {
        for i in 0..count { *$out.add($o + i) = one(*p.add(i)) }
    }
    $o += count;
    while (*$s).0 == $k as u64 { *$out.add($o) = one((*$s).1); $o += 1; $s = $s.add(1) }
}}}

/// Writes src[..n] ^ xin (all within [lo, hi]) in ascending order to `out`, XORed with xout.
/// Returns false if too many values spill (src and out unchanged).
///
/// # Safety
/// AVX2 / BMI1 / BMI2 must be available. src and out have n elements (they may overlap), work has room elements. n < 2^32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
pub unsafe fn sort(src: *const u64, n: usize, out: *mut u64, (xin, xout): (u64, u64), (lo, hi): (u64, u64), work: *mut u64, room: usize) -> bool { unsafe {
    let range = hi - lo;
    // Shelf number = ((x - lo) >> shift) * mul >> 32. Monotone.
    // Only the low 61 bits of x - lo are compared. If the range exceeds that, place a whole number of shelves (`each`)
    // per 2^61 so that no shelf crosses a multiple of 2^61
    let (shift, mul, each) = if range > LOW {
        let each = (((n / LOAD) as u128) << 61).div_euclid(range as u128) as u64 + 1;
        (32, each * 8, each as usize)
    } else {
        let shift = 32u32.saturating_sub(range.leading_zeros());
        let shelves = (n / LOAD + 1) as u64;
        if range >> shift < 4 * shelves { return false }
        (shift, (shelves << 32) / ((range >> shift) + 1), usize::MAX)
    };
    let shelves = (((range >> shift) * mul) >> 32) as usize + 1;
    let cap = n / 8 + 16;
    if shelves * 8 + 7 + 2 * (cap + 1) > room { return false }

    let shelf = work.add(work.align_offset(64));
    let spill = shelf.add(shelves * 8).cast::<(u64, u64)>();
    let mut spilled = 0;
    let inf = _mm256_set1_epi64x(INF as i64);
    for i in 0..shelves * 2 { _mm256_store_si256(shelf.add(4 * i).cast(), inf) }

    let (vlo, vmul, low, tag) = (_mm256_set1_epi64x(lo as i64), _mm256_set1_epi64x(mul as i64), _mm256_set1_epi64x(LOW as i64), _mm256_set1_epi64x(TAG as i64));
    let (vin, vshift) = (_mm256_set1_epi64x(xin as i64), _mm_cvtsi32_si128(shift as i32));
    macro_rules! put { ($k:expr, $x:expr) => { insert!(shelf, spill, spilled, $k as usize, $x) } }
    let early = n / 32;
    for i in 0..n / 4 {
        if spilled + 8 > cap { return false }
        // Spilling although shelves hold only 0.5 elements on average means the values are clustered
        if i == early && spilled > 4 + n / 1024 { return false }
        let d = _mm256_sub_epi64(_mm256_xor_si256(_mm256_loadu_si256(src.add(4 * i).cast()), vin), vlo);
        let k = _mm256_srli_epi64::<32>(_mm256_mul_epu32(_mm256_srl_epi64(d, vshift), vmul));
        let y = _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(d, low), tag));
        let (k0, k1) = (_mm256_castsi256_si128(k), _mm256_extracti128_si256::<1>(k));
        put!(_mm_cvtsi128_si64(k0), _mm256_permute4x64_pd::<0x00>(y));
        put!(_mm_extract_epi64::<1>(k0), _mm256_permute4x64_pd::<0x55>(y));
        put!(_mm_cvtsi128_si64(k1), _mm256_permute4x64_pd::<0xAA>(y));
        put!(_mm_extract_epi64::<1>(k1), _mm256_permute4x64_pd::<0xFF>(y));
    }
    for i in n & !3..n {
        let d = (*src.add(i) ^ xin) - lo;
        put!(((d >> shift) * mul) >> 32, _mm256_set1_pd(f64::from_bits(d & LOW | TAG)));
    }
    std::slice::from_raw_parts_mut(spill, spilled).sort_unstable();
    *spill.add(spilled) = (u64::MAX, 0);

    // Collect the shelves in order. Write all 8 slots, advance only by the count
    let (mut o, mut s) = (0, spill);
    let vout = _mm256_set1_epi64x(xout as i64);
    let (mut k, mut add) = (0, lo);
    while k < shelves {
        let end = shelves.min(k.saturating_add(each));
        let vadd = _mm256_set1_epi64x(add as i64);
        let restore = |y: u64| (y & LOW).wrapping_add(add) ^ xout;
        for k in k..end {
            collect!(shelf, k, n, out, o, s, |y| _mm256_xor_si256(_mm256_add_epi64(_mm256_and_si256(y, low), vadd), vout), restore);
        }
        k = end;
        add = add.wrapping_add(1 << 61);
    }
    debug_assert_eq!(o, n);
    true
}}

/// Tana sort for skewed values: picks the shelf by **approximate rank** instead of by value.
///
/// Cuts the range into 128 equal segments, counts every STEP-th element, and gives each segment as many shelves as it needs, evenly spaced.
/// The shelf number is still monotone in the value, so the rest works like [`sort`].
///
/// If FLOAT, src and out are raw f64 bits.
/// xin, xout and (lo, hi) are used only for integers. Returns false if it gives up (src and out unchanged).
///
/// # Safety
/// Same as [`sort`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
pub unsafe fn sort_ranked<const FLOAT: bool>(
    src: *const u64, n: usize, out: *mut u64, (xin, xout): (u64, u64), (lo, hi): (u64, u64), work: *mut u64, room: usize,
) -> bool { unsafe {
    const SEG: usize = 128;
    /// A position has 32 bits: the top 7 select the segment, the rest is the fraction within it
    const FRAC: u32 = 32 - SEG.ilog2();
    const STEP: usize = 8;
    let sign = _mm256_set1_epi64x(i64::MIN);
    let vin = _mm256_set1_epi64x(xin as i64);
    let load = |i: usize| {
        let x = _mm256_loadu_si256(src.add(i).cast());
        if FLOAT { x } else { _mm256_xor_si256(x, vin) }
    };
    let get = |i: usize| if FLOAT { *src.add(i) } else { *src.add(i) ^ xin };

    let (mut flo, mut scale) = (0.0, 0.0);
    if FLOAT {
        let (mut l, mut h) = ([_mm256_set1_pd(f64::INFINITY); 4], [_mm256_set1_pd(f64::NEG_INFINITY); 4]);
        let mut bad = _mm256_setzero_si256();
        // min/max treat -0.0 and 0.0 as equal, so one could get lost, and NaN cannot be compared. Give up if there is either
        for i in 0..n / 16 {
            for j in 0..4 {
                let y = load(16 * i + 4 * j);
                let x = _mm256_castsi256_pd(y);
                l[j] = _mm256_min_pd(l[j], x);
                h[j] = _mm256_max_pd(h[j], x);
                bad = _mm256_or_si256(bad, _mm256_or_si256(_mm256_cmpeq_epi64(y, sign), _mm256_castpd_si256(_mm256_cmp_pd::<_CMP_UNORD_Q>(x, x))));
            }
        }
        if _mm256_testz_si256(bad, bad) == 0 { return false }
        let (mut a, mut b) = (f64::INFINITY, f64::NEG_INFINITY);
        for (&l, &h) in l.iter().zip(&h) {
            for x in std::mem::transmute::<__m256d, [f64; 4]>(l) { a = a.min(x) }
            for x in std::mem::transmute::<__m256d, [f64; 4]>(h) { b = b.max(x) }
        }
        for i in n & !15..n {
            let x = f64::from_bits(get(i));
            if x.is_nan() || x.to_bits() == 1 << 63 { return false }
            a = a.min(x);
            b = b.max(x);
        }
        (flo, scale) = (a, u32::MAX as f64 / (b - a));
        if !(b - a).is_finite() || !scale.is_finite() { return false }
    }
    let range = if FLOAT { 0 } else { hi - lo };
    let shift = 32u32.saturating_sub(range.leading_zeros());
    if !FLOAT && range < 1 << 31 { return false }
    // Monotone map [lo, hi] -> [0, 2^32)
    let position = |x: u64| if FLOAT { ((f64::from_bits(x) - flo) * scale) as u32 } else { ((x - lo) >> shift) as u32 };

    // (first shelf, number of shelves) per segment, with a margin for sampling noise
    let mut seen = [0u32; SEG];
    for i in 0..n / STEP { seen[(position(get(i * STEP + STEP / 2)) >> FRAC) as usize] += 1 }
    // If a single segment has 1/4 or more of the elements, give up before filling any shelf
    if seen.iter().any(|&c| c as usize > n / STEP / 4) { return false }
    let mut table = [0u64; SEG];
    let mut shelves = 0;
    for (t, &c) in table.iter_mut().zip(&seen) {
        let c = c as f32;
        let m = ((c + 0.7 * c.sqrt() + 0.3) * (STEP as f32 / LOAD as f32)) as usize + 1;
        *t = (shelves as u64) << 32 | m as u64;
        shelves += m;
    }
    let first = |seg: usize| if seg < SEG { (table[seg] >> 32) as usize } else { shelves };
    let shelf_of = |q: u32| {
        let t = *table.get_unchecked((q >> FRAC) as usize);
        (t >> 32) as usize + (((q & ((1 << FRAC) - 1)) as u64 * (t & 0xFFFF_FFFF)) >> FRAC) as usize
    };
    let cap = n / 8 + 16;
    if shelves * 8 + 7 + 2 * (cap + 1) > room { return false }

    let shelf = work.add(work.align_offset(64));
    let spill = shelf.add(shelves * 8).cast::<(u64, u64)>();
    let mut spilled = 0;
    let inf = _mm256_set1_epi64x(INF as i64);
    for i in 0..shelves * 2 { _mm256_store_si256(shelf.add(4 * i).cast(), inf) }

    let (vlo, low, tag) = (_mm256_set1_epi64x(lo as i64), _mm256_set1_epi64x(LOW as i64), _mm256_set1_epi64x(TAG as i64));
    let (vshift, vflo, vscale) = (_mm_cvtsi32_si128(shift as i32), _mm256_set1_pd(flo), _mm256_set1_pd(scale));
    macro_rules! put { ($q:expr, $x:expr) => { insert!(shelf, spill, spilled, shelf_of($q as u32), $x) } }
    let early = n / 32;
    for i in 0..n / 4 {
        if spilled + 8 > cap { return false }
        // Spilling although shelves hold only 0.5 elements on average means the values are clustered
        if i == early && spilled > 4 + n / 1024 { return false }
        let x = load(4 * i);
        let (q, y);
        if FLOAT {
            // Adding 2^52 puts the integer part into the low bits
            let p = _mm256_mul_pd(_mm256_sub_pd(_mm256_castsi256_pd(x), vflo), vscale);
            q = _mm256_castpd_si256(_mm256_add_pd(_mm256_floor_pd(p), _mm256_set1_pd((1u64 << 52) as f64)));
            y = _mm256_castsi256_pd(x);
        } else {
            let d = _mm256_sub_epi64(x, vlo);
            q = _mm256_srl_epi64(d, vshift);
            y = _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(d, low), tag));
        }
        let (q0, q1) = (_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
        put!(_mm_cvtsi128_si64(q0), _mm256_permute4x64_pd::<0x00>(y));
        put!(_mm_extract_epi64::<1>(q0), _mm256_permute4x64_pd::<0x55>(y));
        put!(_mm_cvtsi128_si64(q1), _mm256_permute4x64_pd::<0xAA>(y));
        put!(_mm_extract_epi64::<1>(q1), _mm256_permute4x64_pd::<0xFF>(y));
    }
    for i in n & !3..n {
        let x = get(i);
        put!(position(x), _mm256_set1_pd(f64::from_bits(if FLOAT { x } else { (x - lo) & LOW | TAG })));
    }
    std::slice::from_raw_parts_mut(spill, spilled).sort_unstable_by(|a, b| a.0.cmp(&b.0).then(f64::from_bits(a.1).total_cmp(&f64::from_bits(b.1))));
    *spill.add(spilled) = (u64::MAX, 0);

    // Segment widths are powers of two, so shelves do not cross multiples of 2^61 even if the range exceeds it
    let step = if !FLOAT && range > LOW { (1usize << (61 - shift)) >> FRAC } else { SEG };
    let vout = _mm256_set1_epi64x(xout as i64);
    let (mut o, mut s, mut add) = (0, spill, lo);
    for seg in (0..SEG).step_by(step) {
        let vadd = _mm256_set1_epi64x(add as i64);
        for k in first(seg)..first(seg + step) {
            collect!(shelf, k, n, out, o, s,
                |y| if FLOAT { y } else { _mm256_xor_si256(_mm256_add_epi64(_mm256_and_si256(y, low), vadd), vout) },
                |y: u64| if FLOAT { y } else { (y & LOW).wrapping_add(add) ^ xout });
        }
        add = add.wrapping_add(1 << 61);
    }
    debug_assert_eq!(o, n);
    true
}}

/// Skew of a sorted sample of 32, from the narrowest width that holds 13 consecutive samples:
/// how many times denser than evenly spread values. Above 2, the shelves of [`sort`] overflow
pub fn crowding(narrowest: f64, range: f64) -> f64 { range * WINDOW as f64 / 33.0 / narrowest }
/// Number of sample gaps that [`crowding`] looks at
pub const WINDOW: usize = 12;

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    /// Varies range, size, spills and encoding, and checks the result and that giving up changes nothing
    #[test]
    fn shelves() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("bmi2") { return }
        let mut s = 7u64;
        let mut next = || { s = s.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1); (s ^ s >> 29).wrapping_mul(0xBF58_476D_1CE4_E5B9) };
        let (mut done, mut gave_up) = (0, 0);
        for round in 0..4000 {
            let n = 1 + next() as usize % if round % 50 == 0 { 40_000 } else { 1500 };
            let bits = [64, 63, 62, 61, 60, 40, 33, 32, 31, 20, 13][round % 11];
            let third = round % 5 == 0; // a range that is not a power of two
            let base = if bits == 64 { 0 } else { next() % (u64::MAX - (u64::MAX >> (64 - bits))) };
            let dense = next() % 4 == 0; // cluster some values so that shelves overflow
            let mut v: Vec<u64> = (0..n).map(|_| {
                let mut x = next() >> (64 - bits); if third { x = x / 3 + x / 7 }
                base + if dense && next() % 4 != 0 { x >> 9 } else { x }
            }).collect();
            if round % 3 == 0 && !third { v[0] = base; v[n - 1] = base + (u64::MAX >> (64 - bits)); }
            let flip = if round % 2 == 0 { 0 } else { 1 << 63 };
            let (lo, hi) = (*v.iter().min().unwrap(), *v.iter().max().unwrap());
            let mut want = v.clone(); want.sort_unstable();
            v.iter_mut().for_each(|x| *x ^= flip);
            let before = v.clone();
            let room = 3 * n + 200;
            let mut work = vec![0u64; room];
            let p = v.as_mut_ptr();
            if unsafe { super::sort(p, n, p, (flip, flip), (lo, hi), work.as_mut_ptr(), room) } {
                v.iter_mut().for_each(|x| *x ^= flip);
                assert!(v == want, "n {n} bits {bits}"); done += 1;
            } else { assert!(v == before); assert!(dense || bits < 32 || n < 400, "n {n} bits {bits} {third}"); gave_up += 1 }
        }
        assert!(done > 2000 && gave_up > 50, "{done} {gave_up}");
    }

    /// Skewed distributions of integers and floating-point numbers
    #[test]
    fn ranked() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("bmi2") { return }
        let mut s = 11u64;
        let mut next = || { s = s.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1); (s ^ s >> 29).wrapping_mul(0xBF58_476D_1CE4_E5B9) };
        let (mut done, mut gave_up) = (0, 0);
        for round in 0..3000 {
            let n = 1 + next() as usize % if round % 30 == 0 { 40_000 } else { 3000 };
            let (kind, float) = (round % 8, round % 3 > 0);
            let width = next() % 60;
            let mut v: Vec<u64> = (0..n).map(|_| {
                let u = (next() >> 11) as f64 / (1u64 << 53) as f64;
                let w = (next() >> 11) as f64 / (1u64 << 53) as f64;
                let x = match kind { 0 => u, 1 => (u + w) / 2.0, 2 => u * u * w, 3 => if w < 0.5 { u * 0.1 } else { 0.9 + u * 0.1 }, 4 => -(u + 1e-9).ln() / 21.0, 5 => (u * 50.0).floor() / 50.0, 7 => (u * 40.0).floor() / 41.0 + w * 0.001, _ => u * w };
                if float { ((x - 0.4) * f64::powi(2.0, width as i32 * 10 - 300)).to_bits() } else { ((x * u64::MAX as f64) as u64) >> width }
            }).collect();
            // Occasionally mix in special values
            if float && round % 5 == 0 { v[next() as usize % n] = [f64::NAN, -0.0, 0.0, f64::INFINITY, f64::MIN_POSITIVE / 8.0, -f64::NAN][round / 5 % 6].to_bits() }
            if !float && round % 5 == 0 { v[next() as usize % n] = [0, u64::MAX][round / 5 % 2] }
            let mut want = v.clone();
            if float { want.sort_unstable_by(|a, b| f64::from_bits(*a).total_cmp(&f64::from_bits(*b))) } else { want.sort_unstable() }
            let flip = if round % 2 == 0 { 0 } else { 1 << 63 };
            let range = (*v.iter().min().unwrap(), *v.iter().max().unwrap());
            for x in &mut v { *x = if float { *x } else { *x ^ flip } }
            let before = v.clone();
            let room = 6 * n + 2500;
            let mut work = vec![0u64; room];
            let (p, w) = (v.as_mut_ptr(), work.as_mut_ptr());
            let ok = unsafe {
                if float { super::sort_ranked::<true>(p, n, p, (0, 0), (0, 0), w, room) }
                else { super::sort_ranked::<false>(p, n, p, (flip, flip), range, w, room) }
            };
            if ok {
                if !float { v.iter_mut().for_each(|x| *x ^= flip) }
                assert!(v == want, "n {n} kind {kind} float {float} width {width}"); done += 1;
            } else { assert!(v == before); gave_up += 1 }
        }
        assert!(done > 1500 && gave_up > 50, "{done} {gave_up}");
    }
}
