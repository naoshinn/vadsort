//! AVX-512F in-place quicksort.
//!
//! Design:
//! 1. Finish at once if the input is a single ascending/descending run. Signed and floating-point types are mapped to unsigned, preserving order
//! 2. Pivot: column-wise median of 3 / ninther for small ranges, the median of 32 random samples for large ones
//! 3. Partition: set aside 4 or 8 vectors at both ends to make a gap, then write each vector to both sides without branches
//! 4. If the pivot equals an ancestor pivot, partition with `<=` to finish all equal elements at once
//! 5. Up to 16 vectors: column sort (optimal networks) -> transpose -> bitonic merge

use std::arch::x86_64::*;

/// Whether the CPU is about x86-64-v4 (std caches the result).
#[inline]
pub fn available() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq") && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("popcnt") && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
}

/// 8-bit mask -> permutation that moves lanes with a 1 to the front and lanes with a 0 to the back.
static PART8: [[u8; 8]; 256] = {
    let mut t = [[0u8; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut k, mut i) = (0, 0);
        while i < 16 {
            // i<8: lanes with mask 1, i>=8: lanes with mask 0
            let lane = i % 8;
            if ((m >> lane) & 1 == 1) == (i < 8) {
                t[m][k] = lane as u8;
                k += 1;
            }
            i += 1;
        }
        m += 1;
    }
    t
};

macro_rules! simd_sort {
    ($m:ident, $t:ident, $n:expr, $mask:ty,
     $min:ident, $max:ident, $set1:ident, $lt:ident, $le:ident, $perm:ident, $perm2:ident,
     $blend:ident, $loadu:ident, $mloadu:ident, $mstoreu:ident, $compress:ident, $sra:ident, $part:expr) => {
        pub mod $m {
            use super::*;
            type V = __m512i;
            const N: usize = $n;
            const BASE: usize = 16 * N;
            const PF: isize = 2048;
            /// From this size on, partition with 8-vector unrolling
            const WIDE: usize = 64 * N;

            const fn mk(kind: usize, d: usize) -> [$t; N] {
                let mut a = [0 as $t; N];
                let mut i = 0;
                while i < N {
                    a[i] = match kind {
                        0 => i ^ d,             // exchange at distance d
                        1 => i ^ (2 * d - 1),   // reverse within blocks of width 2d
                        2 => i / 2 + (i % 2) * N,         // zip lo (permutex2var)
                        _ => i / 2 + N / 2 + (i % 2) * N, // zip hi
                    } as $t;
                    i += 1;
                }
                a
            }
            /// The upper half of each block of width 2d
            const fn hi(d: usize) -> $mask {
                let mut m = 0;
                let mut i = 0;
                while i < N {
                    if i & d != 0 { m |= 1 << i }
                    i += 1;
                }
                m
            }

            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            fn load(a: &[$t; N]) -> V {
                unsafe { $loadu(a.as_ptr().cast()) }
            }

            /// Compare-exchange within a vector. REV=true reverses blocks, false uses distance D.
            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            fn step<const D: usize, const REV: bool>(v: V) -> V {
                let idx = load(const { &mk(REV as usize, D) });
                let w = $perm(idx, v);
                $blend(const { hi(D) }, $min(v, w), $max(v, w))
            }

            /// Sorts a bitonic vector in ascending order. Runs only distances below `from`.
            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            fn finish<const FROM: usize>(mut v: V) -> V {
                if FROM > 8 { v = step::<8, false>(v) }
                if FROM > 4 { v = step::<4, false>(v) }
                if FROM > 2 { v = step::<2, false>(v) }
                if FROM > 1 { v = step::<1, false>(v) }
                v
            }

            /// Permutation of the 2N lanes of two concatenated vectors (a, b).
            /// Layout F_d puts partners at distance d into the same lane number: output i <- input f(d, i).
            const fn f(d: usize, i: usize) -> usize {
                if d == 0 || d >= N { return i } // the original layout (d >= N only occurs when constants of unused branches are evaluated)
                let (hi_vec, lane) = (i / N, i % N);
                // The top bit of `lane` is the original vector; insert hi_vec at position d of the remaining bits
                let (src, r) = (lane / (N / 2), lane % (N / 2));
                src * N + ((r / d) * 2 + hi_vec) * d + r % d
            }
            /// Table that converts layout F_from to F_to.
            const fn remap(from: usize, to: usize, half: usize) -> [$t; N] {
                let mut a = [0 as $t; N];
                let mut i = 0;
                while i < N {
                    let want = f(to, half * N + i);
                    let mut j = 0;
                    while f(from, j) != want { j += 1 }
                    a[i] = j as $t;
                    i += 1;
                }
                a
            }
            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            fn remap2<const FROM: usize, const TO: usize>(x: V, y: V) -> (V, V) {
                ($perm2(x, load(const { &remap(FROM, TO, 0) }), y),
                 $perm2(x, load(const { &remap(FROM, TO, 1) }), y))
            }
            /// `finish` for two vectors at once. Repacking halves the number of min/max.
            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            fn finish2<const FROM: usize>(mut x: V, mut y: V) -> (V, V) {
                macro_rules! go { ($a:expr, $b:expr) => {{
                    (x, y) = remap2::<$a, $b>(x, y);
                    (x, y) = ($min(x, y), $max(x, y));
                }}}
                if FROM == 16 { go!(0, 8); go!(8, 4); }
                if FROM == 8 { go!(0, 4); }
                if FROM >= 8 { go!(4, 2); }
                if FROM == 4 { go!(0, 2); }
                if FROM >= 4 { go!(2, 1); }
                if FROM == 2 { go!(0, 1); }
                remap2::<1, 0>(x, y)
            }
            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            fn finish_all<const FROM: usize, const R: usize>(a: &mut [V; R]) {
                if R == 1 { a[0] = finish::<FROM>(a[0]); return }
                for i in 0..R / 2 {
                    (a[2 * i], a[2 * i + 1]) = finish2::<FROM>(a[2 * i], a[2 * i + 1]);
                }
            }

            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            fn cas<const R: usize>(a: &mut [V; R], i: usize, j: usize) {
                let (x, y) = (a[i], a[j]);
                a[i] = $min(x, y);
                a[j] = $max(x, y);
            }

            /// Sorts within one vector
            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            fn sort1(mut v: V) -> V {
                v = step::<1, true>(v);
                if N > 2 { v = finish::<2>(step::<2, true>(v)) }
                if N > 4 { v = finish::<4>(step::<4, true>(v)) }
                if N > 8 { v = finish::<8>(step::<8, true>(v)) }
                v
            }

            /// Sorts n elements, at most R vectors.
            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            unsafe fn net<const R: usize>(p: *mut $t, n: usize) { unsafe {
                debug_assert!(n <= R * N && n > (R / 2) * N || R == 1 && n <= N);
                let inf = _mm512_set1_epi64(-1);
                let mut a = [inf; R];
                // The first half is always full. Only the second half is masked (invalid lanes are not touched)
                let mask = |i: usize| -> $mask {
                    let k = n.saturating_sub(i * N).min(N) as u32;
                    _bzhi_u32(u32::MAX, k) as $mask
                };
                for i in 0..R / 2 { a[i] = $loadu(p.add(i * N).cast()) }
                for i in R / 2..R { a[i] = $mloadu(inf, mask(i), p.wrapping_add(i * N).cast()) }
                // Column sort
                {
                    let a = &mut a;
                    if R == 2 { cas(a, 0, 1) }
                    if R == 4 { net4_list!(run_net cas a) }
                    if R == 8 { net8_list!(run_net cas a) }
                    if R == 16 { net16_list!(run_net cas a) }
                }
                // log2(R) zips = a partial transpose, giving ascending runs of length R
                let (zl, zh) = (load(const { &mk(2, 0) }), load(const { &mk(3, 0) }));
                let zip = |a: &mut [V; R]| {
                    let b = *a;
                    for i in 0..R / 2 {
                        a[2 * i] = $perm2(b[i], zl, b[i + R / 2]);
                        a[2 * i + 1] = $perm2(b[i], zh, b[i + R / 2]);
                    }
                };
                if R >= 2 { zip(&mut a) }
                if R >= 4 { zip(&mut a) }
                if R >= 8 { zip(&mut a) }
                if R >= 16 { zip(&mut a) }
                // Grow the runs to N within each vector
                macro_rules! grow { ($d:literal) => {
                    if R <= $d && N > $d {
                        for v in a.iter_mut() { *v = step::<$d, true>(*v) }
                        if $d > 1 { finish_all::<$d, R>(&mut a) }
                    }
                }}
                grow!(1); grow!(2); grow!(4); grow!(8);
                // Bitonic merge across vectors
                if R >= 2 && R <= N { merge::<1, R>(&mut a) }
                if R >= 4 && R <= 2 * N { merge::<2, R>(&mut a) }
                if R >= 8 { merge::<4, R>(&mut a) }
                if R >= 16 { merge::<8, R>(&mut a) }
                for i in 0..R / 2 { _mm512_storeu_si512(p.add(i * N).cast(), a[i]) }
                for i in R / 2..R { $mstoreu(p.wrapping_add(i * N).cast(), mask(i), a[i]) }
            }}

            /// Merges pairs of ascending runs of L vectors.
            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            fn merge<const L: usize, const R: usize>(a: &mut [V; R]) {
                let rev = load(const { &mk(1, N / 2) });
                for b in 0..R / (2 * L) {
                    for i in 0..L {
                        let (i, j) = (2 * L * b + i, 2 * L * b + 2 * L - 1 - i);
                        let (x, y) = (a[i], $perm(rev, a[j]));
                        a[i] = $min(x, y);
                        a[j] = $max(x, y);
                    }
                }
                if L >= 8 { cross::<4, R>(a) }
                if L >= 4 { cross::<2, R>(a) }
                if L >= 2 { cross::<1, R>(a) }
                finish_all::<N, R>(a);
            }
            /// Compare-exchange at a distance of D vectors
            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            fn cross<const D: usize, const R: usize>(a: &mut [V; R]) {
                for i in 0..R { if i & D == 0 { cas(a, i, i + D) } }
            }

            #[inline(never)]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            unsafe fn net8(p: *mut $t, n: usize) { unsafe { net::<8>(p, n) } }
            #[inline(never)]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            unsafe fn net16(p: *mut $t, n: usize) { unsafe { net::<16>(p, n) } }

            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            unsafe fn small(p: *mut $t, n: usize) { unsafe {
                if n < 2 { return }
                if n <= N { net::<1>(p, n) }
                else if n <= 2 * N { net::<2>(p, n) }
                else if n <= 4 * N { net::<4>(p, n) }
                else if n <= 8 * N { net8(p, n) }
                else { net16(p, n) }
            }}

            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            fn cmp<const LE: bool>(v: V, piv: V) -> $mask {
                if LE { $le(v, piv) } else { $lt(v, piv) }
            }

            /// Moves `< piv` (`<=` if LE) to the front and returns the count. Requires n >= 8N.
            #[inline(never)]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            unsafe fn partition<const LE: bool, const U: usize>(p: *mut $t, n: usize, piv: $t) -> usize { unsafe {
                debug_assert!(n >= 2 * U * N);
                let b: usize = const { U * N };
                let pv = $set1(piv as _);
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
                        // Prefetch the reads going from both ends to the middle (prefetching out of bounds is harmless)
                        let ahead = src.cast::<u8>().wrapping_offset(if left { PF } else { -PF });
                        for i in 0..U { _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(64 * i).cast()) }
                    }
                    rl += b * left as usize;
                    rr -= b * !left as usize;
                    let mut vs = [pv; U];
                    for (i, v) in vs.iter_mut().enumerate() { *v = $loadu(src.add(i * N).cast()) }
                    for v in vs {
                        let m = cmp::<LE>(v, pv);
                        let c = m.count_ones() as usize;
                        let (x, y) = $part(m, v);
                        _mm512_storeu_si512(p.add(wl).cast(), x);
                        _mm512_storeu_si512(p.add(wr - N).cast(), y);
                        wl += c;
                        wr -= N - c;
                    }
                }
                let r = rr - rl;
                // rl + UN <= rr + UN <= n, so a fixed length can be read (avoids a memcpy call)
                std::ptr::copy_nonoverlapping(p.add(rl), bp.add(2 * b), b);
                let total = 2 * b + r;
                let mut i = 0;
                while i < total {
                    let k = (total - i).min(N);
                    let valid = (u32::MAX >> (32 - k)) as $mask;
                    let v = $loadu(bp.add(i).cast());
                    let m = cmp::<LE>(v, pv);
                    let (lo, hi) = (m & valid, !m & valid);
                    let (cl, ch) = (lo.count_ones(), hi.count_ones());
                    let low = |c: u32| ((1u32 << c) - 1) as $mask;
                    $mstoreu(p.add(wl).cast(), low(cl), $compress(lo, v));
                    wl += cl as usize;
                    wr -= ch as usize;
                    $mstoreu(p.add(wr).cast(), low(ch), $compress(hi, v));
                    i += N;
                }
                debug_assert_eq!(wl, wr);
                wl
            }}

            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            unsafe fn pivot(p: *const $t, n: usize, rng: &mut u64) -> $t { unsafe {
                if n < 1024 * N / 8 {
                    // Small range: column-wise median of vectors at 3 (or 9) distant places -> N medians
                    let med3 = |a: V, b: V, c: V| $max($min(a, b), $min($max(a, b), c));
                    let k = if n < 64 * N { 3 } else { 9 };
                    let w = (n - N) / k;
                    let mut a = [$set1(0); 9];
                    for (i, v) in a[..k].iter_mut().enumerate() {
                        *rng = rng.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1);
                        let o = ((*rng >> 32) * w as u64) >> 32;
                        *v = $loadu(p.add(i * w + o as usize).cast());
                    }
                    let mut m = med3(a[0], a[1], a[2]);
                    if k == 9 { m = med3(m, med3(a[3], a[4], a[5]), med3(a[6], a[7], a[8])) }
                    let mut s = [0 as $t; N];
                    _mm512_storeu_si512(s.as_mut_ptr().cast(), sort1(m));
                    return s[N / 2];
                }
                const S: usize = 32;
                let mut s = [0 as $t; S];
                let w = n / S;
                let mut x = *rng;
                for i in 0..S / 2 {
                    x = x.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1);
                    // Derive two positions within each range [0, w) from the high and middle bits of one random number
                    let o1 = ((x >> 32) * w as u64) >> 32;
                    let o2 = (((x >> 16) & 0xFFFF_FFFF) * w as u64) >> 32;
                    s[2 * i] = *p.add(2 * i * w + o1 as usize);
                    s[2 * i + 1] = *p.add((2 * i + 1) * w + o2 as usize);
                }
                *rng = x;
                small(s.as_mut_ptr(), S);
                s[S / 2]
            }}

            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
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

            /// Order-preserving conversion to unsigned. KIND = 0: unsigned / 1: signed / 2: floating point (total_cmp)
            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            fn enc<const KIND: u8>(v: V) -> V {
                let sign = $set1((1 as $t).rotate_right(1) as _);
                match KIND {
                    0 => v,
                    1 => _mm512_xor_si512(v, sign),
                    // Flip all bits if negative, only the sign bit otherwise
                    _ => _mm512_xor_si512(v, _mm512_or_si512($sra::<{ $t::BITS - 1 }>(v), sign)),
                }
            }
            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            fn dec<const KIND: u8>(v: V) -> V {
                if KIND < 2 { return enc::<KIND>(v) }
                let sign = $set1((1 as $t).rotate_right(1) as _);
                let neg = $sra::<{ $t::BITS - 1 }>(_mm512_xor_si512(v, sign));
                _mm512_xor_si512(v, _mm512_or_si512(neg, sign))
            }
            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            unsafe fn map<const KIND: u8, const DEC: bool>(p: *mut $t, n: usize) { unsafe {
                if KIND == 0 { return }
                let f = |v: V| if DEC { dec::<KIND>(v) } else { enc::<KIND>(v) };
                let mut i = 0;
                while i + N <= n {
                    _mm512_storeu_si512(p.add(i).cast(), f($loadu(p.add(i).cast())));
                    i += N;
                }
                let m = _bzhi_u32(u32::MAX, (n - i) as u32) as $mask;
                $mstoreu(p.add(i).cast(), m, f($mloadu(_mm512_setzero_si512(), m, p.add(i).cast())));
            }}

            /// Whether the input is a single run. Some(false): non-decreasing, Some(true): strictly decreasing.
            /// Random input leaves at the first comparison. n >= 2.
            #[inline]
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
            unsafe fn single_run<const KIND: u8>(p: *const $t, n: usize) -> Option<bool> { unsafe {
                // There are m = n-1 adjacent pairs. Bit i of lt(k) = (p[k+i+1] < p[k+i])
                let m = n - 1;
                let lt = |k: usize| $lt(enc::<KIND>($loadu(p.add(k + 1).cast())), enc::<KIND>($loadu(p.add(k).cast())));
                if m < N {
                    let valid = ((1u32 << m) - 1) as $mask;
                    let z = _mm512_setzero_si512();
                    let a = enc::<KIND>($mloadu(z, valid, p.cast()));
                    let b = enc::<KIND>($mloadu(z, valid, p.add(1).cast()));
                    let r = $lt(b, a) & valid;
                    return if r == 0 { Some(false) } else if r == valid { Some(true) } else { None };
                }
                let first = lt(0);
                let desc = first & 1 == 1;
                let want: $mask = if desc { !0 } else { 0 };
                if first != want { return None }
                let mut i = N;
                while i + 4 * N <= m {
                    let bad = (lt(i) ^ want) | (lt(i + N) ^ want) | (lt(i + 2 * N) ^ want) | (lt(i + 3 * N) ^ want);
                    if bad != 0 { return None }
                    i += 4 * N;
                }
                while i + N <= m {
                    if lt(i) != want { return None }
                    i += N;
                }
                // Read the tail as one last, overlapping vector
                if lt(m - N) != want { return None }
                Some(desc)
            }}

            /// Checks the fallback path taken at the depth limit
            #[cfg(test)]
            #[test]
            fn depth_limit() {
                if !available() { return }
                for limit in 0..6 {
                    let mut x = 1u64;
                    let mut v: Vec<$t> = (0..50_000).map(|_| { x = x.wrapping_mul(0xD134_2543_DE82_EF95) .wrapping_add(1); (x >> 20) as $t }).collect();
                    let mut e = v.clone();
                    e.sort();
                    unsafe { quick(v.as_mut_ptr(), v.len(), None, limit, &mut 7) };
                    assert_eq!(v, e);
                }
            }

            /// # Safety
            /// `avx512::available()` must be true.
            #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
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
                    map::<KIND, false>(p, n);
                    quick(p, n, None, 2 * n.ilog2(), &mut rng);
                    map::<KIND, true>(p, n);
                }
            }
        }
    };
}

/// (vector with mask-1 lanes packed to the front, vector with mask-0 lanes packed to the back). Other lanes are arbitrary.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
fn part64(m: u8, v: __m512i) -> (__m512i, __m512i) {
    let idx = unsafe { _mm_loadl_epi64(PART8[m as usize].as_ptr().cast()) };
    let x = _mm512_permutexvar_epi64(_mm512_cvtepu8_epi64(idx), v);
    (x, x)
}
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt,bmi1,bmi2")]
fn part32(m: u16, v: __m512i) -> (__m512i, __m512i) {
    // ROT[16 - c ..] are the indices that rotate back by c
    static ROT: [u32; 32] = {
        let mut t = [0; 32];
        let mut i = 0;
        while i < 32 { t[i] = i as u32 % 16; i += 1 }
        t
    };
    let lo = _mm512_maskz_compress_epi32(m, v);
    let hi = _mm512_maskz_compress_epi32(!m, v);
    // SAFETY: 0 <= 16 - c <= 16
    let rot = unsafe { _mm512_loadu_si512(ROT.as_ptr().add(16 - m.count_ones() as usize).cast()) };
    (lo, _mm512_permutexvar_epi32(rot, hi))
}

simd_sort!(u64s, u64, 8, __mmask8, _mm512_min_epu64, _mm512_max_epu64, _mm512_set1_epi64,
    _mm512_cmplt_epu64_mask, _mm512_cmple_epu64_mask, _mm512_permutexvar_epi64, _mm512_permutex2var_epi64,
    _mm512_mask_blend_epi64, _mm512_loadu_si512, _mm512_mask_loadu_epi64, _mm512_mask_storeu_epi64,
    _mm512_maskz_compress_epi64, _mm512_srai_epi64, part64);
simd_sort!(u32s, u32, 16, __mmask16, _mm512_min_epu32, _mm512_max_epu32, _mm512_set1_epi32,
    _mm512_cmplt_epu32_mask, _mm512_cmple_epu32_mask, _mm512_permutexvar_epi32, _mm512_permutex2var_epi32,
    _mm512_mask_blend_epi32, _mm512_loadu_si512, _mm512_mask_loadu_epi32, _mm512_mask_storeu_epi32,
    _mm512_maskz_compress_epi32, _mm512_srai_epi32, part32);
