//! Hybrid of distribution sorts and a SIMD quicksort. Working memory is about 1.8 MB + 0.4% of the input.
//!
//! 1. Counting sort when there seem to be few distinct values (narrow range, or multiples of 2^z)
//! 2. Large inputs: distribute by the top digit into up to 2^11 buckets (MSD, block-wise and in place like IPS4o).
//!    If one value dominates, just count it and sort the rest
//! 3. Buckets that fit in cache: tana sort (tana.rs) for 64-bit keys that are spread evenly. Otherwise two LSD passes over the top log2(n)+EXTRA bits, then insertion sort
//! 0. Nearly sorted input is finished by insertion sort with a cost limit (exponential search + binary search + memmove).
//!    If a long prefix is sorted, only the rest is sorted and then merged
//! 4. Small or skewed ranges: SIMD quicksort

use std::mem::MaybeUninit;
use std::sync::{Barrier, Mutex, atomic::{AtomicUsize, Ordering::Relaxed}};

/// A raw pointer shared between threads. The user guarantees that written ranges do not overlap
#[derive(Clone, Copy)]
struct Shared<T>(*mut T);
// SAFETY: see above
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}
impl<T> Shared<T> {
    fn at(self, i: usize) -> *mut T { self.0.wrapping_add(i) }
}

macro_rules! hybrid {
    ($m:ident, $t:ident, $i:ident, $f:ident, $small:expr $(, $feat:literal)?) => {
        pub mod $m {
            use super::*;
            const LINE: usize = 64 / size_of::<$t>();
            /// Below this, use the SIMD quicksort
            pub const SMALL: usize = $small;
            /// Up to this size a bucket is a leaf, sorted within the L2 cache together with its working memory
            const LEAF: usize = 1 << 16;
            /// Target size of a bucket after MSD distribution (log2)
            const TARGET: u32 = 14;
            const MSD_MAX: u32 = 11;
            const DIGIT_MAX: u32 = 11;
            const COUNT_BITS: u32 = 12;
            /// Elements in one distribution block (256 B)
            const BLOCK: usize = 256 / size_of::<$t>();
            /// Minimum number of elements for guessing slots in `lsd`
            const GUESS_MIN: usize = 1 << 12;
            /// Working memory of a leaf, as a multiple of its size: n elements for LSD, 2n u32 for the counting table
            const HOT: usize = if size_of::<$t>() == 8 { 1 } else { 2 };
            /// Whether tana sort (tana.rs) is available
            const SHELF: bool = cfg!(target_arch = "x86_64") && size_of::<$t>() == 8 && (false $(|| !$feat.is_empty())?);
            /// Working memory for leaves after distribution. Tana sort needs 2.25 times the leaf + 130 (untouched parts cost no memory)
            const ROOM: usize = if SHELF { 5 * LEAF / 2 } else { HOT * LEAF };
            const TRUST: i32 = 32;
            /// Target size of the parts made by `rank_split`
            const PART: usize = 512;
            const SAMPLE: usize = 256;
            /// Below this, do not parallelize
            const PAR_MIN: usize = 1 << 17;
            /// Unit of work for parallel counting and similar steps
            const CHUNK: usize = 1 << 17;
            /// The parallel version bypasses the cache when writing more than this (bytes)
            const STREAM: usize = 16 << 20;
            /// How many blocks ahead to prefetch while permuting blocks
            const AHEAD: usize = 1;
            /// Extra bits LSD looks at beyond log2(n). The collision rate is about 2^-EXTRA
            const EXTRA: u32 = 3;

            /// Order-preserving conversion to an unsigned integer (key). K = 0: unsigned / 1: signed / 2: floating point.
            /// An array holds either original bit patterns (RAW) or keys. Output is always original bit patterns.
            #[inline(always)]
            fn enc<const K: u8>(x: $t) -> $t {
                const S: $t = 1 << ($t::BITS - 1);
                match K { 0 => x, 1 => x ^ S, _ => x ^ (sign(x) | S) }
            }
            #[inline(always)]
            fn dec<const K: u8>(x: $t) -> $t {
                const S: $t = 1 << ($t::BITS - 1);
                match K { 0 => x, 1 => x ^ S, _ => x ^ (sign(!x) | S) }
            }
            #[inline(always)]
            fn get<const K: u8, const RAW: bool>(x: $t) -> $t { if RAW { enc::<K>(x) } else { x } }

            /// Copies the top bit to every bit (an arithmetic shift, so it cannot turn into a branch)
            #[inline(always)]
            fn sign(x: $t) -> $t { (x as $i >> ($t::BITS - 1)) as $t }

            /// Monotone map from a key to [0, 2^b).
            #[derive(Clone, Copy)]
            enum Map {
                /// (x - lo) >> shift
                Bits { lo: $t, shift: u32 },
                /// (x - lo) * scale as a floating-point value. Monotone even with rounding.
                Linear { lo: $f, scale: $f },
            }
            /// Picks a map from the key range [lo, hi] and the sample in it. Returns (map, bits, spread of the sample)
            #[inline]
            $(#[target_feature(enable = $feat)])?
            fn choose<const K: u8>(lo: $t, hi: $t, b: u32, sample: &[$t]) -> (Map, u32, u32) {
                let bits = $t::BITS - (hi - lo).leading_zeros();
                let bb = b.min(bits);
                let spread = |m: Map, b: u32| {
                    let s = b.saturating_sub(6);
                    sample.iter().fold(0u64, |a, &x| a | 1 << ((apply(m, x) >> s) & 63)).count_ones()
                };
                let mb = Map::Bits { lo, shift: bits - bb };
                let sb = spread(mb, bb);
                if K == 2 {
                    let (l, h) = ($f::from_bits(dec::<K>(lo)), $f::from_bits(dec::<K>(hi)));
                    let scale = ((1u32 << b) as $f - 1.0) / (h - l);
                    if l.is_finite() && h.is_finite() && scale.is_normal() {
                        let ml = Map::Linear { lo: l, scale };
                        let sl = spread(ml, b);
                        if sl > sb { return (ml, b, sl) }
                    }
                }
                (mb, bb, sb)
            }
            #[inline(always)]
            fn apply(m: Map, x: $t) -> usize {
                match m {
                    Map::Bits { lo, shift } => ((x - lo) >> shift) as usize,
                    Map::Linear { lo, scale } => linear(x, lo, scale),
                }
            }
            #[inline(always)]
            fn linear(x: $t, lo: $f, scale: $f) -> usize {
                let v = ($f::from_bits(dec::<2>(x)) - lo) * scale;
                // SAFETY: x is within the finite range [lo, hi], so v fits in [0, 2^b) and is not NaN
                unsafe { v.to_int_unchecked::<i32>() as usize }
            }

            #[repr(align(64))]
            struct Line(#[allow(dead_code)] [$t; LINE]);

            struct Ctx {
                /// Sorts as the original type / as unsigned integers
                quick_raw: fn(&mut [$t]),
                quick_key: fn(&mut [$t]),
                /// Warm working memory reused by leaves (`room` elements, at least HOT times the leaf size)
                hot: *mut $t,
                room: usize,
                /// If false, leaves use only the SIMD quicksort (32-bit types)
                radix: bool,
                /// Whether to try assigning slots without counting. Turned off after one miss
                guess: std::cell::Cell<bool>,
                /// Trust in tana sort. Grows a little on success, drops a lot on failure; negative means stop trying
                trust: std::cell::Cell<i32>,
            }

            /// If `radix` is false, only counting sort is tried and everything else goes to `quick`.
            $(#[target_feature(enable = $feat)])?
            pub fn sort<const K: u8>(v: &mut [$t], quick_raw: fn(&mut [$t]), quick_key: fn(&mut [$t]), radix: bool) {
                let n = v.len();
                if n < SMALL { return quick_raw(v) }
                let e = enc::<K>;
                let done = nearly_sorted::<K>(v);
                if done == n { return }
                if done >= n / 3 && worth_merging::<K>(&v[..done], n) {
                    // A long prefix is sorted: sort only the rest and merge
                    let mut tail: Vec<$t> = Vec::new();
                    if tail.try_reserve_exact(n - done).is_ok() {
                        sort::<K>(&mut v[done..], quick_raw, quick_key, radix);
                        return merge_tail::<K>(v, done, &mut tail);
                    }
                }
                let p = v.as_mut_ptr();
                if !radix || n > u32::MAX as usize {
                    // Check the whole array only if a sample of 32 suggests a narrow range
                    let s: [$t; 32] = std::array::from_fn(|i| e(v[i * (n / 32)]));
                    if !try_count::<K, true>(v, p, &s) { quick_raw(v) }
                    return;
                }
                let mut hot: Vec<MaybeUninit<$t>> = Vec::new();
                // If the whole input is one leaf, take extra room for guessed slots. Leaves after distribution are small enough for the normal size
                let room = if SHELF && n <= LEAF || (GUESS_MIN..=LEAF).contains(&n) { 4 * n } else if n <= LEAF { HOT * n } else { ROOM };
                if hot.try_reserve_exact(room).is_err() { return quick_raw(v) }
                let cx = Ctx { quick_raw, quick_key, hot: hot.as_mut_ptr().cast(), room, radix: true, guess: std::cell::Cell::new(true), trust: std::cell::Cell::new(TRUST) };
                // SAFETY: p has n elements and `hot` has the room leaves need. Leaves only read what they wrote to `hot`.
                unsafe { if n <= LEAF { leaf::<K, true>(p, n, p, None, &cx) } else { msd::<K, true>(p, n, 4, &cx) } }
            }

            /// Parallel version. Uses `threads` threads and allocates working memory as large as the input.
            $(#[target_feature(enable = $feat)])?
            pub fn sort_parallel<const K: u8>(
                v: &mut [$t], quick_raw: fn(&mut [$t]), quick_key: fn(&mut [$t]), radix: bool, threads: usize, depth: u32,
            ) {
                let n = v.len();
                let sequential = |v: &mut [$t]| sort::<K>(v, quick_raw, quick_key, radix);
                if threads < 2 || n < PAR_MIN || depth == 0 { return sequential(v) }
                let done = nearly_sorted::<K>(v);
                if done == n { return }
                // Merging is single-threaded, so do it only if little remains or a rotation is enough
                let rest_is_sorted = done >= n / 3 && enc::<K>(v[n - 1]) < enc::<K>(v[0]) && ascending::<K, false>(v, done) == n;
                if (done >= n / 8 * 7 || rest_is_sorted) && worth_merging::<K>(&v[..done], n) {
                    let mut tail: Vec<$t> = Vec::new();
                    if tail.try_reserve_exact(n - done).is_ok() {
                        sort_parallel::<K>(&mut v[done..], quick_raw, quick_key, radix, threads, depth);
                        return merge_tail::<K>(v, done, &mut tail);
                    }
                }
                let mut s: [$t; SAMPLE] = std::array::from_fn(|i| enc::<K>(v[i * (n / SAMPLE) + (i * 7919) % (n / SAMPLE)]));
                s.sort_unstable();
                if par_count::<K>(v, &s, threads) { return }
                let (h, count) = mode(&s);
                if count >= SAMPLE / 4 {
                    // Remove and count the dominant value with all threads
                    let h = dec::<K>(h);
                    let kept = Mutex::new(vec![]);
                    let chunks = Mutex::new(v.chunks_mut(CHUNK).enumerate());
                    std::thread::scope(|sc| for _ in 0..threads { sc.spawn(|| loop {
                        let Some((i, c)) = chunks.lock().unwrap().next() else { break };
                        // SAFETY: running with the same instruction set as this function
                        #[allow(unused_unsafe)]
                        let left = unsafe { squeeze(c, h) };
                        kept.lock().unwrap().push((i * CHUNK, left));
                    }); });
                    let mut kept = kept.into_inner().unwrap();
                    kept.sort_unstable();
                    let mut c = 0;
                    for (at, left) in kept { v.copy_within(at..at + left, c); c += left }
                    if c > 1 { sort_parallel::<K>(&mut v[..c], quick_raw, quick_key, radix, threads, depth - 1) }
                    let (a, b) = make_room::<K>(v, c, h);
                    return par_fill(v[a..b].chunks_mut(CHUNK).map(|p| (p, h)).collect(), threads);
                }
                let (lo, hi) = (s[0], s[SAMPLE - 1]);

                let mut mem: Vec<Line> = Vec::new();
                if mem.try_reserve_exact(n / LINE + 1).is_err() { return sequential(v) }
                let tmp = Shared(mem.as_mut_ptr().cast::<$t>());
                // Use at least 8 buckets per thread so that no thread runs idle
                let f = (n.ilog2() + 1 - TARGET).max(threads.ilog2() + 4).clamp(5, MSD_MAX);
                let (map, f, _) = choose::<K>(lo, hi, f, &s);
                let big = match map {
                    Map::Bits { lo, shift } => par_split::<K>(v, tmp, 1 << f, |x| ((x.max(lo).min(hi) - lo) >> shift) as usize, quick_raw, quick_key, radix, threads),
                    Map::Linear { lo: l, scale } => par_split::<K>(v, tmp, 1 << f, |x| linear(x.max(lo).min(hi), l, scale), quick_raw, quick_key, radix, threads),
                };
                // Buckets too large for one thread are distributed again by all threads
                for (a, b) in big { sort_parallel::<K>(&mut v[a..b], quick_raw, quick_key, radix, threads, depth - 1) }
            }

            /// If there are few distinct values, count and write them with all threads.
            $(#[target_feature(enable = $feat)])?
            fn par_count<const K: u8>(v: &mut [$t], sample: &[$t; SAMPLE], threads: usize) -> bool {
                const W: usize = 1 << COUNT_BITS;
                let (lo, hi) = (sample[0], sample[SAMPLE - 1]);
                let z = stride(sample);
                let kinds = (hi - lo) >> z;
                if kinds >= W as $t { return false }
                let min = table_min(lo, kinds, z, W as $t);
                let (total, bad) = (Mutex::new([0usize; W]), AtomicUsize::new(0));
                let chunks = Mutex::new(v.chunks(CHUNK));
                std::thread::scope(|sc| for _ in 0..threads { sc.spawn(|| {
                    let mut sum = [0usize; W];
                    while bad.load(Relaxed) == 0 {
                        let Some(c) = chunks.lock().unwrap().next() else { break };
                        // SAFETY: running with the same instruction set as this function
                        #[allow(unused_unsafe)]
                        match unsafe { tally::<K, true, W>(c, min, z) } {
                            Some(h) => for i in 0..W { sum[i] += h[i] as usize },
                            None => bad.store(1, Relaxed),
                        }
                    }
                    let mut t = total.lock().unwrap();
                    for i in 0..W { t[i] += sum[i] }
                }); });
                if bad.into_inner() != 0 { return false }
                let mut parts = vec![];
                let mut rest = v;
                for (i, &c) in total.into_inner().unwrap().iter().enumerate() {
                    let (a, b) = rest.split_at_mut(c);
                    let x = dec::<K>(min.wrapping_add((i as $t) << z));
                    parts.extend(a.chunks_mut(CHUNK).map(|p| (p, x)));
                    rest = b;
                }
                par_fill(parts, threads);
                true
            }

            /// Fills the (range, value) pairs using all threads.
            fn par_fill(parts: Vec<(&mut [$t], $t)>, threads: usize) {
                let parts = Mutex::new(parts.into_iter());
                std::thread::scope(|sc| for _ in 0..threads { sc.spawn(|| loop {
                    let Some((p, x)) = parts.lock().unwrap().next() else { break };
                    p.fill(x);
                }); });
            }

            /// Distributes v into k buckets by `key`, sorts each and writes it back to v. Returns the buckets that were too large to sort.
            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            fn par_split<const K: u8>(
                v: &mut [$t], tmp: Shared<$t>, k: usize, key: impl Fn($t) -> usize + Sync,
                quick_raw: fn(&mut [$t]), quick_key: fn(&mut [$t]), radix: bool, threads: usize,
            ) -> Vec<(usize, usize)> {
                let n = v.len();
                // Cut finer than the number of threads and hand out first come, first served, so that faster cores do more
                let stripes = (4 * threads).min(n / (1 << 15)).max(1);
                let stripe = |i: usize| (n * i / stripes, n * (i + 1) / stripes);
                let too_big = (4 * LEAF).max(n / threads);
                let data = Shared(v.as_mut_ptr());
                let mut at = vec![0usize; stripes * k]; // [i * k + b]: bucket b of stripe i. First its count, then where to write
                let mut bounds = vec![0usize; k + 1];
                let (at_p, bounds_p) = (Shared(at.as_mut_ptr()), Shared(bounds.as_mut_ptr()));
                let next: [AtomicUsize; 3] = Default::default();
                let (barrier, big) = (Barrier::new(threads), Mutex::new(vec![]));
                let work = || {
                    // SAFETY: `next` gives each stripe and bucket to exactly one thread, and written ranges do not overlap.
                    // A barrier separates the steps, so only data finished in an earlier step is read.
                    unsafe {
                        loop {
                            let i = next[0].fetch_add(1, Relaxed);
                            if i >= stripes { break }
                            let (a, b) = stripe(i);
                            par_histogram::<K>(std::slice::from_raw_parts(data.at(a), b - a), &key, std::slice::from_raw_parts_mut(at_p.at(i * k), k));
                        }
                        if barrier.wait().is_leader() {
                            let mut sum = 0;
                            for b in 0..k {
                                *bounds_p.at(b) = sum;
                                for i in 0..stripes { let p = at_p.at(i * k + b); let c = *p; *p = sum; sum += c }
                            }
                            *bounds_p.at(k) = sum;
                        }
                        barrier.wait();
                        loop {
                            let i = next[1].fetch_add(1, Relaxed);
                            if i >= stripes { break }
                            let (a, b) = stripe(i);
                            par_scatter::<K>(std::slice::from_raw_parts(data.at(a), b - a), tmp.at(0), &key, std::slice::from_raw_parts(at_p.at(i * k), k), n * size_of::<$t>() > STREAM);
                        }
                        barrier.wait();
                        let mut hot: Vec<MaybeUninit<$t>> = Vec::with_capacity(ROOM);
                        let cx = Ctx { quick_raw, quick_key, hot: hot.as_mut_ptr().cast(), room: ROOM, radix, guess: std::cell::Cell::new(true), trust: std::cell::Cell::new(TRUST) };
                        loop {
                            let b = next[2].fetch_add(1, Relaxed);
                            if b >= k { break }
                            let (s, e) = (*bounds_p.at(b), *bounds_p.at(b + 1));
                            let (from, to, m) = (tmp.at(s), data.at(s), e - s);
                            if m == 0 { continue }
                            if m <= LEAF { leaf::<K, true>(from, m, to, None, &cx); continue }
                            std::ptr::copy_nonoverlapping(from, to, m);
                            if m > too_big { big.lock().unwrap().push((s, e)) }
                            else if radix { msd::<K, true>(to, m, 4, &cx) }
                            else { quick_raw(std::slice::from_raw_parts_mut(to, m)) }
                        }
                    }
                };
                std::thread::scope(|sc| { for _ in 1..threads { sc.spawn(work); } work() });
                big.into_inner().unwrap()
            }

            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            fn par_histogram<const K: u8>(src: &[$t], key: &impl Fn($t) -> usize, h: &mut [usize]) {
                let mut c = [[0u32; 1 << MSD_MAX]; 2];
                let mut ks = [0u32; 64];
                for x in src.chunks(64) {
                    for (k, &x) in ks.iter_mut().zip(x) { *k = key(enc::<K>(x)) as u32 }
                    for (i, &k) in ks[..x.len()].iter().enumerate() { c[i % 2][k as usize] += 1 }
                }
                for (b, h) in h.iter_mut().enumerate() { *h = (c[0][b] + c[1][b]) as usize }
            }

            /// Writes the values of src to dst, those of bucket b from start[b] on. Works in blocks, and bypasses the cache for large inputs.
            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn par_scatter<const K: u8>(src: &[$t], dst: *mut $t, key: &impl Fn($t) -> usize, start: &[usize], stream: bool) { unsafe {
                let mut mem: Vec<Line> = Vec::with_capacity(start.len() * BLOCK / LINE);
                let buf = mem.as_mut_ptr().cast::<$t>();
                let mut pos = start.to_vec();
                let mut ks = [0u32; 64];
                for x in src.chunks(64) {
                    for (k, &x) in ks.iter_mut().zip(x) { *k = key(enc::<K>(x)) as u32 }
                    for (&x, &b) in x.iter().zip(&ks) {
                        let b = b as usize;
                        let p = *pos.get_unchecked(b);
                        *buf.add(b * BLOCK + p % BLOCK) = x;
                        *pos.get_unchecked_mut(b) = p + 1;
                        if p % BLOCK == BLOCK - 1 {
                            let (line, s) = (p + 1 - BLOCK, *start.get_unchecked(b));
                            let from = buf.add(b * BLOCK);
                            if line < s { std::ptr::copy_nonoverlapping(from.add(s - line), dst.add(s), p + 1 - s) }
                            else if stream { stream_block(from.cast(), dst.add(line).cast(), BLOCK * size_of::<$t>()) }
                            else { std::ptr::copy_nonoverlapping(from, dst.add(line), BLOCK) }
                        }
                    }
                }
                for (b, (&e, &s)) in pos.iter().zip(start).enumerate() {
                    let from = s.max(e / BLOCK * BLOCK);
                    std::ptr::copy_nonoverlapping(buf.add(b * BLOCK + from % BLOCK), dst.add(from), e - from);
                }
                #[cfg(target_arch = "x86_64")]
                if stream { std::arch::x86_64::_mm_sfence() }
            }}

            /// Finishes nearly sorted input by insertion sort with exponential search + binary search + memmove.
            /// Returns r such that v[..r] is sorted. Stops as soon as it no longer pays off (a dozen elements for random input).
            $(#[target_feature(enable = $feat)])?
            fn nearly_sorted<const K: u8>(v: &mut [$t]) -> usize {
                let (n, e) = (v.len(), enc::<K>);
                if e(v[1]) < e(v[0]) && e(v[2]) < e(v[1]) {
                    let m = ascending::<K, true>(v, 0);
                    v[..m].reverse();
                    if m == n { return n }
                }
                // Cost estimate in 0.1 ns: 60 + elements moved per insertion. Allow 10 per element of progress
                let (mut i, mut cost) = (1, 0);
                loop {
                    i = ascending::<K, false>(v, i - 1);
                    if i == n { return n }
                    let x = e(v[i]);
                    // Look for the place of x going back 1, 2, 4, .. from the right end
                    let (mut hi, mut step, mut lo) = (i - 1, 1, 0);
                    while hi >= step {
                        if e(v[hi - step]) > x { hi -= step; step *= 2 } else { lo = hi - step + 1; break }
                    }
                    while lo < hi {
                        let m = (lo + hi) / 2;
                        if e(v[m]) > x { hi = m } else { lo = m + 1 }
                    }
                    cost += 60 + i - lo;
                    if cost > 150 + 10 * i { return i }
                    // A far insertion followed by more small values means another run starts here. Leave it to the merge
                    let top = e(v[i - 1]);
                    if i >= n / 3 && i - lo >= 64 && i + 4 <= n && v[i + 1..i + 4].iter().all(|&y| e(y) < top) { return i }
                    let raw = v[i];
                    v.copy_within(lo..i, lo + 1);
                    v[lo] = raw;
                    i += 1;
                    if i == n { return n }
                }
            }

            /// Whether merging pays off. Dense values or many duplicates sort faster from scratch, e.g. by counting.
            $(#[target_feature(enable = $feat)])?
            fn worth_merging<const K: u8>(sorted: &[$t], n: usize) -> bool {
                let (m, e) = (sorted.len(), enc::<K>);
                let w = m / 33;
                let same = (0..32).filter(|i| sorted[i * w] == sorted[(i + 1) * w]).count();
                same < 4 && (e(sorted[m - 1]) - e(sorted[0])) as usize / 4 > n
            }

            /// The largest r such that v[from..r] is non-decreasing (strictly decreasing if DESC).
            $(#[target_feature(enable = $feat)])?
            fn ascending<const K: u8, const DESC: bool>(v: &[$t], from: usize) -> usize {
                let bad = |a: $t, b: $t| if DESC { enc::<K>(b) >= enc::<K>(a) } else { enc::<K>(b) < enc::<K>(a) };
                let mut i = from;
                // Check 32 pairs at a time (gets vectorized)
                while i + 33 <= v.len() {
                    let w: &[$t; 33] = v[i..i + 33].try_into().unwrap();
                    if (0..32).fold(false, |s, k| s | bad(w[k], w[k + 1])) { break }
                    i += 32;
                }
                while i + 1 < v.len() && !bad(v[i], v[i + 1]) { i += 1 }
                i + 1
            }

            /// Merges the sorted v[..m] and v[m..]. `buf` has room for a copy of the second part.
            $(#[target_feature(enable = $feat)])?
            fn merge_tail<const K: u8>(v: &mut [$t], m: usize, buf: &mut Vec<$t>) {
                let (n, e) = (v.len(), enc::<K>);
                if e(v[m - 1]) <= e(v[m]) { return }
                if e(v[n - 1]) < e(v[0]) { return v.rotate_left(m) }
                buf.extend_from_slice(&v[m..]);
                let (mut i, mut j) = (m, n - m); // remaining: v[..i] and buf[..j]
                if j <= n / 8 {
                    // Few elements in the second part: find each place and memmove the block in between
                    while j > 0 {
                        let x = e(buf[j - 1]);
                        let (mut hi, mut step, mut lo) = (i, 1, 0);
                        while hi >= step {
                            if e(v[hi - step]) > x { hi -= step; step *= 2 } else { lo = hi - step + 1; break }
                        }
                        while lo < hi {
                            let c = (lo + hi) / 2;
                            if e(v[c]) > x { hi = c } else { lo = c + 1 }
                        }
                        v.copy_within(lo..i, lo + j);
                        i = lo;
                        j -= 1;
                        v[i + j] = buf[j];
                    }
                    return;
                }
                // Place the larger one from the back (no branches)
                while i > 0 && j > 0 {
                    // SAFETY: i, j > 0. The target i + j - 1 is behind the unread v[..i], or is the element just read
                    unsafe {
                        let (a, b) = (*v.get_unchecked(i - 1), *buf.get_unchecked(j - 1));
                        let left = e(a) > e(b);
                        *v.get_unchecked_mut(i + j - 1) = std::hint::select_unpredictable(left, a, b);
                        i -= left as usize;
                        j -= !left as usize;
                    }
                }
                v[..j].copy_from_slice(&buf[..j]);
            }

            #[inline]
            $(#[target_feature(enable = $feat)])?
            fn min_max_iter(it: impl Iterator<Item = $t>) -> ($t, $t) {
                it.fold(($t::MAX, 0), |(l, h), x| (l.min(x), h.max(x)))
            }

            /// An almost tight range that covers all values. AVX2 has no 64-bit min/max but a single-instruction 32-bit one, so look only at the upper 32 bits.
            /// None if the range is so narrow that the error could exceed 1/512.
            #[inline]
            $(#[target_feature(enable = $feat)])?
            fn rough_range<const K: u8, const RAW: bool>(src: &[$t]) -> Option<($t, $t)> {
                if !SHELF || K == 2 && RAW { return None }
                const W: usize = 32;
                // Encodings 0 and 1 are XORs, so they work on each half separately. The result for the lower halves is not used
                let flip = (get::<K, RAW>(0) as u64 >> 32) as u32;
                // SAFETY: $t is an 8-byte integer, readable as two u32
                let halves = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u32>(), src.len() * 2) };
                let (mut lo, mut hi) = ([u32::MAX; W], [0u32; W]);
                let c = halves.chunks_exact(W);
                let rest = c.remainder();
                for c in c {
                    for j in 0..W { let y = c[j] ^ flip; lo[j] = lo[j].min(y); hi[j] = hi[j].max(y) }
                }
                for (j, &y) in rest.iter().enumerate() { let y = y ^ flip; lo[j] = lo[j].min(y); hi[j] = hi[j].max(y) }
                let upper = if cfg!(target_endian = "little") { 1 } else { 0 };
                let l = lo.iter().skip(upper).step_by(2).fold(u32::MAX, |a, &x| a.min(x));
                let h = hi.iter().skip(upper).step_by(2).fold(0, |a, &x| a.max(x));
                if h - l < 1024 { return None }
                Some((((l as u64) << 32) as $t, ((h as u64) << 32 | u32::MAX as u64) as $t))
            }

            /// The largest z such that the sampled values are all multiples of 2^z apart.
            /// Values with a remainder are found by rotating the low z bits to the top. For a remainder to always land outside the
            /// table (at 2^COUNT_BITS or above), z + COUNT_BITS must not exceed the number of bits of the type.
            fn stride(sample: &[$t]) -> u32 {
                let diff = sample.iter().fold(0, |a, &x| a | (x ^ sample[0]));
                if diff == 0 { 0 } else { diff.trailing_zeros().min($t::BITS - COUNT_BITS) }
            }

            /// From the sample minimum lo and the number of kinds, picks the smallest value of a counting table with w cells. Spare cells go to both sides.
            fn table_min(lo: $t, kinds: $t, z: u32, w: $t) -> $t {
                let min = lo - (((w - 1 - kinds) / 2).min(lo >> z) << z);
                // If the table passed the maximum of the type, values below min would wrap around into it. Lower it by that much
                let over = (w - 1).saturating_sub(($t::MAX - min) >> z);
                min - (over.min(min >> z) << z)
            }

            /// Counts if the sample suggests few distinct values. If values are multiples of 2^z apart, the gaps are closed.
            /// Returns false (writing nothing) if a value that the sample missed does not fit.
            $(#[target_feature(enable = $feat)])?
            fn try_count<const K: u8, const RAW: bool>(src: &[$t], out: *mut $t, sample: &[$t]) -> bool {
                let (lo, hi) = min_max_iter(sample.iter().copied());
                let z = stride(sample);
                let kinds = (hi - lo) >> z;
                if kinds >= 1 << COUNT_BITS { return false }
                // Give the spare part of the table to both sides of the sample range
                (kinds < 128 && count::<K, RAW, 256>(src, out, table_min(lo, kinds, z, 256), z))
                    || count::<K, RAW, { 1 << COUNT_BITS }>(src, out, table_min(lo, kinds, z, 1 << COUNT_BITS), z)
            }

            $(#[target_feature(enable = $feat)])?
            unsafe fn quick_to<const K: u8, const RAW: bool>(d: *mut $t, n: usize, out: *mut $t, cx: &Ctx) { unsafe {
                (if RAW { cx.quick_raw } else { cx.quick_key })(std::slice::from_raw_parts_mut(d, n));
                if out != d { std::ptr::copy(d, out, n) } // may overlap
                if !RAW { decode::<K>(out, n) }
            }}
            $(#[target_feature(enable = $feat)])?
            unsafe fn decode<const K: u8>(p: *mut $t, n: usize) { unsafe {
                if K != 0 { std::slice::from_raw_parts_mut(p, n).iter_mut().for_each(|x| *x = dec::<K>(*x)) }
            }}

            /// How many buckets (log2) to distribute n elements into first. More buckets fit the cache better but cost more to fill.
            fn top_bits(n: usize) -> u32 {
                let lg = n.ilog2();
                (lg + 1 - TARGET).max((lg - 10).min(7)).min(MSD_MAX)
            }

            /// The most frequent value of a sorted sample, and its count
            $(#[target_feature(enable = $feat)])?
            fn mode(sorted: &[$t]) -> ($t, usize) {
                let (mut best, mut start) = ((sorted[0], 0), 0);
                for i in 0..sorted.len() {
                    if sorted[i] != sorted[start] { start = i }
                    if i + 1 - start > best.1 { best = (sorted[i], i + 1 - start) }
                }
                best
            }

            /// Moves values other than h to the front and returns how many there are.
            $(#[target_feature(enable = $feat)])?
            fn squeeze(v: &mut [$t], h: $t) -> usize {
                let mut c = 0;
                for i in 0..v.len() {
                    let x = v[i];
                    v[c] = x; // c <= i
                    c += (x != h) as usize;
                }
                c
            }

            /// Input dominated by one value h: count h, sort only the rest and put h back in.
            /// h is given in the form stored in the array (original bits if RAW, a key otherwise).
            $(#[target_feature(enable = $feat)])?
            unsafe fn heavy<const K: u8, const RAW: bool>(d: *mut $t, n: usize, h: $t, out: *mut $t, depth: u32, cx: &Ctx) { unsafe {
                let v = std::slice::from_raw_parts_mut(d, n);
                let c = squeeze(v, h);
                if c > LEAF { msd::<K, RAW>(d, c, depth, cx) } else if c > 0 { leaf::<K, RAW>(d, c, d, None, cx) }
                let h = if RAW { h } else { dec::<K>(h) };
                let (a, b) = make_room::<K>(v, c, h);
                v[a..b].fill(h);
                if out != d { std::ptr::copy(d, out, n) }
            }}

            /// Moves the part of the sorted v[..c] above h to the right end and returns the range where h goes.
            $(#[target_feature(enable = $feat)])?
            fn make_room<const K: u8>(v: &mut [$t], c: usize, h: $t) -> (usize, usize) {
                let p = v[..c].partition_point(|&x| enc::<K>(x) < enc::<K>(h));
                let to = v.len() - (c - p);
                v.copy_within(p..c, to);
                (p, to)
            }

            /// Sorts d[..n] in place.
            $(#[target_feature(enable = $feat)])?
            unsafe fn msd<const K: u8, const RAW: bool>(d: *mut $t, n: usize, depth: u32, cx: &Ctx) { unsafe {
                let src = std::slice::from_raw_parts(d, n);
                // Estimate the value range and the amount of duplicates from a sample
                let mut s = [0 as $t; SAMPLE];
                let (w, mut x) = (n / SAMPLE, n as u64);
                for (i, s) in s.iter_mut().enumerate() {
                    x = x.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1);
                    *s = get::<K, RAW>(src[i * w + (((x >> 32) * w as u64) >> 32) as usize]);
                }
                s.sort_unstable();
                let (lo, hi) = (s[0], s[SAMPLE - 1]);
                if try_count::<K, RAW>(src, d, &s) { return }
                let (h, count) = mode(&s);
                if depth > 0 && count >= SAMPLE / 4 {
                    return heavy::<K, RAW>(d, n, if RAW { dec::<K>(h) } else { h }, d, depth - 1, cx);
                }
                // Many duplicates in the sample (roughly 2000 distinct values or fewer): use the quicksort, which partitions equal values
                if depth == 0 || s.windows(2).filter(|w| w[0] == w[1]).count() >= SAMPLE / 16 { return quick_to::<K, RAW>(d, n, d, cx) }
                let f = top_bits(n);
                let (map, f, _) = choose::<K>(lo, hi, f, &s);
                match map {
                    Map::Bits { lo, shift } => distribute::<K, RAW>(d, n, 1 << f, depth, cx, |x| (x - lo) >> shift, Some((lo, shift)), lo, hi),
                    Map::Linear { lo: l, scale } => distribute::<K, RAW>(d, n, 1 << f, depth, cx, |x| linear(x, l, scale) as $t, None, lo, hi),
                }
            }}

            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn distribute<const K: u8, const RAW: bool>(
                d: *mut $t, n: usize, k: usize, depth: u32, cx: &Ctx, map: impl Fn($t) -> $t, cell: Option<($t, u32)>, lo: $t, hi: $t,
            ) { unsafe {
                // Values outside the sample range go to the buckets at both ends (order is preserved)
                let key = |x: $t| map(x.max(lo).min(hi)) as usize;
                debug_assert!(key(hi) < k);

                // 1. Collect values in one buffer per bucket, and write full blocks back to where the array has been read (its front)
                let mut mem: Vec<Line> = Vec::new();
                let mut tags: Vec<u16> = Vec::new();
                if mem.try_reserve_exact(k * BLOCK / LINE).is_err() || tags.try_reserve_exact(n / BLOCK).is_err() {
                    return quick_to::<K, RAW>(d, n, d, cx);
                }
                let buf = mem.as_mut_ptr().cast::<$t>();
                let mut pos = [0u32; 1 << MSD_MAX];
                for i in 0..k { pos[i] = (i * BLOCK) as u32 }
                let mut wr = 0;
                // Compute the keys in batches first (vectorized, and free of branches on the sign etc.)
                const C: usize = 64;
                let mut ks = [0u32; C];
                let mut r = 0;
                while r < n {
                    let c = C.min(n - r);
                    let from = d.add(r);
                    for (j, k) in ks[..c].iter_mut().enumerate() { *k = key(get::<K, RAW>(*from.add(j))) as u32 }
                    r += c;
                    // Puts x at p in the buffer of bucket i and returns the next position.
                    // Writing back only overwrites what has been read, so *from.add(j) is still the original
                    let mut put = |x: $t, i: usize, mut p: u32| {
                        *buf.add(p as usize) = x;
                        p += 1;
                        if p as usize % BLOCK == 0 {
                            p -= BLOCK as u32;
                            std::ptr::copy_nonoverlapping(buf.add(i * BLOCK), d.add(wr), BLOCK);
                            tags.as_mut_ptr().add(wr / BLOCK).write(i as u16);
                            wr += BLOCK;
                        }
                        p
                    };
                    // Two at a time: read both positions, then write. Avoids waiting for the previous store when a bucket repeats (F5, ICDE 2026)
                    let mut j = 0;
                    while j + 1 < c {
                        let (i0, i1) = (ks[j] as usize, ks[j + 1] as usize);
                        let (x0, x1) = (get::<K, RAW>(*from.add(j)), get::<K, RAW>(*from.add(j + 1)));
                        let (p0, p1) = (*pos.get_unchecked(i0), *pos.get_unchecked(i1));
                        let next = put(x0, i0, p0);
                        *pos.get_unchecked_mut(i0) = next;
                        *pos.get_unchecked_mut(i1) = put(x1, i1, std::hint::select_unpredictable(i0 == i1, next, p1));
                        j += 2;
                    }
                    if j < c {
                        let i = ks[j] as usize;
                        *pos.get_unchecked_mut(i) = put(get::<K, RAW>(*from.add(j)), i, *pos.get_unchecked(i));
                    }
                }
                let blocks = wr / BLOCK;
                tags.set_len(blocks);

                // 2. Permute the blocks into bucket order (cycle by cycle)
                let mut head = [0u32; (1 << MSD_MAX) + 1];
                for &t in &tags { head[t as usize + 1] += 1 }
                for i in 0..k { head[i + 1] += head[i] }
                let first = head; // the blocks of bucket i are [first[i], first[i+1])
                let mut tmp = MaybeUninit::<[$t; BLOCK]>::uninit();
                let tmp = tmp.as_mut_ptr().cast::<$t>();
                for i in 0..k {
                    while head[i] < first[i + 1] {
                        let hole = head[i] as usize;
                        let mut t = tags[hole] as usize;
                        if t != i {
                            std::ptr::copy_nonoverlapping(d.add(hole * BLOCK), tmp, BLOCK);
                            while t != i {
                                while tags[head[t] as usize] as usize == t { head[t] += 1 }
                                let to = head[t] as usize;
                                head[t] += 1;
                                prefetch(d.wrapping_add((to + AHEAD) * BLOCK));
                                let next = std::mem::replace(&mut tags[to], t as u16) as usize;
                                swap_block(d.add(to * BLOCK), tmp);
                                t = next;
                            }
                            std::ptr::copy_nonoverlapping(tmp, d.add(hole * BLOCK), BLOCK);
                            tags[hole] = i as u16;
                        }
                        head[i] += 1;
                    }
                }

                // 3. From the last bucket on, append what is left in the buffer, sort, and write to the final position.
                //    Data is only ever read from before the place it is written to, so unprocessed buckets stay intact.
                // Values outside the sample range are in buckets key(lo) = 0 and key(hi). For the buckets in between, the bucket number alone gives the value range.
                // (key(hi) is not necessarily k - 1)
                let last = key(hi);
                let mut end = n;
                for i in (0..k).rev() {
                    let full = (first[i + 1] - first[i]) as usize * BLOCK;
                    let rem = pos[i] as usize - i * BLOCK;
                    let m = full + rem;
                    if m == 0 { continue }
                    let from = d.add(first[i] as usize * BLOCK);
                    std::ptr::copy_nonoverlapping(buf.add(i * BLOCK), from.add(full), rem);
                    end -= m;
                    let to = d.add(end);
                    if m > LEAF {
                        std::ptr::copy(from, to, m);
                        msd::<K, false>(to, m, depth - 1, cx);
                    } else {
                        leaf::<K, false>(from, m, to, cell.filter(|_| 0 < i && i < last).map(|(lo, shift)| (lo + ((i as $t) << shift), shift)), cx);
                    }
                }
                debug_assert_eq!(end, 0);
            }}

            /// Prefetches one block (harmless even out of bounds)
            #[inline(always)]
            fn prefetch(p: *const $t) {
                #[cfg(target_arch = "x86_64")]
                for i in 0..BLOCK / LINE {
                    // SAFETY: prefetching is safe for any address
                    unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.wrapping_add(i * LINE).cast()) }
                }
            }

            #[inline]
            $(#[target_feature(enable = $feat)])?
            unsafe fn swap_block(a: *mut $t, b: *mut $t) { unsafe {
                for i in 0..BLOCK / LINE {
                    let (p, q) = (a.add(i * LINE).cast::<[$t; LINE]>(), b.add(i * LINE).cast::<[$t; LINE]>());
                    let t = p.read();
                    p.write(q.read());
                    q.write(t);
                }
            }}

            /// Counts of (value - min) / 2^z. None if a value does not fit the table.
            #[inline]
            $(#[target_feature(enable = $feat)])?
            fn tally<const K: u8, const RAW: bool, const W: usize>(src: &[$t], min: $t, z: u32) -> Option<[u32; W]> { unsafe {
                let mut h = [[0u32; W]; 4];
                for block in src.chunks(1024) {
                    let mut over = 0;
                    let c = block.chunks_exact(4);
                    let rest = c.remainder();
                    for p in c {
                        for k in 0..4 {
                            // A remainder in the low z bits is rotated to the top and shows up as out of range
                            let x = get::<K, RAW>(p[k]).wrapping_sub(min).rotate_right(z);
                            over |= x;
                            *h[k].get_unchecked_mut(x as usize % W) += 1;
                        }
                    }
                    for &x in rest {
                        let x = get::<K, RAW>(x).wrapping_sub(min).rotate_right(z);
                        over |= x;
                        h[0][x as usize % W] += 1;
                    }
                    if over >= W as $t { return None }
                }
                Some(std::array::from_fn(|i| h[0][i] + h[1][i] + h[2][i] + h[3][i]))
            }}

            /// Counting sort. If a value is not of the form min + (0..W) * 2^z, writes nothing and returns false.
            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            fn count<const K: u8, const RAW: bool, const W: usize>(src: &[$t], out: *mut $t, min: $t, z: u32) -> bool { unsafe {
                let Some(h) = tally::<K, RAW, W>(src, min, z) else { return false };
                let mut o = out;
                for i in 0..W {
                    let c = h[i] as usize;
                    if c > 0 {
                        std::slice::from_raw_parts_mut(o, c).fill(dec::<K>(min.wrapping_add((i as $t) << z)));
                        o = o.add(c);
                    }
                }
                true
            }}

            /// Counting sort for dense values in [min, min + size), size <= 2n. The table (2n u32) lives in the working memory.
            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn dense<const K: u8, const RAW: bool>(src: &[$t], out: *mut $t, min: $t, size: usize, h: *mut u32) { unsafe {
                debug_assert!(size <= 2 * src.len());
                h.write_bytes(0, size);
                for &x in src { *h.add((get::<K, RAW>(x) - min) as usize) += 1 }
                let (mut o, end) = (out, out.add(src.len()));
                for i in 0..size {
                    let x = dec::<K>(min.wrapping_add(i as $t));
                    let c = *h.add(i) as usize;
                    // No branch for a count of 0 or 1. Writes only while o < end
                    if o == end { break }
                    *o = x;
                    if c > 1 { for j in 1..c { *o.add(j) = x } }
                    o = o.add(c);
                }
            }}

            /// Sorts one leaf, n <= LEAF, choosing the method from a sample. `out` may overlap `d`.
            /// known: (lo, bits) if all values are known to be in [lo, lo + 2^bits).
            $(#[target_feature(enable = $feat)])?
            unsafe fn leaf<const K: u8, const RAW: bool>(d: *mut $t, n: usize, out: *mut $t, known: Option<($t, u32)>, cx: &Ctx) { unsafe {
                if n < SMALL || !cx.radix { return quick_to::<K, RAW>(d, n, out, cx) }
                let src = std::slice::from_raw_parts(d, n);
                let w = n / 32;
                let mut s: [$t; 32] = std::array::from_fn(|i| get::<K, RAW>(src[i * w]));
                let range = known.filter(|&(_, bits)| {
                    // If the sample is spread widely over the known range, use it as is
                    let (l, h) = min_max_iter(s.iter().copied());
                    (h - l) >> bits.saturating_sub(1) != 0
                });
                let (min, max) = match range {
                    Some((lo, bits)) => (lo, lo + ((1 << bits) - 1)),
                    None => {
                        let (l, h) = min_max_iter(s.iter().copied());
                        // If the sample alone covers nearly the whole type, tana sort can use the full range and needs no exact one
                        if SHELF && K != 2 && h - l > $t::MAX / 8 * 7 { (0, $t::MAX) }
                        else if let Some(r) = rough_range::<K, RAW>(src) { r }
                        else { min_max_iter(src.iter().map(|&x| get::<K, RAW>(x))) }
                    }
                };
                if max - min < 256 { count::<K, RAW, 256>(src, out, min, 0); return }
                // A large table is slow to clear, so use it only for enough elements
                if max - min < 1 << COUNT_BITS && n >= 2 << COUNT_BITS { count::<K, RAW, { 1 << COUNT_BITS }>(src, out, min, 0); return }
                let bits = $t::BITS - (max - min).leading_zeros();
                // Dense values (range up to about twice the element count): count with one table
                if bits <= n.ilog2() + 1 { return dense::<K, RAW>(src, out, min, 1 << bits, cx.hot.cast()) }
                // Also count values with regular gaps (remainders are checked while counting)
                if n >= 2 << COUNT_BITS && try_count::<K, RAW>(src, out, &s) { return }
                (cx.quick_key)(&mut s);
                let (h, count) = mode(&s);
                if count >= 8 { return heavy::<K, RAW>(d, n, if RAW { dec::<K>(h) } else { h }, out, 0, cx) }
                let dup = s.windows(2).filter(|w| w[0] == w[1]).count();
                let b = (n.ilog2() + 1 + if n < 1 << 13 { EXTRA + 1 } else { EXTRA }).min(2 * DIGIT_MAX);
                let (map, b, spread) = choose::<K>(min, max, b, &s);
                // If the sample is hardly spread, use the quicksort, which copes with duplicates and skew
                if spread < 8 && dup == 0 && rank_split::<K, RAW>(d, n, out, min, max, cx) { return }
                if spread < 8 || dup >= 3 { return quick_to::<K, RAW>(d, n, out, cx) }
                #[cfg(target_arch = "x86_64")]
                // After distribution, f64 keys of equal sign can go on the shelves as encoded integers (bit patterns are almost evenly spread within a narrow range)
                let float = K == 2 && RAW;
                #[cfg(target_arch = "x86_64")]
                if SHELF && dup == 0 && cx.trust.get() >= 0 && if float { n >= GUESS_MIN } else { K != 2 || sign(min) == sign(max) } {
                    // Differences as f64. Integers are subtracted as integers (u64 to f64 is slow, so convert as little as possible)
                    let f = |x: $t| <$f>::from_bits(dec::<K>(x)) as f64;
                    // Neighbors that land on the same shelf in a row have to wait for the previous store
                    let pairs = (0..32).flat_map(|i| [1, 2].map(|j| (get::<K, RAW>(src[i * w]), get::<K, RAW>(src[i * w + j]))));
                    let windows = s.windows(crate::tana::WINDOW + 1).map(|s| (s[0], s[crate::tana::WINDOW]));
                    let (near, narrowest, range) = if float {
                        let range = f(max) - f(min);
                        let close = range / n as f64 * 16.0;
                        (pairs.filter(|&(a, b)| (f(a) - f(b)).abs() < close).count(), windows.map(|(a, b)| f(b) - f(a)).fold(range, f64::min), range)
                    } else {
                        let close = (max - min) / n as $t * 16;
                        (pairs.filter(|&(a, b)| a.abs_diff(b) < close).count(), windows.map(|(a, b)| b - a).fold(max - min, $t::min) as f64, (max - min) as f64)
                    };
                    if near < 16 {
                        let crowding = crate::tana::crowding(narrowest, range);
                        // The rank table pays off for large or strongly skewed leaves
                        let ranked = n >= GUESS_MIN && (crowding > 5.0 || n >= if float { 1 << 15 } else { 1 << 14 });
                        // Encodings 0 and 1 are both XORs. So is 2 if all signs are equal
                        let u = |x: $t| x as u64;
                        let x = (u(get::<K, RAW>(0)), u(dec::<K>(min) ^ min));
                        let (range, work) = ((u(min), u(max)), cx.hot.cast());
                        let tried = if !float && crowding <= 2.0 {
                            Some(crate::tana::sort(d.cast(), n, out.cast(), x, range, work, cx.room))
                        } else if !ranked {
                            None
                        } else {
                            // K cannot be used in a const argument expression, hence the two calls
                            Some(if float { crate::tana::sort_ranked::<true>(d.cast(), n, out.cast(), x, range, work, cx.room) }
                            else { crate::tana::sort_ranked::<false>(d.cast(), n, out.cast(), x, range, work, cx.room) })
                        };
                        match tried {
                            Some(true) => return cx.trust.set((cx.trust.get() + 1).min(TRUST)),
                            Some(false) => {
                                cx.trust.set(cx.trust.get() - 8);
                                if rank_split::<K, RAW>(d, n, out, min, max, cx) { return }
                            }
                            None => {}
                        }
                    }
                }
                // Without duplicates in the sample, guess the slots instead of counting
                let guess = dup == 0 && n >= GUESS_MIN && cx.guess.get();
                match (map, guess) {
                    (Map::Bits { lo, shift }, false) => lsd::<K, RAW, false>(d, n, out, cx, b, |x| ((x - lo) >> shift) as usize),
                    (Map::Bits { lo, shift }, true) => lsd::<K, RAW, true>(d, n, out, cx, b, |x| ((x - lo) >> shift) as usize),
                    (Map::Linear { lo, scale }, false) => lsd::<K, RAW, false>(d, n, out, cx, b, |x| linear(x, lo, scale)),
                    (Map::Linear { lo, scale }, true) => lsd::<K, RAW, true>(d, n, out, cx, b, |x| linear(x, lo, scale)),
                }
            }}

            /// Splits a leaf too skewed for the shelves into parts of similar size by approximate rank, and sorts each part as a leaf.
            /// Cuts the range into CELLS equal cells, counts all elements, and maps each cell by its cumulative count (rank quantization, as in RRQS).
            /// The parts have narrower ranges, so tana sort usually works there. Returns false if unsuitable (src and out unchanged).
            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn rank_split<const K: u8, const RAW: bool>(d: *mut $t, n: usize, out: *mut $t, min: $t, max: $t, cx: &Ctx) -> bool { unsafe {
                const CELLS: usize = 2048;
                // Scatter to the last n elements of the working memory. The leaves of the parts use the rest
                if n < 1 << 14 || cx.room < 3 * n { return false }
                let src = std::slice::from_raw_parts(d, n);
                let shift = ($t::BITS - (max - min).leading_zeros()).saturating_sub(CELLS.ilog2());
                // Cut floating-point ranges by value (by bit pattern, each factor of two would get only one cell)
                let f = |x: $t| <$f>::from_bits(dec::<K>(x));
                let (flo, scale) = if K == 2 { (f(min), (CELLS - 1) as $f / (f(max) - f(min))) } else { (0.0, 0.0) };
                if K == 2 && !(scale.is_finite() && scale > 0.0) { return false }
                let cell = |x: $t| {
                    let x = get::<K, RAW>(x);
                    if K == 2 { ((f(x) - flo) * scale) as u32 } else { ((x - min) >> shift) as u32 }
                };
                const C: usize = 64;
                let mut ks = [0u32; C];
                let mut seen = [0u32; CELLS];
                for c in src.chunks(C) {
                    for (k, &x) in ks.iter_mut().zip(c) { *k = cell(x) }
                    for &k in &ks[..c.len()] { *seen.get_unchecked_mut(k as usize) += 1 }
                }
                // If nearly everything is in one cell, splitting makes no progress
                if seen.iter().any(|&c| c as usize > n / 8 * 7) { return false }
                let parts = (n / PART).clamp(8, 256);
                let mut to = [0u8; CELLS];
                let mut first = [0u32; 257];
                let mut before = 0;
                for (to, &c) in to.iter_mut().zip(&seen) {
                    // The rank of the middle element of the cell decides where it goes
                    let q = (2 * before + c as usize) * parts / (2 * n);
                    let q = q.min(parts - 1);
                    *to = q as u8;
                    first[q + 1] += c;
                    before += c as usize;
                }
                for i in 0..parts { first[i + 1] += first[i] }
                let mut pos = first;
                let tmp = cx.hot.add(cx.room - n);
                for c in src.chunks(C) {
                    for (k, &x) in ks.iter_mut().zip(c) { *k = cell(x) }
                    for (&k, &x) in ks.iter().zip(c) {
                        let p = pos.get_unchecked_mut(*to.get_unchecked(k as usize) as usize);
                        *tmp.add(*p as usize) = get::<K, RAW>(x);
                        *p += 1;
                    }
                }
                let sub = Ctx { room: cx.room - n, guess: cx.guess.clone(), trust: std::cell::Cell::new(TRUST), ..*cx };
                for w in first[..=parts].windows(2) {
                    let (a, m) = (w[0] as usize, (w[1] - w[0]) as usize);
                    if m > 0 { leaf::<K, false>(tmp.add(a), m, out.add(a), None, &sub) }
                }
                true
            }}

            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn lsd<const K: u8, const RAW: bool, const GUESS: bool>(
                d: *mut $t, n: usize, out: *mut $t, cx: &Ctx, b: u32, key: impl Fn($t) -> usize,
            ) { unsafe {
                const W: usize = 1 << DIGIT_MAX;
                let src = std::slice::from_raw_parts(d, n);
                let (lo, hi) = (b / 2, b - b / 2);
                let mask = (1usize << lo) - 1;
                let (mut hl, mut hh) = ([MaybeUninit::<u32>::uninit(); W], [MaybeUninit::<u32>::uninit(); W]);
                // Clear only the used part (1 << lo, 1 << hi <= W)
                hl.as_mut_ptr().write_bytes(0, 1 << lo);
                hh.as_mut_ptr().write_bytes(0, 1 << hi);
                let hl = std::slice::from_raw_parts_mut(hl.as_mut_ptr().cast::<u32>(), 1 << lo);
                let hh = std::slice::from_raw_parts_mut(hh.as_mut_ptr().cast::<u32>(), 1 << hi);
                // Compute the keys in batches first so that they get vectorized
                const C: usize = 64;
                let mut ks = [0u32; C];
                let mean = n >> lo;
                // Mean + 6 sigma. Offset by a little less than a cache line so that slot starts do not share cache sets
                let seats = (mean + 6 * mean.isqrt() + 8) | 1;
                let t1 = cx.hot;
                // Scatter to assigned slots without counting. An overflow only damages the neighboring slots (src stays intact), and
                // writes stay within (seats << lo) + n <= room, i.e. inside the working memory
                let mut guessed = GUESS && (seats << lo) + n <= cx.room;
                if guessed {
                    for (b, p) in hl.iter_mut().enumerate() { *p = (b * seats) as u32 }
                    // Give up early if a slot range is more than 1/4 full after 1/8 of the input
                    let early = n / 8 / C;
                    for (i, c) in src.chunks(C).enumerate() {
                        if i == early && hl.iter().enumerate().any(|(b, &p)| p as usize > b * seats + seats / 4) { guessed = false; break }
                        for (k, &x) in ks.iter_mut().zip(c) { *k = key(get::<K, RAW>(x)) as u32 }
                        for (&k, &x) in ks.iter().zip(c) {
                            *hh.get_unchecked_mut(k as usize >> lo) += 1;
                            let p = hl.get_unchecked_mut(k as usize & mask);
                            *t1.add(*p as usize) = get::<K, RAW>(x);
                            *p += 1;
                        }
                    }
                    guessed = guessed && hl.iter().enumerate().all(|(b, &p)| p as usize <= (b + 1) * seats);
                    if !guessed { cx.guess.set(false); hl.fill(0); hh.fill(0) }
                }
                if !guessed { for c in src.chunks(C) {
                    for (k, &x) in ks.iter_mut().zip(c) { *k = key(get::<K, RAW>(x)) as u32 }
                    for &k in &ks[..c.len()] {
                        *hl.get_unchecked_mut(k as usize & mask) += 1;
                        *hh.get_unchecked_mut(k as usize >> lo) += 1;
                    }
                } }
                let (mut s, mut biggest) = (0, 0);
                for c in &mut *hh { biggest = biggest.max(*c); s += std::mem::replace(c, s) }
                if biggest as usize > n / 3 { return quick_to::<K, RAW>(d, n, out, cx) }
                if !guessed { s = 0; for c in &mut *hl { s += std::mem::replace(c, s) } }
                // The first pass has read all of src, so the second can write straight to the final position (even if it overlaps src)
                if !guessed { for c in src.chunks(C) {
                    for (k, &x) in ks.iter_mut().zip(c) { *k = key(get::<K, RAW>(x)) as u32 }
                    for (&k, &x) in ks.iter().zip(c) {
                        let p = hl.get_unchecked_mut(k as usize & mask);
                        *t1.add(*p as usize) = get::<K, RAW>(x);
                        *p += 1;
                    }
                } }
                let mut place = |part: &[$t]| for c in part.chunks(C) {
                    for (k, &x) in ks.iter_mut().zip(c) { *k = key(x) as u32 }
                    for (&k, &x) in ks.iter().zip(c) {
                        let p = hh.get_unchecked_mut(k as usize >> lo);
                        *out.add(*p as usize) = x;
                        *p += 1;
                    }
                };
                if guessed {
                    for (b, &p) in hl.iter().enumerate() { let a = b * seats; place(std::slice::from_raw_parts(t1.add(a), p as usize - a)) }
                } else { place(std::slice::from_raw_parts(t1, n)) }
                // Fix the remaining disorder while converting back to the original bits
                let mut last = *out;
                *out = dec::<K>(last);
                let mut budget = 2 * n as isize;
                for i in 1..n {
                    let x = *out.add(i);
                    if x >= last {
                        if K != 0 { *out.add(i) = dec::<K>(x) }
                        last = x;
                    } else {
                        let mut j = i;
                        while j > 0 && enc::<K>(*out.add(j - 1)) > x { *out.add(j) = *out.add(j - 1); j -= 1 }
                        *out.add(j) = dec::<K>(x);
                        budget -= (i - j) as isize;
                        if budget < 0 {
                            // the top bits did not separate this distribution
                            decode::<K>(out.add(i + 1), n - i - 1);
                            return (cx.quick_raw)(std::slice::from_raw_parts_mut(out, n));
                        }
                    }
                }
            }}
        }
    };
}

/// Copies from a 64-byte aligned `from` to a 16-byte aligned `to`, bypassing the cache.
#[inline(always)]
unsafe fn stream_block(from: *const u8, to: *mut u8, bytes: usize) {
    // SAFETY: the caller guarantees alignment and range
    unsafe {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::*;
            for i in 0..bytes / 16 { _mm_stream_si128(to.add(16 * i).cast(), _mm_load_si128(from.add(16 * i).cast())) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        std::ptr::copy_nonoverlapping(from, to, bytes);
    }
}

hybrid!(h64, u64, i64, f64, 400);
hybrid!(h32, u32, i32, f32, 400);
// The same code compiled with AVX2 / BMI2 allowed
#[cfg(target_arch = "x86_64")]
hybrid!(h64v, u64, i64, f64, 400, "avx2,bmi1,bmi2,popcnt");
#[cfg(target_arch = "x86_64")]
hybrid!(h32v, u32, i32, f32, 400, "avx2,bmi1,bmi2,popcnt");
