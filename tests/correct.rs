#[path = "../common/gen.rs"]
mod g;
use g::*;
use vadsort::*;

#[test]
fn networks_01_principle() {
    fn check(net: &[(usize, usize)], w: usize) {
        for x in 0u32..1 << w {
            let mut a: Vec<u32> = (0..w).map(|i| x >> i & 1).collect();
            for &(i, j) in net { if a[i] > a[j] { a.swap(i, j) } }
            assert!(a.is_sorted(), "w={w} x={x:b}");
        }
    }
    check(&networks::NET4, 4); check(&networks::NET8, 8); check(&networks::NET16, 16);
}

/// Parallel version, with 2 to 7 threads depending on the input
fn par<T: Key>(v: &mut [T]) { let t = 2 + v.len() * 31 % 6; sort_parallel_with(v, t) }

/// Puts guards before and after to detect out-of-bounds writes, too.
fn check(v: &[u64]) {
    const G: usize = 40;
    macro_rules! one { ($t:ty, $conv:expr, $cmp:expr, $f:expr) => {{
        let src: Vec<$t> = v.iter().map(|&x| $conv(x)).collect();
        let guard: $t = $conv(0xA5A5_5A5A_DEAD_BEEFu64);
        let mut b = vec![guard; G]; b.extend(&src); b.extend(vec![guard; G]);
        let n = src.len();
        $f(&mut b[G..G + n]);
        let mut e = src; e.sort_unstable_by($cmp);
        let bits = |s: &[$t]| s.iter().map(|x| x.to_ne_bytes()).collect::<Vec<_>>();
        assert!(bits(&b[G..G + n]) == bits(&e), "{} n={n}", stringify!($t));
        assert!(bits(&b[..G]) == bits(&vec![guard; G]) && bits(&b[G + n..]) == bits(&vec![guard; G]), "OOB n={n}");
    }}}
    one!(u64, |x: u64| x, |a, b| a.cmp(b), sort_quick);
    one!(i64, |x: u64| x as i64, |a, b| a.cmp(b), sort_quick);
    one!(f64, f64::from_bits, |a, b| a.total_cmp(b), sort_quick);
    one!(u32, |x: u64| x as u32, |a, b| a.cmp(b), sort_quick);
    one!(i32, |x: u64| x as i32, |a, b| a.cmp(b), sort_quick);
    one!(f32, |x: u64| f32::from_bits(x as u32), |a, b| a.total_cmp(b), sort_quick);
    one!(u64, |x: u64| x, |a, b| a.cmp(b), sort);
    one!(i64, |x: u64| x as i64, |a, b| a.cmp(b), sort);
    one!(f64, f64::from_bits, |a, b| a.total_cmp(b), sort);
    one!(u32, |x: u64| x as u32, |a, b| a.cmp(b), sort);
    one!(i32, |x: u64| x as i32, |a, b| a.cmp(b), sort);
    one!(f32, |x: u64| f32::from_bits(x as u32), |a, b| a.total_cmp(b), sort);
    if v.len() >= 1 << 17 { one!(u64, |x: u64| x, |a, b| a.cmp(b), par); }
    if v.len() >= 1 << 17 { one!(i64, |x: u64| x as i64, |a, b| a.cmp(b), par); }
    if v.len() >= 1 << 17 { one!(f64, f64::from_bits, |a, b| a.total_cmp(b), par); }
    if v.len() >= 1 << 17 { one!(u32, |x: u64| x as u32, |a, b| a.cmp(b), par); }
    if v.len() >= 1 << 17 { one!(i32, |x: u64| x as i32, |a, b| a.cmp(b), par); }
    if v.len() >= 1 << 17 { one!(f32, |x: u64| f32::from_bits(x as u32), |a, b| a.total_cmp(b), par); }
    one!(u64, |x: u64| x, |a, b| a.cmp(b), radix::u64s);
    one!(u32, |x: u64| x as u32, |a, b| a.cmp(b), radix::u32s);
}

#[test]
fn all_small_sizes() {
    let mut r = Rng(1);
    for n in 0..=700 { for p in PATTERNS { for _ in 0..3 { { check(&make(p, n, 64, &mut r)); check(&make(p, n, 32, &mut r)) } } } }
}
#[test]
fn random_sizes() {
    let mut r = Rng(2);
    for _ in 0..1500 { let n = r.next() as usize % 20_000; let p = PATTERNS[r.next() as usize % 9]; { check(&make(p, n, 64, &mut r)); check(&make(p, n, 32, &mut r)) } }
}
#[test]
fn large() {
    let mut r = Rng(3);
    for p in PATTERNS { { check(&make(p, 1_234_567, 64, &mut r)); check(&make(p, 1_234_567, 32, &mut r)) } }
}
#[test]
fn extremes() {
    let mut r = Rng(4);
    for n in [1, 5, 8, 9, 100, 128, 129, 257, 5000] {
        for _ in 0..50 {
            let v: Vec<u64> = (0..n).map(|_| [0, 1, u64::MAX, u64::MAX - 1, 1 << 63, (1 << 63) - 1][r.next() as usize % 6]).collect();
            check(&v);
        }
    }
}

/// Edge cases of run detection: break a nearly sorted array in a single place
#[test]
fn almost_sorted() {
    for n in 2..=300usize {
        for i in 0..n {
            let mut v: Vec<u64> = (0..n as u64).map(|x| 2 * x + 10).collect();
            v[i] = 0; check(&v);
            v[i] = 10_000; v.reverse(); check(&v);
        }
    }
}

/// Distributions that reach each path of `sort` (counting, LSD, MSD, fallback for skew, aborted insertion)
#[test]
fn hybrid_paths() {
    let mut r = Rng(9);
    for n in [399, 400, 1999, 2000, 5000, 32768, 32769, 100_000, 1 << 20, 5_000_000] {
        for k in 0..9 {
            let v: Vec<u64> = (0..n).map(|i| { let x = r.next(); match k {
                0 => x % 4096, 1 => x % 4097, 2 => x >> (x % 64), 3 => (x & 7) << 61 | (x >> 32) & 0xFFFF,
                4 => if i == 5 { u64::MAX } else { x >> 40 }, 5 => if x % 3 == 0 { x } else { x & 0xFFFF },
                6 => u64::MAX - x % 9, 7 => (x >> 60) << 40 | x & 0xFF, _ => x } }).collect();
            check(&v);
        }
    }
}

/// Nearly sorted input and merging (appended tail, rotation, organ pipe, descending first half etc.)
#[test]
fn hybrid_nearly_sorted() {
    let mut r = Rng(11);
    for n in [400, 1000, 4097, 70_000] {
        for k in 0..12 { for m in [u64::MAX, 50] {
            let mut v: Vec<u64> = (0..n).map(|_| r.next() % m).collect();
            v.sort();
            match k {
                0 => for _ in 0..5 { let i = r.next() as usize % n; v[i] = r.next() % m },
                1 => for x in &mut v[n - n / 20..] { *x = r.next() % m },
                2 => for x in &mut v[n / 2..] { *x = r.next() % m },
                3 => v.rotate_left(n / 3), 4 => v.rotate_left(n * 2 / 3 + 1),
                5 => v[n / 2..].reverse(), 6 => v[..n / 2].reverse(),
                7 => { v.reverse(); v[n - 1] = m / 2 } 8 => { v.reverse(); v[..n / 3].sort() }
                9 => for i in (0..n - 3).step_by(9) { v.swap(i, i + 3) },
                10 => { v[0] = m - 1 } _ => { v[n - 1] = 0; v[n - 2] = 0 }
            }
            check(&v);
        }}
    }
}

/// Merging runs, and counting values with regular gaps
#[test]
fn hybrid_runs_and_strides() {
    let mut r = Rng(13);
    for n in [400, 1000, 9000, 70_000, 200_000] {
        for runs in 2..=10 { for kind in 0..3 {
            let mut v: Vec<u64> = (0..n).map(|_| r.next()).collect();
            for (i, c) in v.chunks_mut(n / runs + 1).enumerate() { c.sort(); if kind == 1 || kind == 2 && i % 2 == 1 { c.reverse() } }
            check(&v);
            for x in &mut v[n - n / 7..] { *x = r.next() }
            check(&v);
            for x in &mut v { *x >>= 50 }
            check(&v);
        }}
        for z in [0, 1, 20, 40, 52] { for kinds in [2, 200, 4000, 5000] { for odd in [false, true] {
            let mut v: Vec<u64> = (0..n).map(|_| (r.next() % kinds) << z).collect();
            if odd { let i = r.next() as usize % n; v[i] = v[i].wrapping_add(1) }
            check(&v);
            check(&v.iter().map(|x| u64::MAX - x).collect::<Vec<_>>());
            check(&v.iter().map(|x| (*x as f64).to_bits()).collect::<Vec<_>>());
        }}}
    }
}

/// Parallel version: redistribution of oversized buckets, counting, skew
#[test]
fn parallel_paths() {
    let mut r = Rng(17);
    for n in [131_071, 131_072, 1 << 20, 3_000_001] {
        for k in 0..9 {
            let v: Vec<u64> = (0..n).map(|i| { let x = r.next(); match k {
                0 => x, 1 => x % 1000, 2 => (x % 1000) << 40, 3 => if x % 100 == 0 { x } else { 1 << 60 | x % 100_000 },
                4 => x >> (x % 64), 5 => if i % 50_000 == 7 { x } else { 1 << 63 }, 6 => (x % 16).wrapping_mul(0x1234_5678_9ABC_DEF1),
                7 => if i < n / 2 { i as u64 } else { x }, _ => u64::MAX - (x % n as u64) } }).collect();
            check(&v);
        }
    }
}

/// Input dominated by one value
#[test]
fn heavy_value() {
    let mut r = Rng(19);
    for n in [400, 1000, 70_000, 200_000] { for part in [2, 3, 100, 10_000] { for h in [0, 5, 1 << 63, u64::MAX, f64::NAN.to_bits(), (-0.0f64).to_bits()] {
        let v: Vec<u64> = (0..n).map(|_| if r.next() % part == 0 { r.next() } else { h }).collect();
        check(&v);
        check(&v.iter().map(|x| if *x == h { h } else { x % 3 + h / 2 }).collect::<Vec<_>>());
    }}}
}

/// Inputs whose sample shows a large gap while a few values have a remainder (tries to fool counting sort)
#[test]
fn rare_offsets_from_stride() {
    let mut r = Rng(23);
    for n in [400, 9000, 70_000, 140_000] { for z in 0..64 { for low in [0, z / 2, z.max(1) - 1] {
        let mut v: Vec<u64> = (0..n).map(|_| r.next() >> z << z).collect();
        for _ in 0..3 { let i = r.next() as usize % n; v[i] ^= 1 << low }
        check(&v);
        // the upper half copied to the lower 32 bits so that 32-bit types see the same shape
        if z >= 32 { check(&v.iter().map(|x| x >> 32).collect::<Vec<_>>()) }
    }}}
}

/// Outliers missed by the sample. They land in the last bucket, whose number need not be the bucket count - 1
#[test]
fn outliers_beyond_sample() {
    let mut r = Rng(29);
    for n in [70_000, 200_000, 1_000_000] { for bits in [30, 41, 63] { for _ in 0..6 {
        let top = (r.next() | 1 << 63) >> (64 - bits);
        let mut v: Vec<u64> = (0..n).map(|_| (r.next() as u128 * top as u128 >> 64) as u64 + 1000).collect();
        for _ in 0..5 { let i = r.next() as usize % n; v[i] = r.next(); let i = r.next() as usize % n; v[i] = r.next() % 1000 }
        check(&v);
    }}}
}

/// Extreme skew and narrow clusters: the path that splits by rank (rank_split)
#[test]
fn skewed() {
    let mut s = 5u64;
    let mut next = || { s = s.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1); (s ^ s >> 29).wrapping_mul(0xBF58_476D_1CE4_E5B9) };
    for n in [4095usize, 10_000, 16_383, 16_384, 30_001, 65_536, 65_537, 300_000] {
        for kind in 0..8 {
            let v: Vec<f64> = (0..n).map(|i| {
                let u = (next() >> 11) as f64 / (1u64 << 53) as f64;
                match kind {
                    0 => u.powi(3), 1 => u.powi(6), 2 => u.powi(20), 3 => 1.0 - u.powi(6),
                    4 => (u * 40.0).floor() / 41.0 + (next() >> 11) as f64 / (1u64 << 63) as f64,
                    5 => if i == 0 { 1.0 } else { u * 1e-12 }, // a single distant outlier
                    6 => 0.5f64.powi((next() % 60) as i32) * (1.0 + u), // the same number of values per factor of two
                    _ => (-u * 40.0).exp(),
                }
            }).collect();
            macro_rules! check { ($t:ty, $f:expr, $cmp:expr) => {{
                let mut a: Vec<$t> = v.iter().map($f).collect();
                let mut b = a.clone();
                vadsort::sort(&mut a);
                b.sort_unstable_by($cmp);
                assert!(a.iter().zip(&b).all(|(x, y)| $cmp(x, y).is_eq()), "{} n {n} kind {kind}", stringify!($t));
            }} }
            check!(u64, |&x| (x * 1.8e19) as u64, |a: &u64, b: &u64| a.cmp(b));
            check!(i64, |&x| ((x - 0.5) * 1.8e19) as i64, |a: &i64, b: &i64| a.cmp(b));
            check!(f64, |&x| x - 0.3, |a: &f64, b: &f64| a.total_cmp(b));
            check!(u32, |&x| (x * 4.2e9) as u32, |a: &u32, b: &u32| a.cmp(b));
            check!(f32, |&x| x as f32, |a: &f32, b: &f32| a.total_cmp(b));
        }
    }
}
