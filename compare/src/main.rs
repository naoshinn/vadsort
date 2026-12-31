//! compare [types] [patterns] [sizes]   output: type,pattern,n,algo,ns_per_elem
use std::{ffi::*, hint::black_box, time::Instant};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize { ((self.next() as u128 * n as u128) >> 64) as usize }
    fn unit(&mut self) -> f64 { ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64 }
    fn shuffle<T>(&mut self, v: &mut [T]) { for i in (1..v.len()).rev() { let j = self.below(i + 1); v.swap(i, j) } }
}

const PATTERNS: [&str; 32] = [
    // value distributions
    "uniform", "normal", "exponential", "zipf", "permutation", "high8bits", "range1000", "sqrt_distinct", "distinct16", "binary", "mostly_equal",
    // order structure
    "ascending", "descending", "swaps1pct", "append5pct", "local_jitter", "runs16", "organ_pipe", "interleave2", "rotated", "block_shuffle", "stride",
    "runs3", "runs4_updown", "runs6", "multiples", "multiples1000", "decimal", "third", "positive", "clusters", "power6",
];

/// Full: values over the whole u64 range (scaled per type, preserving order), Small: integers used as they are
enum Data { Full(Vec<u64>), Small(Vec<u64>) }
use Data::*;

fn make(p: &str, n: usize, r: &mut Rng) -> Data {
    let sorted = |r: &mut Rng| { let mut v: Vec<u64> = (0..n).map(|_| r.next()).collect(); v.sort_unstable(); v };
    match p {
        "uniform" => Full((0..n).map(|_| r.next()).collect()),
        "normal" => Full((0..n).map(|_| {
            let z = (-2.0 * r.unit().ln()).sqrt() * (std::f64::consts::TAU * r.unit()).cos();
            (2f64.powi(63) + z * 2f64.powi(60)) as u64
        }).collect()),
        "exponential" => Full((0..n).map(|_| (-r.unit().ln() * 2f64.powi(58)) as u64).collect()),
        // P(k) ∝ 1/k, k = 1..n
        "zipf" => {
            let mut cdf = Vec::with_capacity(n);
            let mut s = 0.0;
            for k in 1..=n { s += 1.0 / k as f64; cdf.push(s) }
            Small((0..n).map(|_| { let u = r.unit() * s; cdf.partition_point(|&c| c < u) as u64 }).collect())
        }
        "permutation" => { let mut v: Vec<u64> = (0..n as u64).collect(); r.shuffle(&mut v); Small(v) }
        "high8bits" => Full((0..n).map(|_| r.next() & (0xFF << 56)).collect()),
        "range1000" => Small((0..n).map(|_| r.below(1000) as u64).collect()),
        "sqrt_distinct" => { let k = (n as f64).sqrt() as usize; Small((0..n).map(|_| r.below(k) as u64).collect()) }
        "distinct16" => Small((0..n).map(|_| r.below(16) as u64).collect()),
        "binary" => Small((0..n).map(|_| r.below(2) as u64).collect()),
        "mostly_equal" => Full((0..n).map(|_| if r.below(100) == 0 { r.next() } else { 1 << 63 }).collect()),
        "ascending" => Full(sorted(r)),
        "descending" => { let mut v = sorted(r); v.reverse(); Full(v) }
        "swaps1pct" => { let mut v = sorted(r); for _ in 0..n.div_ceil(100) { let (i, j) = (r.below(n), r.below(n)); v.swap(i, j) } Full(v) }
        "append5pct" => { let mut v = sorted(r); let k = n - n / 20; v[..k].sort_unstable(); for x in &mut v[k..] { *x = r.next() } Full(v) }
        // like timestamps: at most a few places away from the right position
        "local_jitter" => Small((0..n).map(|i| (i * 4 + r.below(32)) as u64).collect()),
        "runs16" => { let mut v: Vec<u64> = (0..n).map(|_| r.next()).collect(); v.chunks_mut(n.div_ceil(16)).for_each(|c| c.sort_unstable()); Full(v) }
        "organ_pipe" => Small((0..n).map(|i| i.min(n - i) as u64).collect()),
        "interleave2" => { let v = sorted(r); let w = sorted(r); Full((0..n).map(|i| if i % 2 == 0 { v[i / 2] } else { w[i / 2] }).collect()) }
        "rotated" => { let mut v = sorted(r); v.rotate_left(n / 3); Full(v) }
        "block_shuffle" => { let v = sorted(r); let mut b: Vec<&[u64]> = v.chunks(64).collect(); r.shuffle(&mut b); Full(b.concat()) }
        "runs3" | "runs4_updown" | "runs6" => {
            let k = match p { "runs3" => 3, "runs6" => 6, _ => 4 };
            let mut v: Vec<u64> = (0..n).map(|_| r.next()).collect();
            for (i, c) in v.chunks_mut(n.div_ceil(k)).enumerate() { c.sort_unstable(); if p == "runs4_updown" && i % 2 == 1 { c.reverse() } }
            Full(v)
        }
        // uneven low digits: multiples of 1000 (e.g. ms -> us), and values rounded in decimal
        "multiples1000" => Small((0..n).map(|_| (r.next() >> 24) * 1000).collect()),
        "decimal" => Small((0..n).map(|_| { let x = r.next() >> 20; x - x % 10u64.pow(4 + (x % 5) as u32) }).collect()),
        // a range that is not a power of two; positive numbers only
        "third" => Full((0..n).map(|_| r.next() / 3).collect()),
        // 40 narrow clusters / strongly concentrated near 0
        "clusters" => Full((0..n).map(|_| (r.next() % 40) * (u64::MAX / 41) + r.next() / 1000).collect()),
        "power6" => Full((0..n).map(|_| (r.unit().powi(6) * u64::MAX as f64) as u64).collect()),
        "positive" => Full((0..n).map(|_| r.next() >> 1).collect()),
        // multiples of 1024 only (1000 distinct values)
        "multiples" => Small((0..n).map(|_| r.below(1000) as u64 * 1024).collect()),
        "stride" => Small((0..n).map(|i| (i as u64 * 7919) % n as u64).collect()),
        _ => panic!("{p}"),
    }
}

fn threads() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("THREADS").map_or_else(|_| std::thread::available_parallelism().map_or(1, |x| x.get()), |x| x.parse().unwrap()))
}

trait Elem: Copy + Default + Send + Sync { fn order(a: &Self, b: &Self) -> std::cmp::Ordering; fn full(x: u64) -> Self; fn small(x: u64) -> Self; fn std(v: &mut [Self]); fn stable(v: &mut [Self]); fn bits(self) -> u64; }
impl Elem for u64 { fn order(a: &u64, b: &u64) -> std::cmp::Ordering { a.cmp(b) } fn full(x: u64) -> u64 { x } fn small(x: u64) -> u64 { x } fn std(v: &mut [u64]) { v.sort_unstable() } fn stable(v: &mut [u64]) { v.sort() } fn bits(self) -> u64 { self } }
impl Elem for u32 { fn order(a: &u32, b: &u32) -> std::cmp::Ordering { a.cmp(b) } fn full(x: u64) -> u32 { (x >> 32) as u32 } fn small(x: u64) -> u32 { x as u32 } fn std(v: &mut [u32]) { v.sort_unstable() } fn stable(v: &mut [u32]) { v.sort() } fn bits(self) -> u64 { self as u64 } }
impl Elem for f64 { fn order(a: &f64, b: &f64) -> std::cmp::Ordering { a.total_cmp(b) } fn full(x: u64) -> f64 { (x ^ (1 << 63)) as i64 as f64 } fn small(x: u64) -> f64 { x as f64 } fn std(v: &mut [f64]) { v.sort_unstable_by(f64::total_cmp) } fn stable(v: &mut [f64]) { v.sort_by(f64::total_cmp) } fn bits(self) -> u64 { self.to_bits() } }
impl Elem for f32 { fn order(a: &f32, b: &f32) -> std::cmp::Ordering { a.total_cmp(b) } fn full(x: u64) -> f32 { (x ^ (1 << 63)) as i64 as f32 } fn small(x: u64) -> f32 { x as f32 } fn std(v: &mut [f32]) { v.sort_unstable_by(f32::total_cmp) } fn stable(v: &mut [f32]) { v.sort_by(f32::total_cmp) } fn bits(self) -> u64 { self.to_bits() as u64 } }

unsafe extern "C" { fn vq_target() -> *const c_char; }
type Algos<T> = Vec<(&'static str, fn(&mut [T]))>;
macro_rules! ffi { ($($t:ident [$($name:literal $f:ident),*];)*) => {
    unsafe extern "C" { $($( fn $f(p: *mut $t, n: usize); )*)* }
    fn run_type(t: &str, pats: &[&str], sizes: &[usize]) { match t { $( stringify!($t) => {
        use rdst::RadixSort as _;
        use voracious_radix_sort::RadixSort as _;
        let mut algos: Algos<$t> = vec![
            ("sort_unstable", <$t as Elem>::std),
            ("sort_stable", <$t as Elem>::stable),
            ("vadsort_quick", |v| vadsort::sort_quick(v)),
            ("vadsort", |v| vadsort::sort(v)),
            ("voracious", |v| v.voracious_sort()),
            ("rdst", |v| v.radix_sort_builder().with_parallel(false).with_single_threaded_tuner().sort()),
            ("radsort", |v| radsort::sort(v)),
            ("lsd8", |v| lsd8(v)),
            // parallel versions (threads from the environment variable THREADS)
            ("par_vadsort", |v| vadsort::sort_parallel_with(v, threads())),
            ("par_rayon", |v| rayon::prelude::ParallelSliceMut::par_sort_unstable_by(v, <$t as Elem>::order)),
            ("par_voracious", |v| v.voracious_mt_sort(threads())),
            ("par_rdst", |v| v.radix_sort_unstable()),
        ];
        // SAFETY: passes a valid slice
        $( algos.push(($name, |v| unsafe { $f(v.as_mut_ptr(), v.len()) })); )*
        run::<$t>(t, pats, sizes, algos)
    } )* _ => panic!("{t}") } }
}}
ffi! {
    u64 ["xss_gcc" xss_g_u64, "xss_clang" xss_clang_u64, "vqsort" vq_u64, "std_sort_cpp" std_u64, "ips4o" ips4o_u64, "ips2ra" ips2ra_u64, "ska_sort" ska_u64, "spreadsort" spread_u64, "par_ips4o" pips4o_u64, "par_ips2ra" pips2ra_u64];
    u32 ["xss_gcc" xss_g_u32, "xss_clang" xss_clang_u32, "vqsort" vq_u32, "std_sort_cpp" std_u32, "ips4o" ips4o_u32, "ips2ra" ips2ra_u32, "ska_sort" ska_u32, "spreadsort" spread_u32, "par_ips4o" pips4o_u32, "par_ips2ra" pips2ra_u32];
    f64 ["xss_gcc" xss_g_f64, "xss_clang" xss_clang_f64, "vqsort" vq_f64, "std_sort_cpp" std_f64, "ips4o" ips4o_f64, "ska_sort" ska_f64, "spreadsort" spread_f64, "par_ips4o" pips4o_f64];
    f32 ["xss_gcc" xss_g_f32, "xss_clang" xss_clang_f32, "vqsort" vq_f32, "std_sort_cpp" std_f32, "ips4o" ips4o_f32, "ska_sort" ska_f32, "spreadsort" spread_f32, "par_ips4o" pips4o_f32];
}

/// Textbook LSD radix sort (8 bits at a time, working memory as large as the input). Skips digits equal in all elements
fn lsd8<T: Elem>(v: &mut [T]) {
    let (n, bytes) = (v.len(), size_of::<T>());
    let sign = 1u64 << (bytes * 8 - 1);
    let float = std::any::type_name::<T>().starts_with('f');
    let key = |x: T| { let b = x.bits(); if !float { b } else if b & sign != 0 { !b } else { b | sign } };
    let mut h = vec![[0usize; 256]; bytes];
    for &x in &*v { let k = key(x); for (d, h) in h.iter_mut().enumerate() { h[(k >> (8 * d)) as usize & 255] += 1 } }
    let mut tmp: Vec<T> = Vec::with_capacity(n);
    // SAFETY: each pass writes all n elements at the counted positions before they are read
    unsafe {
        let (mut a, mut b) = (v.as_mut_ptr(), tmp.as_mut_ptr());
        for (d, h) in h.iter_mut().enumerate() {
            if h.contains(&n) { continue }
            let mut s = 0;
            for c in h.iter_mut() { s += std::mem::replace(c, s) }
            for i in 0..n { let x = *a.add(i); let p = &mut h[(key(x) >> (8 * d)) as usize & 255]; *b.add(*p) = x; *p += 1 }
            std::mem::swap(&mut a, &mut b);
        }
        if a != v.as_mut_ptr() { std::ptr::copy_nonoverlapping(a, v.as_mut_ptr(), n) }
    }
}

/// For large arrays (BIG=1). Keeps a single array, and checks that it is sorted and its contents are unchanged (two kinds of sums).
/// Input is made in independent chunks of 2^20, so only distributions without order structure make sense
fn run_big<T: Elem>(t: &str, p: &str, n: usize, rounds: usize, algos: &Algos<T>) {
    let mut v: Vec<T> = Vec::with_capacity(n);
    let sum = |v: &[T]| v.iter().fold((0u64, 0u64), |(a, b), x| { let y = x.bits(); (a.wrapping_add(y), b.wrapping_add((y ^ y >> 29).wrapping_mul(0xBF58476D1CE4E5B9) >> 7)) });
    for (name, f) in algos { let mut times = vec![]; for round in 0..rounds {
        let mut r = Rng(n as u64 * 31 + 7 + round as u64);
        v.clear();
        while v.len() < n {
            let m = (n - v.len()).min(1 << 20);
            match make(p, 1 << 20, &mut r) { Full(x) => v.extend(x.into_iter().take(m).map(T::full)), Small(x) => v.extend(x.into_iter().take(m).map(T::small)) }
        }
        let before = sum(&v);
        let s = Instant::now();
        f(black_box(&mut v));
        times.push(s.elapsed().as_nanos() as f64 / n as f64);
        assert!(v.windows(2).all(|w| T::order(&w[0], &w[1]).is_le()) && sum(&v) == before, "{name} {t} {p} {n}");
    }
    times.sort_by(f64::total_cmp);
    println!("{t},{p},{n},{name},{:.3}", times[rounds / 2]); }
}

fn run<T: Elem>(t: &str, pats: &[&str], sizes: &[usize], algos: Algos<T>) {
    let only = std::env::var("ALGO").ok();
    let algos: Vec<_> = algos.into_iter().filter(|a| only.as_ref().is_none_or(|o| o.split(',').any(|x| x == a.0))).collect();
    let rounds: usize = std::env::var("ROUNDS").map_or(11, |x| x.parse().unwrap());
    let per: usize = std::env::var("TOTAL").map_or(2_000_000, |x| x.parse().unwrap());
    for p in pats { for &n in sizes {
        if std::env::var_os("BIG").is_some() { run_big(t, p, n, rounds, &algos); continue }
        let mut r = Rng(n as u64 * 31 + 7);
        // Different arrays, 2 million elements or more in total, so that the branch predictor cannot learn the input
        let mut orig: Vec<T> = vec![];
        for _ in 0..(per / n).max(1) {
            match make(p, n, &mut r) { Full(v) => orig.extend(v.into_iter().map(T::full)), Small(v) => orig.extend(v.into_iter().map(T::small)) }
        }
        let mut expect = orig.clone();
        expect.chunks_exact_mut(n).for_each(T::std);
        let mut buf = orig.clone();
        let mut times = vec![vec![]; algos.len()];
        for round in 0..rounds { for (k, (name, f)) in algos.iter().enumerate() {
            buf.copy_from_slice(&orig);
            let s = Instant::now();
            for c in buf.chunks_exact_mut(n) { f(black_box(c)) }
            times[k].push(s.elapsed().as_nanos() as f64 / orig.len() as f64);
            if round == 0 { assert!(buf.iter().zip(&expect).all(|(a, b)| a.bits() == b.bits()), "{name} {t} {p} {n}") }
        }}
        for (k, (name, _)) in algos.iter().enumerate() {
            times[k].sort_by(f64::total_cmp);
            println!("{t},{p},{n},{name},{:.3}", times[k][rounds / 2]);
        }
    }}
}

unsafe extern "C" { fn set_threads(n: c_int); }

fn main() {
    rayon::ThreadPoolBuilder::new().num_threads(threads()).build_global().unwrap();
    // SAFETY: only sets an integer
    unsafe { set_threads(threads() as c_int) }
    let a: Vec<String> = std::env::args().collect();
    // SAFETY: returns a static string
    eprintln!("vqsort target: {:?}", unsafe { CStr::from_ptr(vq_target()) });
    let pats: Vec<&str> = if a[2] == "all" { PATTERNS.to_vec() } else { a[2].split(',').collect() };
    let sizes: Vec<usize> = a[3].split(',').map(|x| x.parse().unwrap()).collect();
    for t in a[1].split(',') { run_type(t, &pats, &sizes) }
}
