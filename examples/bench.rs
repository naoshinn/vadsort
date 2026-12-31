//! Usage: cargo run --release --example bench -- [u64|u32|extra] [patterns,..] [sizes,..]
//! Output: type,pattern,n,algo,ns_per_elem  (median of 15 runs, excluding the time to copy)
#[path = "../common/gen.rs"]
mod gen_;
use gen_::*;
use std::{hint::black_box, time::Instant};

const ROUNDS: usize = 15;

fn measure<T: Copy>(srcs: &[Vec<T>], f: fn(&mut [T])) -> f64 {
    let n = srcs[0].len();
    let mut t = vec![];
    let orig: Vec<T> = srcs.concat();
    let mut buf = orig.clone();
    for _ in 0..ROUNDS {
        buf.copy_from_slice(&orig);
        let s = Instant::now();
        for c in buf.chunks_exact_mut(n) { f(black_box(c)) }
        t.push(s.elapsed().as_nanos() as f64 / orig.len() as f64);
    }
    t.sort_by(f64::total_cmp);
    t[ROUNDS / 2]
}

macro_rules! run { ($t:ident, $rad:path, $pats:expr, $sizes:expr) => {{
    use voracious_radix_sort::RadixSort;
    use rdst::RadixSort as _;
    let algos: Vec<(&str, fn(&mut [$t]))> = vec![
        ("sort_unstable", |v| v.sort_unstable()),
        ("sort_stable", |v| v.sort()),
        ("vadsort_quick", |v| vadsort::sort_quick(v)),
        ("vadsort", |v| vadsort::sort(v)),
        ("vadsort_parallel", |v| vadsort::sort_parallel(v)),
        ("rayon", |v| rayon::slice::ParallelSliceMut::par_sort_unstable(v)),
        ("lsd_radix", |v| $rad(v)),
        ("voracious", |v| v.voracious_sort()),
        ("rdst", |v| v.radix_sort_unstable()),
    ];
    for &p in $pats { for &n in &$sizes {
        // Sort 2 million elements or more in different arrays per run so that the branch predictor cannot learn the input
        let mut r = Rng(n as u64 * 31 + 7);
        let k = (2_000_000 / n).max(1);
        let srcs: Vec<Vec<$t>> = (0..k).map(|_| make(p, n, $t::BITS, &mut r).iter().map(|&x| x as $t).collect()).collect();
        for &(name, f) in &algos {
            if std::env::var("ALGO").is_ok_and(|a| !a.split(',').any(|x| x == name)) { continue }
            println!("{},{p},{n},{name},{:.3}", stringify!($t), measure(&srcs, f));
        }
    }}
}}}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let pats: Vec<&str> = match a.get(2).map(|s| s.as_str()) { None | Some("all") => PATTERNS.to_vec(), Some(s) => s.split(',').collect() };
    let sizes: Vec<usize> = a.get(3).map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![10, 30, 100, 1000, 10_000, 100_000, 1_000_000, 10_000_000]);
    let pats = pats.as_slice();
    match a.get(1).map(|s| s.as_str()).unwrap_or("u64") {
        "u64" => run!(u64, vadsort::radix::u64s, pats, sizes),
        "extra" => {
            macro_rules! extra { ($t:ident, $conv:expr, $std:expr) => {
                for &p in pats { for &n in &sizes {
                    let mut r = Rng(n as u64 * 31 + 7);
                    let srcs: Vec<Vec<$t>> = (0..(2_000_000 / n).max(1)).map(|_| make(p, n, 63, &mut r).into_iter().map($conv).collect()).collect();
                    let algos: Vec<(&str, fn(&mut [$t]))> = vec![("sort_unstable", $std), ("vadsort_quick", |v| vadsort::sort_quick(v)),
                        ("vadsort", |v| vadsort::sort(v)),];
                    for &(name, f) in &algos { println!("{},{p},{n},{name},{:.3}", stringify!($t), measure(&srcs, f)) }
                }}
            }}
            extra!(i64, |x| x as i64, |v| v.sort_unstable());
            extra!(f64, |x| x as i64 as f64, |v| v.sort_unstable_by(f64::total_cmp));
            extra!(f32, |x| x as i64 as f32, |v| v.sort_unstable_by(f32::total_cmp));
        }
        _ => run!(u32, vadsort::radix::u32s, pats, sizes),
    }
}
