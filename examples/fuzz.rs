//! fuzz [seconds] [seed]: keeps comparing with the standard sort on random combinations of distribution, gaps, outliers and order.
#[allow(dead_code)]
#[path = "../common/gen.rs"]
mod g;
use g::Rng;
use vadsort::*;

fn make(r: &mut Rng) -> Vec<u64> {
    let top = [300, 3000, 40_000, 300_000][(r.next() % 16).min(3) as usize ^ 3];
    let n = (r.next() % top) as usize;
    let (keep, shift, base) = (r.next() % 65, r.next() % 64, r.next() >> (r.next() % 64));
    let kinds = 1 + (r.next() >> (r.next() % 64));
    let kind = r.next() % 6;
    let heavy = r.next() >> (r.next() % 64);
    let part = 1 + r.next() % 300;
    let mut v: Vec<u64> = (0..n as u64).map(|i| { let x = r.next(); let y = match kind {
        0 => if keep == 0 { 0 } else { x >> (64 - keep) },
        1 => x % kinds,
        2 => x >> (x % 64),
        3 => i.wrapping_mul(kinds),
        4 => if x % part == 0 { r.next() } else { heavy },
        _ => (x as f64 / 1e9).to_bits(),
    }; base.wrapping_add(y << shift) }).collect();
    if n > 0 {
        match r.next() % 5 { 0 => v.sort(), 1 => { v.sort(); v.reverse() } 2 => { v.sort(); v.rotate_left(r.next() as usize % n) }
            3 => { let k = 1 + r.next() as usize % n; v.chunks_mut(k).for_each(|c| c.sort()) } _ => {} }
        for _ in 0..r.next() % 8 { let i = r.next() as usize % n; v[i] = match r.next() % 3 { 0 => r.next(), 1 => v[i] ^ 1 << (r.next() % 64), _ => v[r.next() as usize % n] } }
    }
    v
}
fn check<T: Key + Copy>(v: &[u64], conv: fn(u64) -> T, cmp: fn(&T, &T) -> std::cmp::Ordering, bits: fn(T) -> u64, what: &str, threads: usize) {
    let src: Vec<T> = v.iter().map(|&x| conv(x)).collect();
    let mut e = src.clone();
    e.sort_by(cmp);
    let run = |name: &str, f: &mut dyn FnMut(&mut [T])| {
        let mut a = src.clone();
        f(&mut a);
        if !a.iter().zip(&e).all(|(&x, &y)| bits(x) == bits(y)) {
            println!("mismatch: {name} {what} n={} first {:x?}", v.len(), &v[..v.len().min(8)]);
            std::process::exit(1);
        }
    };
    run("sort_quick", &mut |a| sort_quick(a));
    run("sort", &mut |a| sort(a));
    if v.len() >= 1 << 17 { run("sort_parallel", &mut |a| sort_parallel_with(a, threads)) }
}
fn main() {
    let a: Vec<u64> = std::env::args().skip(1).map(|x| x.parse().unwrap()).collect();
    let (secs, seed) = (*a.first().unwrap_or(&60), *a.get(1).unwrap_or(&1));
    let (mut r, start, mut count) = (Rng(seed), std::time::Instant::now(), 0);
    while start.elapsed().as_secs() < secs {
        let v = make(&mut r);
        let t = 2 + (r.next() % 6) as usize;
        match r.next() % 6 {
            0 | 1 => check(&v, |x| x, u64::cmp, |x| x, "u64", t),
            2 => check(&v, |x| x as i64, i64::cmp, |x| x as u64, "i64", t),
            3 => check(&v, f64::from_bits, f64::total_cmp, f64::to_bits, "f64", t),
            4 => check(&v, |x| (x >> 32 ^ x) as u32, u32::cmp, |x| x as u64, "u32", t),
            _ => check(&v, |x| f32::from_bits((x >> 32) as u32), f32::total_cmp, |x| x.to_bits() as u64, "f32", t),
        }
        count += 1;
    }
    println!("{count} inputs, all correct (seed {seed})");
}
