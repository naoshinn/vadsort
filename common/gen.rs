// Input patterns (shared by tests and benchmarks)
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 { // splitmix64
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
}
pub const PATTERNS: [&str; 9] = ["random", "small_range", "dup16", "zipf", "ascending", "descending", "sorted95", "saw", "constant"];
/// Makes values of `bits` bits (sorted patterns stay sorted when truncated to u32)
pub fn make(pat: &str, n: usize, bits: u32, r: &mut Rng) -> Vec<u64> {
    let mut v: Vec<u64> = (0..n).map(|_| r.next() >> (64 - bits)).collect();
    match pat {
        "random" => {}
        "small_range" => v.iter_mut().for_each(|x| *x %= 1_000_000),
        "dup16" => v.iter_mut().for_each(|x| *x %= 16),
        // approximates zipf with s=1 (log-uniform)
        "zipf" => v.iter_mut().for_each(|x| {
            let u = *x as f64 / 2f64.powi(bits as i32);
            *x = (u * (n.max(2) as f64).ln()).exp() as u64;
        }),
        "ascending" => v.sort(),
        "descending" => { v.sort(); v.reverse() }
        "sorted95" => {
            v.sort();
            if n > 0 { for _ in 0..n / 20 { let i = r.next() as usize % n; v[i] = r.next() >> (64 - bits); } }
        }
        "saw" => { let k = (n / 8).max(1); v.chunks_mut(k).for_each(|c| c.sort()) }
        "constant" => v.fill(42),
        _ => panic!("{pat}"),
    }
    v
}
