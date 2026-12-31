//! Portable LSD radix sort (8-bit digits, skipping digits that are equal in all values). No SIMD and no unsafe out-of-bounds access.

macro_rules! radix {
    ($name:ident, $t:ty, $d:expr, $min:expr) => {
        pub fn $name(v: &mut [$t]) {
            let n = v.len();
            if n < $min || n > u32::MAX as usize || v.is_sorted() {
                return v.sort_unstable();
            }
            let mut h = [[0u32; 256]; $d];
            for &x in v.iter() {
                for d in 0..$d {
                    h[d][(x >> (8 * d)) as u8 as usize] += 1;
                }
            }
            let mut tmp = vec![0 as $t; n];
            let mut in_tmp = false;
            for d in 0..$d {
                let sh = 8 * d;
                let hist = &mut h[d];
                if hist[(v[0] >> sh) as u8 as usize] as usize == n {
                    continue;
                }
                let mut sum = 0;
                for c in hist.iter_mut() {
                    let k = *c;
                    *c = sum;
                    sum += k;
                }
                let (src, dst): (&[$t], &mut [$t]) = if in_tmp { (&tmp, v) } else { (v, &mut tmp) };
                for &x in src {
                    let c = &mut hist[(x >> sh) as u8 as usize];
                    dst[*c as usize] = x;
                    *c += 1;
                }
                in_tmp = !in_tmp;
            }
            if in_tmp {
                v.copy_from_slice(&tmp);
            }
        }
    };
}
radix!(u64s, u64, 8, 1024);
radix!(u32s, u32, 4, 512);
