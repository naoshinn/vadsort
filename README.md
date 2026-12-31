# VADSort

**Vectorized and Adaptive Distribution Sort**: fast sorting for primitive numeric types in Rust.

VADSort looks at a small sample of the input and picks the methods that suit it. Most of the work is done by distribution (values are placed by computing where they belong), with SIMD where it helps.

```rust
let mut v = vec![3.0f64, -1.0, 2.0];
vadsort::sort(&mut v);           // one thread
vadsort::sort_parallel(&mut v);  // all cores
```

| Function | What it does |
|---|---|
| `sort` | Chooses between counting sort, block distribution, tana sort, LSD radix sort, SIMD quicksort and others |
| `sort_parallel` | Parallel version of `sort` |
| `sort_quick` | SIMD quicksort only. Allocates no working memory |

Supported types are `u32`, `i32`, `f32`, `u64`, `i64` and `f64`. The result is the same as that of `sort_unstable` (for floating-point numbers, `sort_unstable_by` with `total_cmp`).

The best available code path is chosen at run time: AVX-512, then AVX2, then no SIMD.

## Performance

Time per element in ns (lower is better), single thread, AVX2 code paths, 1,000,000 elements unless stated otherwise.

| Input | VADSort | VQSort | x86-simd-sort | IPS2Ra | voracious | `sort_unstable` |
|---|---|---|---|---|---|---|
| u64 uniform, 1,000 | **4.62** | 8.46 | 9.50 | 45.24 | 8.54 | 11.27 |
| u64 uniform, 10,000 | **4.13** | 9.82 | 11.15 | 22.44 | 7.43 | 13.35 |
| u64 uniform, 100,000 | **5.98** | 11.37 | 13.17 | 21.51 | 10.78 | 15.68 |
| u64 uniform | **7.15** | 13.88 | 16.12 | 19.95 | 28.94 | 19.48 |
| u64 uniform, 10,000,000 | **8.49** | 16.51 | 18.73 | 27.92 | 31.32 | 23.98 |
| u64 uniform, 100,000,000 | **9.30** | 20.17 | 22.50 | 23.19 | 37.31 | 29.49 |
| u64 exponential | **7.14** | 14.33 | 16.47 | 24.44 | 25.21 | 19.31 |
| u64 zipf | **9.02** | 9.73 | 11.15 | 13.24 | 20.33 | 13.28 |
| u64 extreme skew (x^6) | **9.17** | 14.29 | 16.71 | 22.92 | 30.07 | 19.17 |
| u64 16 distinct values | **2.48** | 3.03 | 3.87 | 4.29 | 6.00 | 4.94 |
| u64 sorted, 1% swapped | **7.40** | 14.82 | 16.80 | 8.89 | 27.77 | 19.27 |
| u64 ascending, then descending | 5.13 | 14.24 | 18.18 | 14.46 | **4.66** | 22.64 |
| f64 uniform | **8.34** | 13.02 | 12.41 | - | 16.27 | 31.70 |
| f32 uniform | **5.36** | 7.21 | 6.44 | - | 20.85 | 29.35 |
| u32 uniform | **5.43** | 6.16 | 6.54 | 19.71 | 23.96 | 17.60 |

Conditions: a cloud VM with an Intel Xeon at 2.6 GHz, pinned to one core. rustc 1.100.1 and clang 23.1.5 (the same LLVM), both optimizing for `haswell`. Each number is the median of three separate runs. Repeated runs typically differ by several percent and sometimes much more, so treat small differences as ties. The raw data is in [`compare/results/xeon-avx2.csv`](compare/results/xeon-avx2.csv), and [`compare/`](compare/) has the benchmark program.

Known weak spots:

* Inputs with only two distinct values: VQSort is about twice as fast.
* Strongly skewed `f64` arrays of around 60,000 elements: x86-simd-sort is faster.
* Some skewed `u32` arrays of around 1,000 elements: VQSort is much faster.
* On CPUs with AVX-512, the lead over VQSort and x86-simd-sort is smaller, because tana sort uses only AVX2.

These libraries were chosen because their source was available to run. Published results of F5 (Arman and Loguinov, ICDE 2026) suggest that it is faster than VADSort on large arrays, but it could not be tested here.

## How it works

`sort` works in these steps:

1. **Nearly sorted input** is finished by insertion sort with a cost limit (exponential search, binary search, `memmove`). If a long prefix is sorted, only the rest is sorted and then merged.
2. **Few distinct values** (a narrow range, or multiples of a power of two) are counted.
3. **More than 65,536 elements** are first distributed by the top digit into up to 2,048 buckets, block by block and in place, like IPS4o. If one value dominates, it is only counted.
4. **Each bucket** is sorted by one of the following:
   * *Tana sort*, for 64-bit keys that are spread evenly (see below).
   * *Tana sort by rank*, for larger skewed buckets: shelves are assigned by approximate rank instead of by value.
   * *Splitting by rank* first, if the skew is too strong even for that.
   * LSD radix sort on the top log2(n) + 3 bits, followed by insertion sort.
   * SIMD quicksort, for small buckets and many duplicates.

32-bit types use only counting sort and the SIMD quicksort in a single thread.

### Tana sort

*Tana* (棚) is Japanese for "shelf". Tana sort scatters and sorts with a single write.

The value range is cut into intervals of four elements on average, each with a shelf of eight slots (one cache line). Empty slots hold infinity. A shelf is always sorted, and inserting `x` into the shelf `v` updates all slots at once:

```text
v'[i] = min(v[i], max(v[i-1], x))
```

There is no count to maintain, no position to search for and no branch. A full shelf spills its maximum. Spilled values are at least as large as everything left on the shelf, so they are sorted separately and put right after it.

We have not found this combination described elsewhere, but have not done a thorough literature search either. Pointers to earlier work are welcome.

### Memory

`sort` allocates about 1.8 MB plus 0.4% of the input. Merging a sorted prefix additionally needs as much memory as the rest of the input. `sort_parallel` needs working memory as large as the input.

## Limitations

* Only plain numbers: no key-value pairs, structs, strings or custom comparisons.
* The SIMD code is for x86-64 only. Other CPUs use radix sort or the standard library.
* So far measured on two Intel CPUs only, and tested on Linux only.

## Testing

```sh
cargo test --release
cargo test --release --features no_avx512    # test the AVX2 paths on an AVX-512 machine
cargo test --release --features no_simd      # test the paths without SIMD
cargo run --release --example fuzz -- 300    # compare with the standard sort on random inputs for 300 seconds
cargo run --release --example bench -- u64 random,dup16 1000,1000000
```

The code uses `unsafe` extensively. `./sanitize.sh address|thread|memory` runs the tests under AddressSanitizer, ThreadSanitizer and MemorySanitizer (Linux, x86-64). All tests pass under AddressSanitizer; with AVX2 they also pass under MemorySanitizer, and the parallel tests under ThreadSanitizer. Miri has not been run.

## Acknowledgments

* [IPS4o](https://github.com/ips4o/ips4o) for in-place distribution in blocks
* [F5](https://arif-arman.github.io/papers/F5_icde_26.pdf) (Arman and Loguinov, ICDE 2026) for avoiding store-to-load stalls while distributing
* [VQSort](https://github.com/google/highway/tree/master/hwy/contrib/sort) and [x86-simd-sort](https://github.com/numpy/x86-simd-sort) for ideas on vectorized quicksort
* RRQS (Recursive Rank Quantization Sort), an earlier experiment of the repository owner, for splitting by approximate rank

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
