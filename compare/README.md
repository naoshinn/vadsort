# Comparison with other sorting libraries

Builds Rust and C++ sorts with the same LLVM version, both at the highest optimization level and for the same CPU, and measures them in one program. Requires Linux, g++, and a clang++ whose LLVM version matches that of rustc (`rustc -vV`).

```sh
git clone https://github.com/numpy/x86-simd-sort.git
git clone https://github.com/google/highway.git
git clone https://github.com/ips4o/ips4o.git
git clone https://github.com/ips4o/ips2ra.git
git clone https://github.com/skarupke/ska_sort.git
export XSS=$PWD/x86-simd-sort HWY=$PWD/highway IPS4O=$PWD/ips4o IPS2RA=$PWD/ips2ra SKA=$PWD/ska_sort
export BOOST_INC="-I/path/to/boost"          # needs Boost.Sort
CLANG=/path/to/clang++ ./build.sh haswell    # AVX2; or `native` for the CPU you are on
ALGO=vadsort,vqsort taskset -c 0 target/haswell/release/compare u64 uniform,zipf 1000,1000000
```

The output is `type,pattern,n,algo,ns_per_elem`. Every result is checked against the standard sort.

| Environment variable | Meaning |
|---|---|
| `ALGO` | Algorithms to run, separated by commas (default: all) |
| `ROUNDS` | Number of rounds; the median is reported |
| `THREADS` | Number of threads for the parallel algorithms (`par_*`) |
| `BIG=1` | For very large arrays: keeps one array only and checks order and checksums |

Notes:

* Versions used: x86-simd-sort f752fdf, Highway 09c104a, IPS4o 1ceaeda, IPS2Ra dc3ddd5, ska_sort 2c14d4b, Boost.Sort 8b8d088.
* Run each algorithm in its own process and pin it to one core for stable results.
* For floating-point numbers, VADSort and the standard sort use `total_cmp`. x86-simd-sort runs without its NaN check.
* The parallel versions of IPS4o and IPS2Ra use TBB queues, replaced here by a mutex-based queue in `stub/`.
* `results/xeon-avx2.csv` is the raw data behind the table in the main README (three runs of each algorithm).
