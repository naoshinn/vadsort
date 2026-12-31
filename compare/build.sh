#!/bin/bash
# Usage: XSS=<x86-simd-sort> HWY=<highway> IPS4O=.. IPS2RA=.. SKA=.. BOOST_INC=.. ./build.sh native|haswell|raptorlake
# BOOST_INC holds the -I options for Boost.Sort and its dependencies.
# Builds C++ and Rust with the same LLVM, both at -O3 and for the same CPU. CLANG selects clang++.
CLANG=${CLANG:-clang++}
set -e
cd "$(dirname "$0")"; M=$1; O=$PWD/target/cpp-$M; mkdir -p "$O"
OPT="-std=c++17 -O3 -march=$M -DNDEBUG"
# haswell = the common base of AVX2 CPUs. The AVX2 target of Highway also requires AES
RT="$M"; [ "$M" = haswell ] && { OPT="$OPT -maes -mpclmul"; RT="haswell -C target-feature=+aes,+pclmulqdq"; }
[ -n "$STATIC" ] && RT="$RT -C target-feature=+crt-static"   # a self-contained executable that can be copied to another Linux machine
rust=$(rustc -vV | awk '/LLVM/{print $3}'); cxx=$("$CLANG" --version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)
echo "rustc LLVM $rust / clang $cxx / $OPT"
[ "$rust" = "$cxx" ] || { echo "LLVM versions differ"; [ -n "$ALLOW_MISMATCH" ] || exit 1; }
"$CLANG" $OPT -DPREFIX=xss_clang -I"$XSS/src" -c shim_xss.cpp -o "$O/xss_clang.o"
"$CLANG" $OPT -pthread -mcx16 -Wno-missing-template-arg-list-after-template-kw -Wno-error -Istub -I"$IPS4O/include" -I"$IPS2RA/include" -I"$SKA" $BOOST_INC -c shim_more.cpp -o "$O/more.o"
g++ $OPT -DPREFIX=xss_g -I"$XSS/src" -c shim_xss.cpp -o "$O/xss_g.o"   # for reference
SRC="$HWY/hwy/contrib/sort/vqsort.cc $HWY/hwy/contrib/sort/vqsort_have.cc"
for t in u64a u32a f64a f32a; do SRC="$SRC $HWY/hwy/contrib/sort/vqsort_$t.cc"; done
for f in $SRC $HWY/hwy/os_rng.cc $HWY/hwy/targets.cc $HWY/hwy/abort.cc $HWY/hwy/per_target.cc $HWY/hwy/aligned_allocator.cc $HWY/hwy/print.cc $HWY/hwy/x86_cpuid.cc $PWD/shim_vq.cpp; do
  [ -f "$f" ] || continue
  echo "$CLANG $OPT -DHWY_COMPILE_ONLY_STATIC -ffunction-sections -fdata-sections -I$HWY -c $f -o $O/$(basename ${f%.*}).o"
done | xargs -P 2 -I{} sh -c "{}"
rm -f "$O/libcmp.a"; ar rcs "$O/libcmp.a" "$O"/*.o
FEAT=""; [ "$M" = native ] || FEAT="--features no_avx512"
CMP_LIB="$O" RUSTFLAGS="-C target-cpu=$RT" cargo build --release $FEAT --target-dir target/$M
