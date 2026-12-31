#!/bin/bash
# Memory and thread checks. Usage: ./sanitize.sh address|thread|memory [cargo test arguments...]
#   e.g. ./sanitize.sh address --features no_avx512
# thread and memory also rebuild the standard library, which needs rust-src of the same version as rustc.
# _mm_stream_* is invisible to sanitizers (inline assembly), so this tests a copy with ordinary stores instead.
set -eu
kind=$1; shift
dir=$(mktemp -d); trap 'rm -rf "$dir"' EXIT
cp -r Cargo.toml src tests examples common "$dir"; [ -f Cargo.lock ] && cp Cargo.lock "$dir"
target=${CARGO_TARGET_DIR:-$PWD/target}/sanitize-$kind
cd "$dir"
sed -i 's/_mm_stream_si128/_mm_store_si128/g' src/hybrid.rs
flags="-Zsanitizer=$kind -Cdebug-assertions=on"; std=-Zbuild-std
case $kind in
    address) flags="$flags -Cunsafe-allow-abi-mismatch=sanitizer"; std= ;;
    memory) flags="$flags -Zsanitizer-memory-track-origins" ;;
esac
RUSTC_BOOTSTRAP=1 RUSTFLAGS=$flags CARGO_TARGET_DIR=$target CARGO_PROFILE_RELEASE_LTO=off \
    cargo test $std --release --target x86_64-unknown-linux-gnu --lib --test correct "$@"
