#!/bin/sh
# A cargo runner for wasm32-unknown-unknown that runs the tests after
# `wasm-opt -O`, as web builds go through Binaryen: CI sets it as
# CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER, with `wasm-opt` and
# `wasm-bindgen-test-runner` on the PATH.
#
# It runs wasm-opt on rustc's module, before wasm-bindgen, where the website
# runs it on wasm-bindgen's output: wasm-bindgen-test-runner takes rustc's
# module and runs wasm-bindgen itself, so there's no output of it to
# optimise. The tests' bits don't depend on the order. It strips debug info,
# since wasm-bindgen panics reading DWARF that wasm-opt has rewritten. The
# features are the website's list: those rustc targets by default.
set -e
optimize_only=false
if [ "$1" = --optimize-only ]; then
    optimize_only=true
    shift
fi
module=$1
shift
optimised="${module%.wasm}.opt.wasm"
wasm-opt "$module" -O --strip-debug --enable-bulk-memory --enable-bulk-memory-opt \
    --enable-call-indirect-overlong --enable-multivalue --enable-mutable-globals \
    --enable-nontrapping-float-to-int --enable-reference-types --enable-sign-ext \
    --output "$optimised"
if "$optimize_only"; then
    exit 0
fi
exec wasm-bindgen-test-runner "$optimised" "$@"
