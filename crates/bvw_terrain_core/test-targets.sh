#!/usr/bin/env bash
# Runs bvw_terrain_core's tests, golden fixtures and all, with `precompute`
# on, in debug and in release, on three targets whose bits must agree:
#
# - the native host;
# - wasm32-unknown-unknown, in Node, with wasm-bindgen-test-runner as the
#   runner;
# - aarch64-unknown-linux-musl, linked by rust-lld and run by
#   qemu-aarch64-static.
#
# It checks the required tools before building. It runs each configuration
# and returns a failure if any configuration fails.
#
# Usage: crates/bvw_terrain_core/test-targets.sh [arguments for cargo test]
# such as a test's name, to run only the tests whose names hold it.

set -u

workspace=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$workspace" || exit 2

lacking=()

installed=$(rustup target list --installed 2>/dev/null)
for target in wasm32-unknown-unknown aarch64-unknown-linux-musl; do
    if ! grep -qx "$target" <<<"$installed"; then
        lacking+=("the Rust target $target: rustup target add $target")
    fi
done

# rust-lld ships with rustup's toolchains, beside rustc, which finds it there.
host=$(rustc -vV | sed -n 's/^host: //p')
if [ ! -x "$(rustc --print sysroot)/lib/rustlib/$host/bin/rust-lld" ]; then
    lacking+=("rust-lld, which ships with rustup's toolchains: rustup update")
fi

# The runner must be the wasm-bindgen version that Cargo.lock holds.
wasm_bindgen=$(awk '$0 == "name = \"wasm-bindgen\"" { getline; gsub(/version = |"/, ""); print; exit }' Cargo.lock)
runner_version=$(wasm-bindgen-test-runner --version 2>/dev/null | awk '{ print $2 }')
if [ "$runner_version" != "$wasm_bindgen" ]; then
    found=${runner_version:+, where the one on the PATH is $runner_version}
    lacking+=("wasm-bindgen-test-runner $wasm_bindgen$found: cargo install wasm-bindgen-cli --version $wasm_bindgen")
fi

if ! command -v node >/dev/null; then
    lacking+=("Node, which runs the WASM tests: https://nodejs.org, or your system's nodejs package")
fi

if ! command -v qemu-aarch64-static >/dev/null; then
    lacking+=("qemu-aarch64-static, which runs the ARM64 tests: on Fedora, dnf install qemu-user-static-aarch64")
fi

if [ ${#lacking[@]} -gt 0 ]; then
    echo "test-targets.sh needs:" >&2
    for tool in "${lacking[@]}"; do
        echo "- $tool" >&2
    done
    exit 2
fi

results=()
failed=0

# Runs `cargo test` for bvw_terrain_core with `precompute`, with the
# environment and arguments given, and records whether it passed as `$1`.
run() {
    local name=$1
    shift
    echo
    echo "==> $name"
    if env "$@"; then
        results+=("passed  $name")
    else
        results+=("FAILED  $name")
        failed=1
    fi
}

test=(cargo test -p bvw_terrain_core --features precompute)
wasm=(
    CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner
    "${test[@]}" --target wasm32-unknown-unknown
)
arm=(
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER=qemu-aarch64-static
    "${test[@]}" --target aarch64-unknown-linux-musl
)

run "$host natively, debug" "${test[@]}" "$@"
run "$host natively, release" "${test[@]}" --release "$@"
run "wasm32 in Node, debug" "${wasm[@]}" "$@"
run "wasm32 in Node, release" "${wasm[@]}" --release "$@"
run "ARM64 under qemu, debug" "${arm[@]}" "$@"
run "ARM64 under qemu, release" "${arm[@]}" --release "$@"

echo
echo "bvw_terrain_core on three targets:"
for result in "${results[@]}"; do
    echo "  $result"
done
exit $failed
