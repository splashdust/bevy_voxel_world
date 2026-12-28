#!/usr/bin/env bash
# Run each sample in its own Node process. An allocation failure can trap
# the WASM instance, so retry a smaller square only in a fresh process.
set -euo pipefail

module=$1
shift
runner=$(dirname "$0")/wasm-opt-runner.sh
if [[ "$*" != '--include-ignored --nocapture' ]]; then
    exec "$runner" "$module" "$@"
fi

"$runner" --optimize-only "$module"
optimized=${module%.wasm}.opt.wasm
log=$(mktemp "${module%.wasm}.attempt.XXXXXX")
trap 'rm -f -- "$log"' EXIT
status=0

report_terrain() {
    local name=${1//_/-} size= round=1 last_size elapsed median
    shift
    local -a times=()
    while (( round <= 3 )); do
        if BVW_WEB_PRECOMPUTE_SIDE=$size BVW_WEB_PRECOMPUTE_ROUND=$round \
            WASM_BINDGEN_TEST_TIMEOUT=${WASM_BINDGEN_TEST_TIMEOUT:-3600} \
            wasm-bindgen-test-runner "$optimized" "$@" 2>&1 | tee "$log"; then
            last_size=$(sed -nE "s/^$name, side ([0-9]+), run $round\/3: starting$/\\1/p" "$log")
            elapsed=$(sed -nE "s/^$name, run $round\/3: ([0-9]+\.[0-9]+) ms$/\\1/p" "$log")
            if [[ -z "$last_size" || -z "$elapsed" ]]; then
                printf '%s: Node returned without reporting timings\n' "$name" >&2
                return 1
            fi
            size=$last_size
            times+=("$elapsed")
            round=$((round + 1))
        elif grep -Eiq 'WASM address space refused before precompute|memory allocation of [0-9]+ bytes failed|out of memory|alloc_error_handler|rust_oom' "$log"; then
            last_size=$(sed -nE "s/.*$name, side ([0-9]+), run $round\/3: starting.*/\\1/p" "$log" | tail -n 1)
            if [[ -z "$last_size" ]]; then return 1; fi
            size=$((last_size - 512))
            if (( size <= 0 )); then
                printf '%s: no square fit in 512-voxel steps\n' "$name" >&2
                return 1
            fi
            printf '%s: retrying a %s × %s square in a fresh Node process\n' "$name" "$size" "$size"
            times=()
            round=1
        else
            return 1
        fi
    done
    median=$(printf '%s\n' "${times[@]}" | LC_ALL=C sort -n | sed -n '2p')
    printf '%s, %s × %s (1 thread): median %s ms, samples [%s, %s, %s] ms\n' \
        "$name" "$size" "$size" "$median" "${times[@]}"
}

for terrain in bar_weight full; do
    if ! report_terrain "$terrain" --include-ignored --nocapture "report_${terrain}_precompute"; then
        status=1
    fi
done
exit "$status"
