# bvw_terrain_core

Define and validate terrain settings, read precomputed columns and determine the voxels in a column without a Bevy dependency. Enable `precompute` to build the columns from settings and painted maps. The test suite checks the results bit for bit across targets.

In a Bevy game or editor, start with [bvw_terrain](https://docs.rs/bvw_terrain). It re-exports the settings, connects the generator to the world and handles streaming.

## Benchmarking precompute on the web

Run the Node benchmark to measure wall time for each reference terrain on one thread. Each sample starts in a fresh process. If the terrain exceeds the address space or allocation fails, the runner retries smaller squares centred on the origin. Compare runs using the rectangle printed by the runner.

Install Node, `wasm-opt` and the version of `wasm-bindgen-test-runner` matching the lockfile. Run the following command from the workspace root.

```sh
CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER="$PWD/crates/bvw_terrain_core/web-precompute-runner.sh" \
  cargo test --frozen --release --target wasm32-unknown-unknown -p bvw_terrain_core \
  --features precompute --test web_precompute -- --include-ignored --nocapture
```

The runner applies `wasm-opt -O` and strips debug info.
