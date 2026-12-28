# bvw_terrain

Stream terrain into [bevy_voxel_world](https://docs.rs/bevy_voxel_world). `Terrain` implements `VoxelWorldGenerator`, so it can fill gaps in an authored world through `with_fallback`. This crate re-exports the terrain settings and validation tools from [bvw_terrain_core](https://docs.rs/bvw_terrain_core).

For a game that reads precomputed terrain from a world file, use `Terrain::new` with the default features. Enable `precompute` to build terrain from settings or edit it live. The [examples](https://github.com/splashdust/bevy_voxel_world/tree/main/crates/bvw_terrain/examples) cover each source.

## Benchmarking streaming on the web

Run the Node benchmark to compare the lit `noise_terrain_lod`, bar-weight and full worlds with both camera setups. The runner lets Node process chunk tasks between frames and waits for lighting to settle. It reports elapsed time, relative cost, published chunks and lighting work.

Use a Node release that provides `process.getBuiltinModule`. Install `wasm-opt` and the version of `wasm-bindgen-test-runner` matching the lockfile. Run these commands from the workspace root.

```sh
cargo bench --frozen -p bvw_terrain --features precompute --bench streaming -- --prepare
WASM_BINDGEN_TEST_TIMEOUT=1800 \
  CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER="$PWD/crates/bvw_terrain_core/wasm-opt-runner.sh" \
  cargo test --frozen --release --target wasm32-unknown-unknown -p bvw_terrain \
  --features precompute --test web_streaming -- --include-ignored --nocapture
```

The first command prepares the cached world files in Cargo's native target temp directory. The test reads them with Node's file API and serves them through a Bevy memory asset source. The runner applies `wasm-opt -O` and strips debug info.
