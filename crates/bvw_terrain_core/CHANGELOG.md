# Changelog

## 0.1.0

Initial release of the terrain generation algorithms, independent of Bevy.

- Defines and validates versioned terrain settings, painted maps and material rules.
- Generates reproducible terrain with noise, erosion, caves, rivers and lakes.
- The optional `precompute` feature supports full and incremental precomputation of terrain columns and fill hint bounds.

See the [crate overview](README.md) and [terrain settings reference](../../docs/world-file-format/kinds/bvw-terrain.md).
