# Changelog

## 0.1.0

Initial release of the reader and writer for [BVW world file format version 1](../../docs/world-file-format/README.md), independent of Bevy.

- Reads and validates manifests, part indexes and content-addressed objects.
- Supports authored voxels, materials, images, markers and terrain data.
- Supports editing voxel regions. The optional `directory` feature supports saving world files to disk.

See the [crate overview](README.md) for available features.
