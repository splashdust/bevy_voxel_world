# bvw_world_file

Read, validate and write [BVW world files](https://github.com/splashdust/bevy_voxel_world/tree/main/docs/world-file-format) without depending on Bevy. A world file is a directory containing a manifest and the objects it names by hash. It can hold authored voxels, materials, markers, images and terrain data.

By default, you supply the bytes. Enable `directory` to read and write a world file on disk. Enable `test_support` to build worlds from scratch and use the shared fixtures in your tests.

For a Bevy game, enable the `world_file` feature on [bevy_voxel_world](https://docs.rs/bevy_voxel_world) to stream a world through Bevy's asset system. The [world_file example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/world_file.rs) shows how to combine a world file with a generator and save edits.
