---
name: changelog-writing
description: Write or review CHANGELOG.md entries and release notes for crates in the bevy_voxel_world workspace. Use for release summaries, including links to usage and migration guides. Skip standalone API documentation and tutorials.
---

# Changelog writing

Write for someone deciding whether to upgrade. A quick scan should tell them what they can do now, which problems went away and whether their code needs to change.

## Choose the crate

Compare the changes since the previous release with the public API, feature flags and examples. Give each crate its own `CHANGELOG.md` beside its `Cargo.toml`. When a change spans crates, describe only what users of each crate gain.

- [bevy_voxel_world](../../../CHANGELOG.md) covers the Bevy plugin, including loading authored worlds, voxel generators, meshing and rendering.
- [bvw_world_file](../../../crates/bvw_world_file/CHANGELOG.md) covers the file format, readers, writers and validation.
- [bvw_terrain](../../../crates/bvw_terrain/CHANGELOG.md) covers terrain generation and editing in Bevy.
- [bvw_terrain_core](../../../crates/bvw_terrain_core/CHANGELOG.md) covers terrain settings, algorithms and precomputation independent of Bevy.

## Write the entry

Start the file with `# Changelog`. Put the newest release first. Check the target version against the crate’s own manifest. Use `## Unreleased` for changes without an assigned version. Leave earlier releases intact.

Reserve `##` for releases because the website uses those headings for navigation. Use `### Highlights`, `### Fixes` and `### Migrating from <version>` where helpful. An initial release can open with a sentence about the crate and a few bullets.

Group related changes into short bullets. Describe what users can do or which symptom the fix resolves. Name optional features when they affect availability. Aim for one sentence with a direct link to the relevant guide, API docs or example.

> - The optional `world_file` feature supports loading and streaming authored worlds from [world files](https://github.com/splashdust/bevy_voxel_world/blob/main/README.md#world-files).

Keep setup steps, method calls and edge cases in the usage or API docs. For world files, that includes how to reload a world, configure polling or retry a failed load.

For breaking changes, say who is affected and what changed. Put instructions and before-and-after code in a linked migration guide, as in the [0.21 migration guide](../../../docs/migrations/0.21.0.md).

## Review before publishing

- Check feature names, behaviour and any claimed API removals against the public code.
- Remove implementation history, planning references and internal discussion. Leave benchmark results, test counts and other transient status reports to the tools that produce them.
- Check link targets and anchors. Use absolute URLs in the root changelog so links also work on the website. Crate changelogs can use relative links.
