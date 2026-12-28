import unittest

from plan import plan


class Selection(unittest.TestCase):
    def features(self, *paths):
        return {row["name"] for row in plan(paths)["features"]}

    def test_docs_do_not_start_cargo(self):
        self.assertFalse(any(plan(["docs/world-file-format/a.md", "website/guide/a.md",
                                   "crates/bvw_terrain/README.md", "CHANGELOG.md"]).values()))

    def test_light_test_does_not_rebuild_terrain(self):
        path = "src/test/light/route.rs"
        self.assertEqual(self.features(path), {"light_propagation"})
        self.assertFalse(plan([path])["terrain"])
        self.assertFalse(plan([path])["core"])
        row, = plan([path])["features"]
        self.assertTrue(row["library"])
        self.assertFalse(row["docs"])
        self.assertFalse(row["light_tuning"])
        self.assertFalse(row["world_file"])

    def test_feature_boundaries(self):
        for path, name in [
            ("src/test/sync/serialise.rs", "serde"),
            ("src/dislodged_fragments/check.rs", "dislodged_fragments"),
            ("src/sub_grid/lift.rs", "sub_grids"),
            ("src/test/light/sub_grids/air_slots.rs", "light_propagation-sub_grids-dislodged_fragments"),
            ("src/test/world_file/reload.rs", "world_file"),
            ("src/world_file/handle.rs", "world_file-light_propagation"),
        ]:
            with self.subTest(path=path):
                self.assertEqual(self.features(path), {name})

    def test_dependencies_flow_from_libraries_but_not_private_tests(self):
        for path, expected in [
            ("crates/bvw_terrain/src/terrain.rs", {"terrain"}),
            ("crates/bvw_terrain_core/tests/caves.rs", {"core"}),
            ("crates/bvw_terrain_core/tests/stacks/mod.rs", {"core", "terrain"}),
            ("crates/bvw_terrain_core/src/surface.rs", {"core", "terrain"}),
            ("crates/bvw_world_file/tests/records.rs", {"world_file"}),
            ("crates/bvw_world_file/src/manifest.rs", {"world_file", "features", "core", "terrain"}),
        ]:
            selection = plan([path])
            with self.subTest(path=path):
                self.assertEqual({k for k in ("world_file", "features", "core", "terrain")
                                  if selection[k]}, expected)

    def test_mixed_changes_select_the_union(self):
        paths = ["crates/bvw_terrain/src/live.rs", "src/test/light/route.rs"]
        self.assertEqual(self.features(*paths), {"light_propagation"})
        self.assertTrue(plan(paths)["terrain"])

    def test_lint_only_changed_packages(self):
        result = plan(["crates/bvw_world_file/tests/records.rs"])
        lint, = result["clippy"]
        self.assertEqual(lint["flags"], "-p bvw_world_file --all-features")
        self.assertTrue(result["format"])
        self.assertFalse(plan(["crates/bvw_world_file/fixtures/terrain/manifest.json"])["clippy"])

    def test_example_and_integration_changes_skip_library_tests(self):
        for path, target in [("examples/light_tuning/scene.rs", "light_tuning"),
                             ("examples/save_load.rs", "save_load"),
                             ("tests/world_file.rs", "world_file")]:
            row, = plan([path])["features"]
            self.assertFalse(row["library"])
            if target == "save_load":
                self.assertEqual(row["serde_examples"], "--example save_load")
            else:
                self.assertTrue(row[target])

    def test_sub_grid_consumers_run_once_together(self):
        for paths in [["src/sub_grid/lift.rs"], ["src/sub_grid/lift.rs", "src/light/route.rs"]]:
            row, = plan(paths)["features"]
            self.assertTrue(row["light_tuning"])
            self.assertTrue(row["world_file"])
            self.assertEqual(row["serde_examples"], "--example save_load --example multiplayer_loopback")

    def test_selector_only_change_tests_just_the_selector(self):
        result = plan([".github/ci/plan.py", ".github/workflows/ci.yml"])
        self.assertTrue(result.pop("selector"))
        self.assertFalse(any(result.values()))

    def test_wasm_runner_and_fixture_inputs(self):
        result = plan(["crates/bvw_terrain_core/wasm-opt-runner.sh"])
        self.assertFalse(result["core"])
        wasm, = result["core_wasm"]
        self.assertTrue(wasm["wasm_opt"])
        result = plan(["crates/bvw_terrain_core/benches/reference/materials.json"])
        self.assertTrue(result["fixtures"])
        self.assertTrue(result["core"])
        self.assertTrue(result["terrain"])
        self.assertFalse(result["world_file"])

    def test_manual_run_keeps_the_complete_matrix(self):
        full = plan([], full=True)
        self.assertEqual(len(full["features"]), 8)
        self.assertEqual(len(full["clippy"]), 4)
        self.assertEqual(len(full["core"]), 6)
        self.assertEqual(len(full["core_wasm"]), 3)
        self.assertTrue(all(full.values()))

    def test_workspace_changes_cover_all_crates(self):
        for path in ["Cargo.toml", "Cargo.lock"]:
            selection = plan([path])
            self.assertTrue(all(selection[k] for k in ("world_file", "features", "core", "terrain", "wasm")))
            self.assertEqual(len(selection["clippy"]), 1)
            self.assertEqual(len(selection["core"]), 1)
            self.assertTrue(all(row["docs"] for row in selection["features"]))
