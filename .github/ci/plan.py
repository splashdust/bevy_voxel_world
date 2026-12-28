"""Select CI suites from the paths in a PR or a push to main."""

import json
import os
import sys

LIGHT = "light_propagation"
GRIDS = "sub_grids"
FRAGMENTS = "dislodged_fragments"
WORLD = "world_file"
LIT_WORLD = f"{WORLD},{LIGHT}"
LIT_GRIDS = f"{LIGHT},{GRIDS},{FRAGMENTS}"
ALL = ["default", WORLD, LIT_WORLD, LIGHT, "serde", GRIDS, FRAGMENTS, LIT_GRIDS]


def root_tests(changed, shared, world_lib, full):
    # Test files can select a single feature without also running its examples
    # or consumers. Some tests exercise two features together.
    light = shared or changed("src/light/", "src/test/light", "src/shaders/light.wesl",
                              "src/shaders/lit_pbr.wesl", "src/test/materials.rs",
                              "src/test/face_groups", "src/test/declaration_changes.rs",
                              "src/test/scripted_generator.rs")
    grids = shared or changed("src/sub_grid/", "src/light/sub_grid/", "src/test/sub_grids/",
                              "src/test/light/sub_grids/", "src/test/sync/sub_grids",
                              "src/test/dislodged_fragments/sub_grids", "src/test/not_loaded.rs",
                              "src/test/chunks_in_flight.rs")
    fragments = shared or changed("src/dislodged_fragments/", "src/test/dislodged_fragments",
                                  "src/test/not_loaded.rs")
    world = world_lib or changed("src/test/world_file", "src/test/scripted_source",
                                 "assets/world_files/", "crates/bvw_world_file/fixtures/")
    lit_world = changed("src/world_file/handle.rs", "src/test/world_file.rs",
                        "src/test/world_file/columns.rs")
    suites = set()
    if shared or changed("src/test/", "src/test.rs", "src/light_off.rs", exclude=(
        "src/test/light/", "src/test/world_file", "src/test/scripted_source",
        "src/test/sub_grids/", "src/test/dislodged_fragments", "src/test/sync/",
    )):
        suites.add("default")
    if shared or changed("src/test/sync/serialise", "src/test/translucency.rs"):
        suites.add("serde")
    if world:
        suites.add(LIT_WORLD if light or lit_world else WORLD)
    if sum((light, grids, fragments)) > 1:
        suites.add(LIT_GRIDS)
    elif grids:
        suites.add(GRIDS)
    elif fragments:
        suites.add(FRAGMENTS)
    elif light and not world:
        suites.add(LIGHT)
    if full:
        suites = set(ALL)

    # Reuse the same Bevy build for related targets. For an example-only
    # change the row runs just that example, without the library or doctests.
    def host(*choices):
        return next((name for name in choices if name in suites), choices[0])

    lighting = shared or changed("src/light/", "src/sub_grid/", "examples/light_tuning/")
    examples = [f"--example {name}" for name in ("save_load", "multiplayer_loopback")
                if shared or changed("src/sub_grid/", f"examples/{name}.rs")]
    integration = world_lib or changed("src/sub_grid/", "tests/world_file.rs",
                                       "crates/bvw_world_file/fixtures/")
    docs = world_lib or changed("src/", exclude=("src/test/", "src/test.rs"))
    features = []
    for name in ALL:
        tuning = lighting and name == host(LIGHT, LIT_GRIDS, LIT_WORLD, GRIDS)
        saves = examples if name == host("serde", GRIDS, LIT_GRIDS) else []
        integrate = integration and name == host(WORLD, LIT_WORLD, GRIDS, LIT_GRIDS)
        if name in suites or tuning or saves or integrate:
            features.append(dict(
                name=name.replace(",", "-"), library=name in suites, docs=docs and name in suites,
                flags="" if name == "default" else f"--features {name}",
                light_tuning=tuning, serde_examples=" ".join(saves), world_file=integrate,
            ))
    return features


def plan(paths, full=False):
    paths = {p for p in paths if not p.endswith(".md")}

    def changed(*prefixes, exclude=()):
        return full or any(p.startswith(prefixes) and not p.startswith(exclude) for p in paths)

    workspace = changed("Cargo.toml", "Cargo.lock", ".cargo/", "rust-toolchain")
    files = "crates/bvw_world_file/"
    core = "crates/bvw_terrain_core/"
    terrain = "crates/bvw_terrain/"
    shared = workspace or changed("src/", exclude=(
        "src/light/", "src/light_off.rs", "src/shaders/light.wesl", "src/shaders/lit_pbr.wesl",
        "src/world_file/", "src/sub_grid/", "src/dislodged_fragments/", "src/test/", "src/test.rs",
    ))

    # Follow the crate dependencies and the files that terrain includes by path.
    format_lib = workspace or changed(files + "Cargo.toml", files + "src/")
    world_lib = shared or format_lib or changed("src/world_file/")
    core_lib = format_lib or changed(core + "Cargo.toml", core + "src/")
    references = changed(core + "benches/reference/", core + "tests/fixtures/")
    core_tests = references or changed(core + "tests/", exclude=(core + "tests/web_",))
    terrain_tests = references or changed(core + "tests/common/", core + "tests/noise/",
                                          core + "tests/stacks/", core + "tests/near/")
    terrain_fixtures = changed(files + "fixtures/terrain")
    native = []
    if core_lib or core_tests or terrain_fixtures:
        native = [dict(name="x86-64 Linux", runner="ubuntu-latest", profile="debug", flags="")]
    web = []
    if full:
        native = [dict(name=name, runner=runner, profile=profile, flags=flags)
                  for name, runner in [("x86-64 Linux", "ubuntu-latest"),
                                       ("ARM64 Linux", "ubuntu-24.04-arm"),
                                       ("Windows MSVC", "windows-latest")]
                  for profile, flags in [("debug", ""), ("release", "--release")]]
        web.append(dict(name="release", flags="--release", wasm_opt=False))
    if core_lib or changed(core + "tests/web_"):
        web.append(dict(name="debug", flags="", wasm_opt=False))
    if changed(core + "wasm-opt-runner.sh", "website/package-lock.json"):
        web.append(dict(name="release after wasm-opt", flags="--release", wasm_opt=True))

    # Lint just the edited packages. Only the manual compatibility run
    # checks the additional feature combinations.
    roots = {
        "bevy_voxel_world": ("src/", "tests/", "examples/", "benches/"),
        "bvw_world_file": (files,),
        "bvw_terrain_core": (core,),
        "bvw_terrain": (terrain,),
    }
    sources = {p for p in paths if p.endswith((".rs", "Cargo.toml", "clippy.toml"))}
    packages = [name for name, prefixes in roots.items()
                if any(p.startswith(prefixes) for p in sources)]
    scope = " ".join(f"-p {name}" for name in packages)
    if workspace or changed("clippy.toml"):
        scope = "--workspace"
    clippy = []
    if full:
        clippy = [dict(name=name.replace(",", "-"),
                       flags="--workspace" + ("" if name == "default" else f" --features {name}"))
                  for name in ("default", LIGHT, "serde,light_propagation")]
    if scope:
        clippy.append(dict(name="all-features", flags=f"{scope} --all-features"))

    return dict(
        selector=changed(".github/ci/", ".github/workflows/ci.yml"),
        features=root_tests(changed, shared, world_lib, full),
        clippy=clippy,
        format=changed("rustfmt.toml", ".rustfmt.toml") or any(
            p.endswith(".rs") and p.startswith(("src/", "tests/", "examples/", "benches/", "crates/"))
            for p in sources),
        fixtures=references or changed(".gitattributes", files + "fixtures/", "assets/world_files/"),
        world_file=format_lib or changed(files + "tests/", files + "fixtures/"),
        core=native,
        core_wasm=web,
        terrain=world_lib or core_lib or terrain_tests or terrain_fixtures or changed(
            terrain + "Cargo.toml", terrain + "src/", terrain + "tests/", terrain + "examples/",
            "src/light/", "src/sub_grid/"),
        wasm=world_lib or changed("src/light_off.rs", "examples/world_file.rs"),
    )


if __name__ == "__main__":
    paths = os.fsdecode(sys.stdin.buffer.read()).split("\0")
    selected = plan(paths, full=os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch")
    for key, value in selected.items():
        print(f"{key}={json.dumps(value, separators=(',', ':'))}")
