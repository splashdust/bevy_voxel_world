# Domain Docs

How the engineering skills should use this repo's domain documentation when exploring the codebase.

## Layout

Single-context:

```
/
├── GLOSSARY.md
├── docs/
│   ├── adr/                 ← rare
│   │   └── <area>/          ← one sub-folder per area, such as world-file-format/
│   └── world-file-format/   ← the world file format spec
└── src/
```

## Before exploring, read these

- **`GLOSSARY.md`** at the repo root.
- **`docs/adr/`**, if it exists: read the ADRs in the sub-folder of the area you're about to work in.
- **`docs/world-file-format/`**, when your work touches what a world file holds on disk. Start at its `README.md`, which indexes the pages.

If any of them is missing, **carry on without mentioning it**. Don't flag that it's missing, and don't suggest creating it upfront.

## Where knowledge lives

The code is the documentation. How a feature works belongs in the code itself: module docs, doc comments, and well-named types (follow the `comment-writing` skill). Domain vocabulary belongs in `GLOSSARY.md`.

The world file format is documented apart from the code, in the format spec in `docs/world-file-format/`. A world file outlives any release of the code, since BVW reads every form it ever wrote, and editors write world files without BVW's internals. So the split is:

- **What a world file holds on disk**, and what any reader or writer must do with it, goes in the format spec.
- **What BVW does with a world file**, such as how it streams, fetches and reloads one, goes in the code.

The format spec is append-only. A form's page only gains optional fields, and a new kind or encoding gets a page of its own. The `world_file` module docs link to the format spec and never restate it.

Before a feature ships, move any information that readers will need into the code, glossary or format specification. See the [issue tracker guide](issue-tracker.md) for the lifetime of local notes.

## ADRs: very sparingly

By default, don't write an ADR. Write one only when a decision meets both of these:

- It can't reasonably be documented next to the code it governs, because it spans many modules or rules out an approach and so leaves no code behind to comment on.
- Without it, the decision would get argued again: someone reading the code would reasonably try the rejected path.

If a decision fits in a module doc, in a doc comment on the type it shapes, or in the format spec, it goes there instead. When `/domain-modeling` or another skill offers to record an ADR, check it against this bar first. If it fails, propose a place in the code or the format spec instead.

ADRs are grouped by area, in sub-folders of `docs/adr/` such as `docs/adr/world-file-format/`. Put a new ADR in its area's sub-folder, and create one if no area fits. Numbers run across all sub-folders, so a number such as ADR-0003 names one ADR: take the next number after the highest anywhere under `docs/adr/`.

## Use the glossary's vocabulary

When your output names a domain concept (in a ticket title, a refactor proposal, a hypothesis, a test name), use the term as defined in `GLOSSARY.md`. Don't drift to synonyms the glossary explicitly avoids.

If the concept you need isn't in the glossary yet, that's a signal: either you're inventing language the project doesn't use (reconsider) or there's a real gap (note it for `/domain-modeling`).

## Flag ADR conflicts

If your output contradicts an existing ADR, say so explicitly rather than quietly overriding it:

> _Contradicts ADR-0003 (…), but worth reopening because…_
