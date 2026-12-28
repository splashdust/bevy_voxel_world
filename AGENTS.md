## Website guide

Only humans write the prose in `website/guide/`. Agents may make necessary changes to example code and update references to renamed symbols. In prose, change only the symbol name itself. Leave everything else untouched, including typos, punctuation and formatting.

## Agent skills

### Issue tracker

Local markdown in the git-ignored `.scratch/`, one directory per feature, deleted once the feature ships. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context: `GLOSSARY.md` at the root; ADRs in `docs/adr/` only very sparingly. See `docs/agents/domain.md`.

### Changelogs

Follow the [changelog-writing skill](.claude/skills/changelog-writing/SKILL.md) when writing or reviewing release notes or `CHANGELOG.md` files for any workspace crate.
