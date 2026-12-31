---
name: release
description: How to prepare and publish GitHub releases for prime-rl. Use when drafting release notes, tagging versions, or publishing releases.
---

# Releases

The [release workflow](../../.github/workflows/publish-release.yml) publishes a release in three steps.

1. You create a **draft GitHub Release** with the notes inline (`gh release create --draft`).
2. You open a **draft PR** that bumps `version` in `pyproject.toml`.
3. Maintainer merges. The workflow tags the commit, builds the `prl-router` wheels with the
   release's version, attaches them to the draft, publishes it, and triggers the image build
   (`image.yml`).

Release notes live on the GitHub Release. Prime-rl is **not** on PyPI. `prerelease.yml` handles `.dev` tags, which `publish-release.yml` ignores.

## 1. Decide the version

```bash
git fetch origin --tags
grep '^version' pyproject.toml
gh release list --repo PrimeIntellect-ai/prime-rl --limit 5
```

SemVer (`MAJOR.MINOR.PATCH`). Confirm with the user before continuing.

The release pins a `prl-router` dev build. Check that the pin holds the latest router:

```bash
git log -1 --format='%h %cI %s' origin/main -- packages/prl-router          # last router change
git log -1 --format='%h %cI %s' -G'prl_router-' origin/main -- pyproject.toml  # last pin move
```

If the router changed after the pin moved, move the pin first (`packages/prl-router/README.md`, Release).

## 2. Remove the due back-compat shims

Checkpoint shims live for three release cycles (see the back-compat rules in `AGENTS.md`). Each one has a `TODO(<version>)` note that names the release three minor versions after the first release that ships it. List the notes:

```bash
grep -rnE 'TODO\([0-9]+\.[0-9]+\.[0-9]+\)' src packages tools scripts tests
```

Remove each shim whose version is the new version or older, with its tests and docs mentions, before the release. List each checkpoint format that no longer resumes under `# Breaking Changes`. Also list there every config field and CLI flag that changed since the last release, with its migration.

## 3. Draft the notes

Match the prior release's structure: numbered highlights (`# 1.`, ...), then `# Breaking Changes`, `# Bug Fixes`, `# Misc`, `# Contributors`. Use `##` subsections inside a highlight when it bundles multiple items.

```bash
PREV=$(gh release list --exclude-pre-releases --exclude-drafts --limit 1 --json tagName --jq '.[0].tagName')
gh release view "$PREV" --json body --jq .body          # style reference
git log "$PREV"..origin/main --oneline --no-merges      # commits since
gh pr list --base main --state merged --search \
  "merged:>=$(gh release view "$PREV" --json publishedAt --jq .publishedAt)" \
  --limit 500 --json number,title,author                # for PR links + contributors
```

Tips:
- PR refs: `[#1234](https://github.com/PrimeIntellect-ai/prime-rl/pull/1234)`.
- Contributors: order by commit count, use the GH `@username` from the API (not git author names).
- Verify any TOML field names against the actual config classes.

## 4. Create the draft release

```bash
NEW=v0.6.0
gh release create --draft "$NEW" --title "$NEW" --target main --notes-file /tmp/release-notes-$NEW.md
gh release view "$NEW" --json isDraft,tagName --jq '{tagName, isDraft}'   # expect isDraft: true
```

Iterate with `gh release edit "$NEW" --notes-file /tmp/release-notes-$NEW.md`.

## 5. Open the version-bump PR

```bash
git switch -c chore/release-$NEW
# bump `version = "..."` in pyproject.toml
git add pyproject.toml
git commit -m "chore: release $NEW"
git push -u origin "chore/release-$NEW"
gh pr create --draft --title "chore: release $NEW" --body "Bumps version to ${NEW#v}. Draft release: https://github.com/PrimeIntellect-ai/prime-rl/releases/tag/$NEW"
```

Stop. Do not tag, push tags, or flip the draft to published — the workflow does that on merge.

## Recovery

If the workflow tagged the commit but failed to publish the draft, a maintainer or admin can rerun the failed jobs. This also retries any failed router wheel builds or uploads.

If the draft already has its wheels, a maintainer or admin can request publication from `main` with the existing tag in `$NEW`. This skips the wheel build and triggers the image build after publication.

```bash
gh api repos/PrimeIntellect-ai/prime-rl/dispatches \
  -f event_type=publish-release -f "client_payload[tag]=$NEW"
```
