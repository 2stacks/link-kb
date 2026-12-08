# AGENTS.md — working rules for AI agents in this repo

Applies to any coding agent (Hermes, Claude Code, Codex, …) working in this
repository. Human contributors: this is also the project's release checklist.

## Release process

Release = a version bump. In this order:

1. Bump `.version` (keep the trailing newline).
2. Commit with message `vX.Y.Z - <one-line summary>`.
3. Tag `vX.Y.Z`.
4. `git push origin main --tags`. The tag starts the `release` workflow
   (`.github/workflows/release.yml`), which builds the image from the tagged
   commit, checks that `.version` matches the tag, checks that `app/`,
   `templates/`, `tests/` and `requirements.txt` inside the image match the
   commit (the old "is the new code really in the image" step; a stale
   layer-cached build fails here), runs the test suite inside the image,
   then pushes `ghcr.io/2stacks/link-kb:vX.Y.Z` and `:latest` and signs the
   digest with cosign. Nothing is built or pushed by hand any more
   (manual `docker build`/`docker push` until v1.0.27).
5. Check that the run passed (Actions → release) and note the digest from
   its summary. If it failed, nothing was pushed: fix, then move the tag
   only if the release was never published, otherwise bump to the next
   version. Moving or deleting a `v*` tag is blocked by the repo's tag
   ruleset ("Release tags", since 2026-11-15): disable it in Settings →
   Rules → Rulesets for the fix, then enable it again.
6. Pull requests and pushes to `main` run the same build and tests without
   pushing, so a red check on a PR means the release would fail too. A pull
   request also gets a Trivy comment: the CRITICAL and HIGH CVEs its image
   fixes or adds compared with the newest release (`:latest`).
7. Docs-only change: **no version bump, no tag** — commit and push the doc
   edit as-is (it rides along in the next release's history). If the docs
   change is substantial enough to warrant its own bump, propose that in a
   plan first and get approval.
8. **Any `.version` bump requires an approved plan first** — never bump
   mid-flow while a change is still being discussed. While a code change is
   in discussion, reserve the next code-release number for it; do not
   consume numbers for interim docs commits (lesson: v1.0.25/v1.0.26 were
   burned on two docs-only bumps while the tag-sync code change was still
   being scoped — user pushed back 2026-09-11).

The remote deployment is pull-based by the user — agents never deploy.

## Documentation must track the code (verify before tagging)

The README drifted badly once; don't let it drift again. Before tagging any
release that touches configuration, API, or behavior:

- **README config table**: must cover **every** `os.getenv(...)` in `app/`.
  Verify with a script, not by eye — diff the code's env vars against the
  table rows and require both sets to match exactly (no missing, no invented).
- **`.env.example`**: no dead variables — every var listed must be read by
  code. New optional vars go in as commented lines with their default value
  and a one-line purpose comment.
- **Provider-agnostic docs**: never tie documentation to a specific host,
  hardware, or service (no machine names, no GPU models, no host-specific
  URLs). Users choose their own embedding backend and deployment.
- New API endpoints get a row in the README API table in the same commit.

## Tests

- Suite lives in `tests/` (pytest style, all offline — Linkding fetches,
  page extraction, and embedding calls are monkeypatched; never add a test
  that needs network or a real model endpoint).
- Run with `python -m pytest tests/ -v` (pytest ships in the image and the
  venv). `python tests/run_all.py` works as a fallback where pytest is
  unavailable.
- Run against the shipped image too, since the image pins its own dependency
  versions: `docker run --rm --entrypoint python ghcr.io/2stacks/link-kb:latest -m pytest /app/tests -v`
  CI runs exactly this on every PR, push and release tag (release workflow).
- **Every bug fix ships with a regression test that fails on the pre-fix
  commit and passes after.** Verify both directions before releasing.

## Lessons learned (bugs that shipped before being caught)

- **chromadb `Collection.get()` positional arg trap.** `col.get(["ids"])` is
  an `ids` FILTER, not an include list — it silently returns `[]` for a
  nonexistent id. Always pass `include=` as a keyword. (This made the
  full-index stale cleanup a silent no-op for four releases; deleted
  bookmarks only left the index via diff_index. Regression:
  `tests/test_stale_cleanup.py`.)
- **Python `global` rebinding trap.** Reassigning a module-level name inside
  a function without declaring `global` creates a throwaway local; module
  state silently keeps its old value. (This hid UI progress on every index
  run after the first. Regression: `tests/test_progress_state.py`.)
- **Silent no-ops are the dangerous class.** Both bugs above failed without
  any error or log line. When writing cleanup/delete logic that depends on a
  list of ids, assert the list is non-trivial (or log its length) in dev.
- **Write-back plans must account for the destination, not just the source.**
  Phase 3's first redirect pass (v1.0.23) proposed `update_url` for 55 links
  whose redirect target was *already bookmarked* — executing would have
  created 55 duplicate URLs (the exact thing manual dedup removes). A
  mutation rule is only safe when it checks the *destination* state in the
  target system, not just the health record. Skip is fine, but it must be
  visible: v1.0.24 surfaces these in `skipped_dup_targets` rather than
  dropping them (same silent-no-op rule as above).
- **Linkding `PATCH /api/bookmarks/<id>/` requires a JSON body.** A
  form-encoded body is answered with `415 Unsupported Media Type` — no
  mutation, no obvious error if you don't check the status code. Send
  `Content-Type: application/json` (e.g. `requests.patch(...,
  json={...})`) and assert 200/202 on every write. (2026-09-11: a stale-tag
  strip failed 159/159 this way; caught only because the script checked
  status codes. The AGENTS.md "silent no-ops" rule applies to any
  write-back script, not just the server.)

## Known limitations (not bugs)

- Single gunicorn worker: in-memory index progress (`full_progress` /
  `diff_progress`) is per-process and is lost on container restart. The UI
  then shows no progress bar until the next run — expected behavior.
- After a completed full index, the `Links:` count in the UI should equal
  Linkding's API count. If it doesn't, suspect the bookmark fetch, not the
  cleanup.
- `@HEALTH_HTTP_*` bookmark tags are a static snapshot while the health
  store refreshes every index — the two drift over time. With
  `LINK_HEALTH_TAG_SYNC=true` (v1.0.27, default off) tags are reconciled at
  the end of each full index; with it off, tag accuracy is only as fresh as
  the last manual or sync pass.
