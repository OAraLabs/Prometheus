# Changelog fragments

Each pull request adds one file here, instead of editing `CHANGELOG.md`. Two pull requests then never
edit the same lines, so neither conflicts with the other over the changelog.

- **Name:** the pull request's number, `1002.md`. Before the PR has a number, use a short slug of
  lowercase letters, digits and dashes (`tensorfold-provider.md`) and keep it; renaming is not needed.
- **Content:** one or more entries in the changelog's own style. Each entry starts with `- `; a longer
  entry continues on lines indented by two spaces. No headings.

  ```markdown
  - Providers: TensorFold works as a local inference server (`provider: tensorfold`).
  ```

- **Check:** `python scripts/changelog.py check` (the test suite runs it). `preview` prints what the
  next release gets.
- **Release:** the release pull request runs `python scripts/changelog.py release <version>`, which
  writes the version's section in `CHANGELOG.md` from these files and deletes them. The release
  captain then adds the section's headings by hand.

`## Unreleased` in `CHANGELOG.md` keeps only its pointer line to this folder, and the check fails
if a pull request adds an entry there.
