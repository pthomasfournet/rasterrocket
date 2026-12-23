#!/usr/bin/env python3
"""Report what changed upstream for every vendored crate since its base.

Each vendored crate carries an `UPSTREAM.toml` (crate, version, repository,
path, commit, date, and optionally reviewed, reviewed_date,
reviewed_version, advisories_reviewed).  The reference point is the last review when `reviewed`
is set, else the base commit.  For each crate this reports:

- upstream commits touching the crate's directory after the reference
  commit;
- crates.io releases newer than the reference version;
- RustSec advisories filed against the crate (cargo-deny and cargo-audit do
  not see path dependencies).  An advisory whose identifier is listed in
  `advisories_reviewed` (for example `"RUSTSEC-2026-0001"`) has been judged
  for the fork and is reported as reviewed without raising the status.

It only reads public APIs.  Exit status, the highest that applies: 0 nothing
new; 1 upstream commits or releases only; 2 a lookup failed; 3 a RustSec
advisory names a vendored crate.  Set GITHUB_TOKEN to raise the GitHub API
rate limit.
"""

import json
import os
import pathlib
import sys
import tomllib
import urllib.error
import urllib.request
from http import HTTPStatus
from typing import Any, NamedTuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
PER_PAGE = 100
MAX_PAGES = 10

NOTHING_NEW = 0
UPSTREAM_CHANGES = 1
LOOKUP_FAILED = 2
ADVISORY = 3


class LookupFailedError(Exception):
    """A public API answered with something other than the expected data."""


def get_json(url: str) -> Any:  # noqa: ANN401 -- arbitrary JSON document
    """GET `url` as JSON; `None` on 404."""
    headers = {"User-Agent": "rasterrocket-vendored-check", "Accept": "application/json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {token}"
    if not url.startswith("https://"):
        msg = f"refusing a non-HTTPS URL: {url}"
        raise LookupFailedError(msg)
    request = urllib.request.Request(url, headers=headers)  # noqa: S310 -- HTTPS checked above
    try:
        with urllib.request.urlopen(request, timeout=30) as r:  # noqa: S310 -- HTTPS checked above
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == HTTPStatus.NOT_FOUND:
            return None
        raise


def get_list(url: str) -> list[Any]:
    """GET `url` as a JSON list; `[]` on 404, `LookupFailedError` for any other shape."""
    value = get_json(url)
    if value is None:
        return []
    if not isinstance(value, list):
        msg = f"expected a list from {url}, got {type(value).__name__}"
        raise LookupFailedError(msg)
    return value


def get_paged(url: str) -> list[Any]:
    """GET every page of a GitHub list endpoint (`url` already has a query).

    Raises `LookupFailedError` rather than truncate silently past `MAX_PAGES`.
    """
    items: list[Any] = []
    for page in range(1, MAX_PAGES + 1):
        batch = get_list(f"{url}&per_page={PER_PAGE}&page={page}")
        items += batch
        if len(batch) < PER_PAGE:
            return items
    msg = f"more than {MAX_PAGES * PER_PAGE} items at {url}"
    raise LookupFailedError(msg)


def unreached(repo: str, commit: str) -> set[str]:
    """Return the commits of `repo`'s default branch that `commit` does not reach.

    A rebased series shares one committer date, so a date filter alone
    reports the reference's own ancestors as new; this set excludes them.
    """
    info = get_json(f"https://api.github.com/repos/{repo}")
    if info is None:
        msg = f"no repository {repo}"
        raise LookupFailedError(msg)
    branch = info["default_branch"]
    shas: set[str] = set()
    for page in range(1, MAX_PAGES + 1):
        compare = get_json(
            f"https://api.github.com/repos/{repo}/compare/{commit}...{branch}"
            f"?per_page={PER_PAGE}&page={page}"
        )
        if compare is None:
            msg = f"cannot compare {commit} with {repo}'s {branch}"
            raise LookupFailedError(msg)
        batch = compare["commits"]
        shas.update(c["sha"] for c in batch)
        if len(batch) < PER_PAGE:
            return shas
    msg = f"more than {MAX_PAGES * PER_PAGE} commits after {commit} in {repo}"
    raise LookupFailedError(msg)


def version_key(v: str) -> tuple[int, ...]:
    """Return a sortable key of the release part of semver `v`.

    Pre-release and build suffixes are ignored, so `1.2.0-rc.1` and
    `1.2.0+meta` both key as `1.2.0`.
    """
    release = v.split("+", 1)[0].split("-", 1)[0]
    return tuple(int(p) if p.isdigit() else 0 for p in release.split("."))


class Reference(NamedTuple):
    """The upstream state a vendored crate was last compared against."""

    commit: str
    since: str  # ISO 8601 timestamp; upstream commits after it are new
    version: str
    what: str  # "reviewed" or "vendored base", for the report


def reference(base: dict[str, Any], repo: str) -> Reference:
    """Return the last review when `base` records one, else the vendored base."""
    if "reviewed" in base:
        return Reference(
            base["reviewed"], base["reviewed_date"], base["reviewed_version"], "reviewed"
        )
    # The base commit's own timestamp: `date` may be a calendar day, which
    # would also list the base's same-day ancestors.
    commit = get_json(f"https://api.github.com/repos/{repo}/commits/{base['commit']}")
    since = commit["commit"]["committer"]["date"] if commit else base["date"]
    return Reference(base["commit"], since, base["version"], "vendored base")


def subject(message: str) -> str:
    """Return the first line of a commit message."""
    return message.partition("\n")[0]


class Report(NamedTuple):
    """What changed upstream for one vendored crate since its reference."""

    name: str
    changes: list[str]  # upstream commits and crates.io releases, for the report
    advisories: list[str]  # RustSec advisories not yet reviewed for the fork
    reviewed: list[str]  # RustSec advisories listed in `advisories_reviewed`

    def status(self) -> int:
        """Return the exit status this report alone calls for."""
        if self.advisories:
            return ADVISORY
        return UPSTREAM_CHANGES if self.changes else NOTHING_NEW


def check(manifest: pathlib.Path) -> Report:
    """Return what changed upstream for the crate of `manifest` since its reference."""
    base = tomllib.loads(manifest.read_text(encoding="utf-8"))
    name, repo, path = base["crate"], base["repository"], base["path"]
    ref = reference(base, repo)
    changes = []

    commits = get_paged(
        f"https://api.github.com/repos/{repo}/commits?path={path}&since={ref.since}"
    )
    after = unreached(repo, ref.commit) if commits else set()
    new = [c for c in commits if c["sha"] in after]
    if new:
        changes.append(
            f"{len(new)} upstream commit(s) touch {path}/ since {ref.what} {ref.commit[:9]}:"
        )
        changes += [f"    {c['sha'][:9]} {subject(c['commit']['message'])}" for c in new]

    crate = get_json(f"https://crates.io/api/v1/crates/{name}")
    if crate:
        latest = crate["crate"]["max_stable_version"] or crate["crate"]["max_version"]
        if version_key(latest) > version_key(ref.version):
            changes.append(f"crates.io has {name} {latest} ({ref.what} {ref.version})")

    advisories = get_list(
        f"https://api.github.com/repos/rustsec/advisory-db/contents/crates/{name}"
    )
    known = set(base.get("advisories_reviewed", []))
    found, reviewed = [], []
    for a in advisories:
        ident = a["name"].removesuffix(".md")
        line = f"RustSec advisory: {ident} ({a['html_url']})"
        (reviewed if ident in known else found).append(line)
    stale = sorted(known - {a["name"].removesuffix(".md") for a in advisories})
    changes += [f"advisories_reviewed lists {s}, which names no advisory" for s in stale]
    return Report(name, changes, found, [f"{r} (reviewed)" for r in reviewed])


def main() -> int:
    """Check every vendored crate; return the exit status described above."""
    manifests = sorted(ROOT.glob("crates/*/UPSTREAM.toml"))
    if not manifests:
        print("no vendored crates found")
        return NOTHING_NEW
    status = NOTHING_NEW
    for manifest in manifests:
        try:
            report = check(manifest)
        except (
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            TypeError,
            ValueError,
            LookupFailedError,
        ) as e:
            print(f"{manifest.parent.name}: lookup failed: {type(e).__name__}: {e}")
            status = max(status, LOOKUP_FAILED)
            continue
        if report.status() == NOTHING_NEW:
            print(f"{report.name}: nothing new upstream")
            for f in report.reviewed:
                print(f"  {f}")
            continue
        print(f"{report.name}:")
        for f in report.advisories + report.reviewed + report.changes:
            print(f"  {f}")
        status = max(status, report.status())
    return status


if __name__ == "__main__":
    sys.exit(main())
