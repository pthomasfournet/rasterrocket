#!/usr/bin/env python3
"""Write the third-party notices of an `rrocket` build.

Usage: third_party_notices.py [--target TRIPLE] [--features LIST]
                              [--no-default-features] [--output FILE]

The packages are those `cargo tree` lists for `rasterrocket-cli` built for
TRIPLE (default: the host's) with the given features: normal dependencies,
the ones linked into the binary, without proc-macros and their
dependencies, which run only at build time.  For each package the licence
files of its source directory are collected (`LICENSE*`, `LICENCE*`,
`COPYING*`, `NOTICE*`, `PATENTS*`, `UNLICENSE*`, `OFL*`, `COPYRIGHT*`, to
three directory levels, test, benchmark, example and fuzz directories
excluded): this takes in the C sources a `-sys` package vendors, and the
patent licence of the AV1 decoder.  The repository's own crates contribute
the licence files of the third-party data they embed (fonts, CMaps, ICC
profiles), not their own licence, which is LICENSE at the root.

Each distinct text is written once, after the files that carry it.  A
package published without a licence file takes the files of the package
BORROWED names for it, or the copy of its repository's licence file that
SUPPLIED names under scripts/third_party_licences; any other package
without one fails the run, naming it.

Exit code: 0 = written; 1 = a package has no licence file, or cargo failed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

LICENCE_NAME = re.compile(
    r"^(licen[cs]e|copying|notice|patents|unlicense|ofl|copyright)([-._].*)?$",
    re.IGNORECASE,
)
SKIPPED_DIRS = {
    ".git",
    ".github",
    "benches",
    "examples",
    "fuzz",
    "target",
    "test",
    "test-data",
    "testdata",
    "tests",
}
MAX_DEPTH = 3
# Packages published without a licence file, mapped to the package whose
# licence files cover them and the reason.
BORROWED = {
    "alloc-stdlib": (
        "alloc-no-stdlib",
        (
            "published from the same repository (dropbox/rust-alloc-no-stdlib), "
            "whose LICENSE covers it"
        ),
    ),
    "mimalloc": (
        "libmimalloc-sys",
        ("published from the same repository (microsoft/mimalloc), whose LICENSE covers it"),
    ),
}
# Packages published without a licence file that no linked package lends
# one to, mapped to where the files under SUPPLIED_DIR/<package> come from.
SUPPLIED = {
    "blake2s_simd": (
        "the LICENSE at the root of its repository (oconnor663/blake2_simd), "
        "which the package's manifest names and its archive leaves out"
    ),
}
ROOT = Path(__file__).resolve().parent.parent
SUPPLIED_DIR = ROOT / "scripts" / "third_party_licences"

Package = dict[str, Any]


def run(*argv: str) -> str:
    """Return the standard output of ARGV run at the repository root."""
    program = shutil.which(argv[0])
    if program is None:
        sys.exit(f"third_party_notices: {argv[0]} is not on PATH")
    done = subprocess.run(  # noqa: S603 -- fixed programs, arguments from this script
        [program, *argv[1:]], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        sys.exit(f"third_party_notices: {' '.join(argv)} failed:\n{done.stderr}")
    return done.stdout


def licence_files(directory: Path) -> list[Path]:
    """Return the licence files under DIRECTORY, to MAX_DEPTH levels, sorted."""
    found = []
    for here, dirs, files in os.walk(directory):
        depth = len(Path(here).relative_to(directory).parts)
        dirs[:] = sorted(d for d in dirs if d.lower() not in SKIPPED_DIRS and depth + 1 < MAX_DEPTH)
        found.extend(Path(here, f) for f in files if LICENCE_NAME.match(f))
    return sorted(found)


def linked_packages(selection: list[str], target: str) -> set[tuple[str, str]]:
    """Return (name, version) of every package linked into the selected build."""
    tree = run(
        "cargo", "tree", "--locked", "-q", *selection, "--target", target,
        "-e", "normal,no-proc-macro", "--prefix", "none", "-f", "{p}",
    )  # fmt: skip
    linked = set()
    for line in tree.splitlines():
        name, _, rest = line.partition(" ")
        if rest.startswith("v"):
            linked.add((name, rest.split()[0][1:]))
    return linked


def is_fork(package: Package) -> bool:
    """Return whether PACKAGE is a vendored fork: it has an UPSTREAM.toml."""
    return (Path(package["manifest_path"]).parent / "UPSTREAM.toml").exists()


def package_files(
    package: Package, members: set[str], by_name: dict[str, Package]
) -> tuple[str, Path, list[Path]] | None:
    """Return the origin label, the directory and the licence files of PACKAGE.

    None for a repository crate that embeds no third-party data; an empty
    file list for a package without a licence file.
    """
    directory = Path(package["manifest_path"]).parent
    name, version = package["name"], package["version"]
    licence = package.get("license") or "see below"
    if package["id"] in members and not is_fork(package):
        # The crate's own licence is the repository's; nested files are
        # the licences of data it embeds.
        files = [f for f in licence_files(directory) if f.parent != directory]
        return (f"data embedded in {name}", directory, files) if files else None
    if package["id"] in members:
        origin = f"{name} {version} (local fork, crates/{directory.name}), {licence}"
    else:
        origin = f"{name} {version}, {licence}"
    files = licence_files(directory)
    if not files and name in BORROWED:
        lender, reason = BORROWED[name]
        directory = Path(by_name[lender]["manifest_path"]).parent
        files = licence_files(directory)
        origin += f" ({lender}'s file: {reason})"
    elif not files and name in SUPPLIED:
        directory = SUPPLIED_DIR / name
        files = licence_files(directory)
        origin += f" ({SUPPLIED[name]})"
    return origin, directory, files


def host_target() -> str:
    """Return the host's target triple, as rustc reports it."""
    host = re.search(r"^host: (\S+)$", run("rustc", "-vV"), re.MULTILINE)
    if host is None:
        sys.exit("third_party_notices: rustc -vV names no host")
    return host.group(1)


def collect(
    packages: dict[tuple[str, str], Package], members: set[str], by_name: dict[str, Package]
) -> dict[str, list[str]]:
    """Return each distinct licence text of PACKAGES with the files carrying it."""
    texts: dict[str, list[str]] = {}
    unlicensed = []
    for key in sorted(packages):
        found = package_files(packages[key], members, by_name)
        if found is None:
            continue
        origin, directory, files = found
        if not files:
            unlicensed.append(" ".join(key))
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            label = f"{origin}: {path.relative_to(directory).as_posix()}"
            texts.setdefault(text, []).append(label)
    if unlicensed:
        sys.exit("third_party_notices: no licence file in " + ", ".join(unlicensed))
    return texts


def notices(target: str, features: str, *, default_features: bool) -> str:
    """Return the notices of rasterrocket-cli built for TARGET with FEATURES."""
    selection = ["-p", "rasterrocket-cli"]
    if features:
        selection += ["--features", features]
    if not default_features:
        selection.append("--no-default-features")
    linked = linked_packages(selection, target)
    # Every optional package, so that each one the selection links is listed.
    metadata = json.loads(
        run("cargo", "metadata", "--locked", "--all-features", "--format-version", "1")
    )
    members = set(metadata["workspace_members"])
    by_name = {p["name"]: p for p in metadata["packages"]}
    packages = {
        (p["name"], p["version"]): p
        for p in metadata["packages"]
        if (p["name"], p["version"]) in linked
    }
    if linked - packages.keys():
        sys.exit(f"third_party_notices: no metadata for {sorted(linked - packages.keys())}")
    texts = collect(packages, members, by_name)
    third_party = sum(1 for p in packages.values() if p["id"] not in members or is_fork(p))
    defaults = "with" if default_features else "without"
    out = [
        f"THIRD-PARTY NOTICES for rrocket {by_name['rasterrocket-cli']['version']}",
        f"Target {target}; features: {features or 'none'}, {defaults} the default features.",
        "",
        "rrocket is distributed under the MIT licence in LICENSE.  It contains the",
        f"{third_party} third-party packages and the third-party data below, under",
        "the licences that follow.  Each licence text is given once, after the",
        "files that carry it.",
    ]
    for text, labels in texts.items():
        out += ["", "=" * 78, *labels, "-" * 78, text]
    return "\n".join(out) + "\n"


def main() -> int:
    """Write the notices of the build the options describe."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--target", help="target triple (default: the host's)")
    parser.add_argument("--features", default="", help="features of rasterrocket-cli")
    parser.add_argument("--no-default-features", action="store_true")
    parser.add_argument("--output", type=Path, help="output file (default: stdout)")
    opts = parser.parse_args()
    rendered = notices(
        opts.target or host_target(),
        opts.features,
        default_features=not opts.no_default_features,
    )
    if opts.output:
        opts.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
