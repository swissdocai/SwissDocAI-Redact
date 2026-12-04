"""Check that every file that states the release version states the same one.

    python installer/check_version.py              # all files agree
    python installer/check_version.py --tag v0.3.0 # and they match this tag

The installers take their names and the version Windows and macOS show from
tauri.conf.json; the Python package, the Rust crate and the npm package carry
their own copies. The installer workflow runs this for a tag before it builds,
and tests/test_version.py runs it with the tests. Standard library only.
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _match(path: str, pattern: str) -> str:
    text = (ROOT / path).read_text(encoding="utf-8")
    m = re.search(pattern, text, re.M | re.S)
    return m.group(1) if m else "<not found>"


def versions() -> dict[str, str]:
    package_lock = json.loads((ROOT / "desktop/package-lock.json").read_text(encoding="utf-8"))
    return {
        "pyproject.toml": _match("pyproject.toml", r'^\[project\].*?^version\s*=\s*"([^"]+)"'),
        "swissdocai/__init__.py": _match("swissdocai/__init__.py", r'^__version__\s*=\s*"([^"]+)"'),
        "desktop/src-tauri/tauri.conf.json": json.loads(
            (ROOT / "desktop/src-tauri/tauri.conf.json").read_text(encoding="utf-8"))["version"],
        "desktop/src-tauri/Cargo.toml": _match(
            "desktop/src-tauri/Cargo.toml", r'^\[package\].*?^version\s*=\s*"([^"]+)"'),
        "desktop/src-tauri/Cargo.lock": _match(
            "desktop/src-tauri/Cargo.lock", r'^name = "swissdocai-redact"\nversion = "([^"]+)"'),
        "desktop/package.json": json.loads(
            (ROOT / "desktop/package.json").read_text(encoding="utf-8"))["version"],
        "desktop/package-lock.json": package_lock["version"],
        "desktop/package-lock.json (packages)": package_lock["packages"][""]["version"],
    }


def problems(tag: str | None = None) -> list[str]:
    found = versions()
    expected = tag.removeprefix("v") if tag else found["desktop/src-tauri/tauri.conf.json"]
    source = f"tag {tag}" if tag else "desktop/src-tauri/tauri.conf.json"
    return [
        f"{path}: {version} (expected {expected} from {source})"
        for path, version in found.items()
        if version != expected
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", help="release tag the versions must match, e.g. v0.3.0")
    args = parser.parse_args()
    found = problems(args.tag)
    if found:
        print("Version numbers disagree:", *found, sep="\n  ")
        return 1
    print("Version", versions()["desktop/src-tauri/tauri.conf.json"], "in all files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
