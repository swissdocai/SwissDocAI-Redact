"""The release version is the same in every file that states it."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from installer.check_version import problems, versions  # noqa: E402


def test_versions_agree():
    assert problems() == []


def test_every_file_found():
    assert "<not found>" not in versions().values()


def test_tag_mismatch_is_reported():
    assert problems(tag="v0.0.0-not-this")
