"""Set the app version, and optionally commit and tag it for a release.

    python packaging/bump_version.py 0.4.1          # only edit src/masri_flow/__init__.py
    python packaging/bump_version.py 0.4.1 --tag    # also commit "Release v0.4.1" and tag v0.4.1

Then `git push origin main --follow-tags`. Pushing the tag makes GitHub Actions build the
installer and publish it as a GitHub Release (see .github/workflows/release.yml).
Pre-releases use PEP 440 suffixes, e.g. 0.5.0b1 or 0.5.0rc1 (tag v0.5.0b1).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INIT = ROOT / "src" / "masri_flow" / "__init__.py"
VERSION_RE = re.compile(r"\d+\.\d+\.\d+((a|b|rc)\d+)?")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", help="new version, e.g. 0.4.1 or 0.5.0b1")
    parser.add_argument("--tag", action="store_true", help="commit the change and create the git tag")
    args = parser.parse_args()

    version = args.version.removeprefix("v")
    if not VERSION_RE.fullmatch(version):
        parser.error(f"{version!r} is not a version like 1.2.3, 1.2.3b1 or 1.2.3rc1")

    text = INIT.read_text(encoding="utf-8")
    new_text, count = re.subn(r'__version__ = "[^"]+"', f'__version__ = "{version}"', text)
    if count != 1:
        print(f"Could not find __version__ in {INIT}", file=sys.stderr)
        return 1
    INIT.write_text(new_text, encoding="utf-8")
    print(f"Version set to {version}")

    if args.tag:
        tag = f"v{version}"
        if git("tag", "--list", tag):
            print(f"Tag {tag} already exists", file=sys.stderr)
            return 1
        git("add", str(INIT.relative_to(ROOT)))
        git("commit", "-m", f"Release {tag}")
        git("tag", "-a", tag, "-m", f"Masri Flow {version}")
        print(f"Committed and tagged {tag}. Publish it with: git push origin main --follow-tags")
    return 0


if __name__ == "__main__":
    sys.exit(main())
