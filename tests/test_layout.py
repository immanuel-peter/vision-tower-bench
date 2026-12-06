"""Every tracked file sits where AGENTS.md says it belongs."""

import subprocess
from fnmatch import fnmatch
from importlib import import_module
from pathlib import Path

import pytest

from vtb.export import exporter
from vtb.roster import ROSTER, SLUGS

ROOT = Path(__file__).resolve().parents[1]
TOP_LEVEL = {
    ".git-blame-ignore-revs",
    ".github",
    ".gitignore",
    "AGENTS.md",
    "CITATION.cff",
    "CLAUDE.md",
    "CONTEXT.md",
    "LICENSE",
    "README.md",
    "docs",
    "hf",
    "pyproject.toml",
    "scripts",
    "tests",
    "uv.lock",
    "vtb",
}
MARKDOWN = (
    "README.md",
    "AGENTS.md",
    "CLAUDE.md",
    "CONTEXT.md",
    "docs/*.md",
    "hf/*/*.md",
    ".github/*.md",
    ".github/ISSUE_TEMPLATE/*.md",
)


@pytest.fixture(scope="module")
def tracked() -> list[str]:
    return subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()


def test_top_level(tracked):
    stray = sorted({path.split("/")[0] for path in tracked} - TOP_LEVEL)
    assert not stray, (
        f"{stray} sit outside the AGENTS.md layout; notes and one-off work go in tmp/<task>/"
    )


def test_markdown(tracked):
    stray = [
        path
        for path in tracked
        if path.endswith(".md")
        and not any(fnmatch(path, pattern) for pattern in MARKDOWN)
    ]
    assert not stray, (
        f"{stray}: notes and checklists go in tmp/<task>/, findings in the PR body"
    )


def test_no_per_tower_test_files(tracked):
    stray = [
        path
        for path in tracked
        if fnmatch(path, "tests/test_*.py")
        and any(slug in Path(path).stem for slug in SLUGS)
    ]
    assert not stray, f"{stray}: per-Tower cases go in tests/test_towers.py"


def test_published_towers_have_release_bundles():
    published = [t for t in ROSTER if t.model_id.startswith("immanuelpeter/")]
    expected = {t.model_id.split("/")[-1] for t in published}
    actual = {p.name for p in (ROOT / "hf").iterdir() if p.is_dir()} - {"templates"}
    orphaned = sorted(actual - expected)
    assert not orphaned, (
        f"orphaned release directories under hf/: {orphaned}; "
        "every hf/<repo>/ directory must match a published Tower in vtb/roster.py"
    )
    missing = {
        f"{tower.slug} ({repo})": absent
        for tower in published
        for repo in (tower.model_id.split("/")[-1],)
        if (
            absent := [
                name
                for name in ("README.md", "config.json", "LICENSE")
                if not (ROOT / "hf" / repo / name).is_file()
            ]
        )
    }
    assert not missing, (
        f"incomplete release bundles: {missing}; run python -m vtb.export <slug>"
    )


def test_published_towers_have_exporters_and_parity():
    published = [t for t in ROSTER if t.model_id.startswith("immanuelpeter/")]
    for tower in published:
        assert callable(exporter(tower)), (
            f"{tower.slug} must define export() on {tower.adapter_path.split(':')[0]}"
        )
        module_name = tower.adapter_path.split(":")[0].rsplit(".", 1)[-1]
        parity_path = ROOT / "vtb/parity" / f"{module_name}.py"
        assert parity_path.is_file(), (
            f"{tower.slug} is missing {parity_path.relative_to(ROOT)}; "
            "add a parity module matching the adapter module name"
        )
        parity_module = import_module(f"vtb.parity.{module_name}")
        assert callable(getattr(parity_module, "validate", None)), (
            f"vtb/parity/{module_name}.py must define a callable validate()"
        )
