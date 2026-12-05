"""Commands, module entries and builtin package names that the docs show exist."""

import importlib
import importlib.util
import re
from pathlib import Path

from dora_moveit.description.package import BUILTIN_PACKAGES

ROOT = Path(__file__).resolve().parents[2]

DOC_FILES = (
    [ROOT / "README.md", ROOT / "dora-mujoco" / "README.md", ROOT / "tools" / "README.md"]
    + sorted((ROOT / "docs").glob("*.md"))
)

COMMAND_NAME = re.compile(r"(?<![\w-])(dora-moveit-[a-z][a-z-]*)")
MODULE_ENTRY = re.compile(r"-m\s+(dora_(?:moveit|mujoco)[\w.]*)")
TOOLS_SCRIPT = re.compile(r"^\s*(?:\$\s*)?(?:\S*/)?python3?\s+(tools/\S+)")
BUILTIN_NAME = re.compile(r"builtin:([\w-]+)")


def fenced_lines(path):
    """The lines inside fenced code blocks of a Markdown file."""
    inside = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("```"):
            inside = not inside
        elif inside:
            yield line


def _scripts():
    text = (ROOT / "dora_moveit" / "pyproject.toml").read_text(encoding="utf-8")
    for name in ("tomllib", "tomli"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        return set(module.loads(text)["project"]["scripts"])
    match = re.search(r"^\[project\.scripts\]\s*\n(.*?)(?=^\[|\Z)", text, re.S | re.M)
    assert match, "no [project.scripts] section in dora_moveit/pyproject.toml"
    return set(re.findall(r"^([\w.-]+)\s*=", match.group(1), re.M))


def documented_references(files=DOC_FILES):
    """(file, kind, name) for every command, module entry, tools script and builtin name in code blocks."""
    for path in files:
        for line in fenced_lines(path):
            rel = path.name
            for m in COMMAND_NAME.finditer(line):
                yield rel, "command", m.group(1)
            for m in MODULE_ENTRY.finditer(line):
                yield rel, "module", m.group(1)
            m = TOOLS_SCRIPT.match(line)
            if m:
                yield rel, "script", m.group(1)
            for m in BUILTIN_NAME.finditer(line):
                yield rel, "builtin", m.group(1)


def problems(references):
    scripts = _scripts()
    found = []
    for rel, kind, name in references:
        if kind == "command" and name not in scripts:
            found.append(f"{rel}: command {name} is not in [project.scripts]")
        elif kind == "module":
            try:
                spec = importlib.util.find_spec(name)
            except (ImportError, ValueError):
                spec = None
            if spec is None:
                found.append(f"{rel}: module {name} does not exist")
        elif kind == "script" and not (ROOT / name).is_file():
            found.append(f"{rel}: script {name} does not exist")
        elif kind == "builtin" and name not in BUILTIN_PACKAGES:
            found.append(f"{rel}: builtin package {name} is not in BUILTIN_PACKAGES")
    return found


def test_documented_commands_exist():
    references = list(documented_references())
    kinds = {kind for _, kind, _ in references}
    assert {"command", "module", "builtin"} <= kinds  # the scan finds what the docs show
    assert problems(references) == []


def test_detects_missing_entries(tmp_path):
    bad = [
        ("x.md", "command", "dora-moveit-nope"),
        ("x.md", "module", "dora_moveit.render.no_such_module"),
        ("x.md", "script", "tools/render/no_such.py"),
        ("x.md", "builtin", "no_such_arm"),
    ]
    assert len(problems(bad)) == 4


def test_only_fenced_blocks_are_read(tmp_path):
    doc = tmp_path / "d.md"
    doc.write_text("prose dora-moveit-nope\n```bash\ndora-moveit-check x\n```\nmore\n", encoding="utf-8")
    assert list(fenced_lines(doc)) == ["dora-moveit-check x"]


def test_extractors_on_a_stale_document(tmp_path):
    doc = tmp_path / "stale.md"
    doc.write_text(
        "prose: dora-moveit-prose python tools/prose.py builtin:prose -m dora_moveit.prose\n"
        "```bash\n"
        "python tools/render/render.py --list --package builtin:ref_arm\n"
        "python -m dora_moveit.render.cli --help\n"
        "dora-moveit-render --list\n"
        "python tools/missing_script.py --x\n"
        "python -m dora_moveit.missing_module --x\n"
        "dora-moveit-missing --x\n"
        "dora-moveit-check check --package builtin:nope\n"
        "```\n",
        encoding="utf-8",
    )
    refs = list(documented_references([doc]))
    assert ("stale.md", "script", "tools/render/render.py") in refs
    assert not [r for r in refs if "prose" in r[2]]
    assert sorted(problems(refs)) == sorted(
        [
            "stale.md: script tools/missing_script.py does not exist",
            "stale.md: module dora_moveit.missing_module does not exist",
            "stale.md: command dora-moveit-missing is not in [project.scripts]",
            "stale.md: builtin package nope is not in BUILTIN_PACKAGES",
        ]
    )
