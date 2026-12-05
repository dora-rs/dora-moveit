"""Which core this is: its commit (when known), version and, in a source checkout, where the checkout is.

The commit comes from git only when the installed ``dora_moveit`` package directory is the one a checkout holds
(``<top>/dora_moveit/dora_moveit``). A copy installed into a virtual environment that happens to sit inside some
other git repository does not take that repository's commit. A pip install from a VCS URL records its commit in
``direct_url.json``; any other install has only its version.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import dora_moveit

DISTRIBUTION = "dora-moveit"


def git_head(directory: Path) -> Tuple[Optional[str], Optional[Path]]:
    """``(HEAD commit, top level)`` of the git checkout holding ``directory``, or ``(None, None)``."""
    try:
        out = subprocess.run(["git", "-C", str(directory), "rev-parse", "HEAD", "--show-toplevel"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None, None
    lines = out.stdout.split()
    if out.returncode != 0 or len(lines) != 2:
        return None, None
    return lines[0], Path(lines[1]).resolve()


def _direct_url_commit() -> Optional[str]:
    try:
        text = importlib.metadata.distribution(DISTRIBUTION).read_text("direct_url.json")
        info = json.loads(text) if text else {}
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return None
    vcs = info.get("vcs_info") if isinstance(info, dict) else None
    commit = vcs.get("commit_id") if isinstance(vcs, dict) else None
    return commit if isinstance(commit, str) and commit else None


def core_identity(pkg_dir: Optional[Path] = None) -> Dict[str, Optional[str]]:
    """``commit``, ``commit_source`` (``git``, ``direct_url`` or None), ``version`` and ``path`` of the core.

    ``path`` is the repository root of a source checkout, None for an installed copy. ``pkg_dir`` is the package
    directory to judge (default: the imported ``dora_moveit``); tests point it elsewhere."""
    here = (Path(dora_moveit.__file__).resolve().parent if pkg_dir is None else Path(pkg_dir).resolve())
    version = getattr(dora_moveit, "__version__", None)
    commit, top = git_head(here)
    if top is not None and (top / "dora_moveit" / "dora_moveit").resolve() == here:
        return {"commit": commit, "commit_source": "git", "version": version, "path": str(top)}
    url_commit = _direct_url_commit()
    if url_commit:
        return {"commit": url_commit, "commit_source": "direct_url", "version": version, "path": None}
    return {"commit": None, "commit_source": None, "version": version, "path": None}


def package_commit(root: Path, core_commit: Optional[str] = None) -> Optional[str]:
    """The commit to record for the package at ``root``.

    A builtin package (one that ships inside the core) takes the core's commit, never that of whatever git
    repository the installed core happens to sit in; any other package takes the HEAD of its own checkout.
    ``core_commit`` is the core's commit when the caller already holds it; otherwise it is looked up."""
    from dora_moveit.description.package import BUILTIN_PACKAGES  # late: that module imports the conformance package

    resolved = Path(root).resolve()
    if resolved in {Path(d).resolve() for d in BUILTIN_PACKAGES.values()}:
        return core_commit if core_commit is not None else core_identity()["commit"]
    return git_head(root)[0]


def core_package_dirs() -> List[Path]:
    """The installed ``dora_moveit`` package directory and, when it imports, the ``dora_mujoco`` one."""
    dirs = [Path(dora_moveit.__file__).resolve().parent]
    try:
        spec = importlib.util.find_spec("dora_mujoco")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin:
        dirs.append(Path(spec.origin).resolve().parent)
    return dirs
