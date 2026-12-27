"""The repository must hold everything the package needs, and nothing private."""

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from research_agent.store import Store

ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], check=False, capture_output=True, text=True, timeout=20
    ).stdout


def test_no_source_file_is_hidden_by_gitignore():
    ignored = _git("ls-files", "--others", "--ignored", "--exclude-standard", "src", "tests")
    assert [f for f in ignored.splitlines() if "__pycache__" not in f] == []


def test_private_files_stay_ignored():
    private = ["credentials.env", "private/results/alphas.db", "private/brain_session.json"]
    assert _git("check-ignore", *private).split() == private


def test_a_new_log_can_be_opened_by_several_requests_at_once(tmp_path):
    for i in range(10):
        folder = tmp_path / str(i) / "private" / "results"
        with ThreadPoolExecutor(4) as pool:
            assert (
                list(pool.map(lambda _, f=folder: Store.in_dir(f).alphas(), range(4))) == [[]] * 4
            )
