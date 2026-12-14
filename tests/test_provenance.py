import subprocess

import pytest

from fractal_transunet.provenance import git_sha, provenance, tracked_tree_clean


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "code.py").write_text("x = 1\n")
    _git(tmp_path, "add", "code.py")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    return tmp_path


def test_untracked_outputs_keep_the_tracked_tree_clean(repo):
    (repo / "result.csv").write_text("a\n")
    assert tracked_tree_clean(repo) is True
    assert len(git_sha(repo)) == 40


def test_modified_tracked_file_is_reported_dirty(repo):
    (repo / "code.py").write_text("x = 2\n")
    assert tracked_tree_clean(repo) is False


def test_outside_a_checkout_nothing_is_claimed(tmp_path):
    assert tracked_tree_clean(tmp_path) is None
    assert git_sha(tmp_path) == "unknown"


def test_provenance_records_the_clean_flag():
    assert "git_tracked_clean" in provenance(seed=0)
