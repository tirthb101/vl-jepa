"""The recorded origin of gated files must be true, also when the script runs again."""

import pytest
from huggingface_hub.errors import GatedRepoError

from scripts import download_models as dl

REPO = "google/embeddinggemma-300m"


@pytest.fixture
def hub(monkeypatch):
    """A fake Hub: `access` says whether the official repo is readable; downloads are recorded."""
    state = {"access": False, "downloads": []}

    class Api:
        def auth_check(self, repo):
            if not state["access"]:
                raise GatedRepoError.__new__(GatedRepoError)

    def download(repo, local_dir, allow_patterns, force_download):
        state["downloads"].append((repo, force_download))
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "tokenizer.json").write_text(repo)

    monkeypatch.setattr(dl, "HfApi", Api)
    monkeypatch.setattr(dl, "snapshot_download", download)
    return state


def test_origin_survives_a_second_run_and_switches_when_access_is_granted(hub, tmp_path):
    source = tmp_path / "SOURCE.txt"
    assert dl.fetch_gated(REPO, tmp_path, False, False) is False and not source.exists()
    assert dl.fetch_gated(REPO, tmp_path, True, False)
    assert source.read_text().strip() == dl.MIRRORS[REPO]
    assert dl.fetch_gated(REPO, tmp_path, True, False)  # second run: nothing downloaded, label unchanged
    assert source.read_text().strip() == dl.MIRRORS[REPO] and len(hub["downloads"]) == 1
    hub["access"] = True
    assert dl.fetch_gated(REPO, tmp_path, False, False)
    assert source.read_text().strip() == REPO and hub["downloads"][-1] == (REPO, True)
