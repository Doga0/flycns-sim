from pathlib import Path

import pytest

from malecns_sim.bridge.store import stage_output


def test_completed_artifact_survives_publication_error(tmp_path, monkeypatch):
    def denied(*_args):
        raise PermissionError("simulated directory lock")

    monkeypatch.setattr(Path, "rename", denied)
    output = tmp_path / "result"
    with pytest.raises(PermissionError, match="completed artifacts retained"):
        with stage_output(output) as stage:
            (stage / "report.json").write_text("completed experiment")
    assert not output.exists()
    assert (stage / "report.json").read_text() == "completed experiment"


def test_transient_lock_retries_without_overwriting(tmp_path, monkeypatch):
    original = Path.rename
    attempts = []

    def locked_once(source, target):
        attempts.append(target)
        if len(attempts) == 1:
            raise PermissionError("transient lock")
        return original(source, target)

    monkeypatch.setattr(Path, "rename", locked_once)
    output = tmp_path / "result"
    with stage_output(output) as stage:
        (stage / "report.json").write_text("completed experiment")
    assert len(attempts) == 2
    assert (output / "report.json").read_text() == "completed experiment"
    with pytest.raises(FileExistsError):
        with stage_output(output):
            pass
