# Copyright 2026 The llm-d Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = {
    "LOCAL_TTFT_MODEL_PATH": "ttft.joblib",
    "LOCAL_TPOT_MODEL_PATH": "tpot.joblib",
    "LOCAL_TTFT_SCALER_PATH": "ttft_scaler.joblib",
    "LOCAL_TPOT_SCALER_PATH": "tpot_scaler.joblib",
    "LOCAL_TTFT_GATED_MODEL_PATH": "ttft_gated.joblib",
    "LOCAL_TPOT_GATED_MODEL_PATH": "tpot_gated.joblib",
}


def _model_paths(model_dir: Path) -> dict[str, str]:
    return {name: str(model_dir / filename) for name, filename in MODEL_FILES.items()}


@pytest.fixture()
def server(monkeypatch):
    """The prediction_server module, with a training server that refuses connections at once."""
    import prediction.prediction_server as ps

    monkeypatch.setattr(ps.settings, "TRAINING_SERVER_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(ps.settings, "DOWNLOAD_RETRIES", 0)
    return ps


def test_import_does_not_create_model_directory(tmp_path):
    model_dir = tmp_path / "local_models"

    # A fresh interpreter, because another test may have imported the module already.
    result = subprocess.run(
        [sys.executable, "-c", "import prediction.prediction_server"],
        cwd=REPO_ROOT,
        env={**os.environ, **_model_paths(model_dir)},
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert not model_dir.exists()


def test_startup_creates_configured_model_directory(server, tmp_path, monkeypatch):
    model_dir = tmp_path / "local_models"
    for name, path in _model_paths(model_dir).items():
        monkeypatch.setattr(server.settings, name, path)

    with TestClient(server.app) as client:
        assert model_dir.is_dir()
        response = client.post("/reload")

    assert response.status_code == 200, response.text
    assert response.json()["synced"] is False


def test_startup_fails_when_model_directory_cannot_be_created(server, tmp_path, monkeypatch):
    # A regular file as the parent blocks makedirs for every user, root included.
    blocker = tmp_path / "file"
    blocker.touch()
    for name, path in _model_paths(blocker / "local_models").items():
        monkeypatch.setattr(server.settings, name, path)

    with pytest.raises(NotADirectoryError), TestClient(server.app):
        pass


@pytest.mark.parametrize("workers", ["1", "8"])
def test_image_command_exits_when_model_directory_cannot_be_created(tmp_path, workers):
    blocker = tmp_path / "file"
    blocker.touch()
    dockerfile = (REPO_ROOT / "prediction" / "Dockerfile").read_text()
    command = json.loads(dockerfile.rpartition("\nCMD ")[2])

    # Restarting the failed workers forever would run into the timeout.
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env={
            **os.environ,
            **_model_paths(blocker / "local_models"),
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
            "UVICORN_WORKERS": workers,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "NotADirectoryError" in result.stderr
