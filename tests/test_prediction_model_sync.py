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
import os
import tempfile

import joblib
import pytest

# prediction_server builds a ModelSyncer at import time, which creates the parent
# directories of the LOCAL_* paths. Point them somewhere writable before importing.
_import_dir = tempfile.mkdtemp(prefix="prediction-model-sync-")
for _env, _file in (
    ("LOCAL_TTFT_MODEL_PATH", "ttft.joblib"),
    ("LOCAL_TPOT_MODEL_PATH", "tpot.joblib"),
    ("LOCAL_TTFT_SCALER_PATH", "ttft_scaler.joblib"),
    ("LOCAL_TPOT_SCALER_PATH", "tpot_scaler.joblib"),
    ("LOCAL_TTFT_GATED_MODEL_PATH", "ttft_gated.joblib"),
    ("LOCAL_TPOT_GATED_MODEL_PATH", "tpot_gated.joblib"),
):
    os.environ.setdefault(_env, os.path.join(_import_dir, _file))

import prediction.prediction_server as ps  # noqa: E402
from common.types import ModelType, QueueGatedModel  # noqa: E402


class _NotFound:
    status_code = 404


class _AlwaysNotFoundSession:
    """Stands in for a training server that has no file for any requested model."""

    def __init__(self):
        self.urls = []

    def get(self, url, **kwargs):
        self.urls.append(url)
        return _NotFound()

    def close(self):
        pass


@pytest.fixture()
def local_models(tmp_path, monkeypatch):
    monkeypatch.setattr(ps.settings, "MODEL_TYPE", ModelType.XGBOOST)
    monkeypatch.setattr(ps.settings, "ENSEMBLE_MODE", True)
    paths = {
        "LOCAL_TTFT_MODEL_PATH": tmp_path / "ttft.joblib",
        "LOCAL_TPOT_MODEL_PATH": tmp_path / "tpot.joblib",
        "LOCAL_TTFT_SCALER_PATH": tmp_path / "ttft_scaler.joblib",
        "LOCAL_TPOT_SCALER_PATH": tmp_path / "tpot_scaler.joblib",
        "LOCAL_TTFT_GATED_MODEL_PATH": tmp_path / "ttft_gated.joblib",
        "LOCAL_TPOT_GATED_MODEL_PATH": tmp_path / "tpot_gated.joblib",
    }
    for attr, path in paths.items():
        monkeypatch.setattr(ps.settings, attr, str(path))

    # Placeholder model objects: load_models() only needs truthy, loadable artifacts.
    joblib.dump({"model": "ttft"}, paths["LOCAL_TTFT_MODEL_PATH"])
    joblib.dump({"model": "tpot"}, paths["LOCAL_TPOT_MODEL_PATH"])
    for key in ("LOCAL_TTFT_GATED_MODEL_PATH", "LOCAL_TPOT_GATED_MODEL_PATH"):
        joblib.dump(QueueGatedModel(noqueue_model={"m": 0}, queued_model={"m": 1}), paths[key])
    return paths


def test_sync_drops_gated_models_the_training_server_removed(local_models):
    predictor = ps.LightweightPredictor()
    predictor.model_type = ModelType.XGBOOST
    assert predictor.load_models() is True
    assert predictor.ensemble_active is True

    syncer = ps.ModelSyncer()
    syncer._http = _AlwaysNotFoundSession()
    assert syncer.sync_models() is True

    # Gated copies are removed; base models are kept even though the server 404s for them,
    # so a training server restart never takes a prediction server out of service.
    assert not local_models["LOCAL_TTFT_GATED_MODEL_PATH"].exists()
    assert not local_models["LOCAL_TPOT_GATED_MODEL_PATH"].exists()
    assert local_models["LOCAL_TTFT_MODEL_PATH"].exists()
    assert local_models["LOCAL_TPOT_MODEL_PATH"].exists()

    assert predictor.load_models() is True
    assert predictor.ensemble_active is False
    assert predictor.ttft_gated is None
    assert predictor.tpot_gated is None


def test_sync_without_local_gated_models_reports_no_update(local_models):
    os.remove(local_models["LOCAL_TTFT_GATED_MODEL_PATH"])
    os.remove(local_models["LOCAL_TPOT_GATED_MODEL_PATH"])

    syncer = ps.ModelSyncer()
    syncer._http = _AlwaysNotFoundSession()
    assert syncer.sync_models() is False
