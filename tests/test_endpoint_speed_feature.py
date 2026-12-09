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
"""Tests for LATENCY_ENABLE_ENDPOINT_SPEED_FEATURE (endpoint_decode_tokens_per_sec).

The pool in these tests has two endpoints under identical load whose TPOT differs
only because one decodes twice as fast. Without the feature the model cannot tell
them apart; with it, it can.
"""

import os
import tempfile

# The prediction server creates its model directories at import time; point them
# at a temp dir so the import works without /local_models.
_MODEL_DIR = tempfile.mkdtemp(prefix="lp-speed-test-")
for _var, _name in [
    ("LOCAL_TTFT_MODEL_PATH", "ttft.joblib"),
    ("LOCAL_TPOT_MODEL_PATH", "tpot.joblib"),
    ("LOCAL_TTFT_SCALER_PATH", "ttft_scaler.joblib"),
    ("LOCAL_TPOT_SCALER_PATH", "tpot_scaler.joblib"),
    ("LOCAL_TTFT_GATED_MODEL_PATH", "ttft_gated.joblib"),
    ("LOCAL_TPOT_GATED_MODEL_PATH", "tpot_gated.joblib"),
]:
    os.environ.setdefault(_var, os.path.join(_MODEL_DIR, _name))

from datetime import UTC, datetime  # noqa: E402

import pytest  # noqa: E402

import prediction.prediction_server as ps  # noqa: E402
import training.training_server as ts  # noqa: E402
from common.types import ModelType, ObjectiveType  # noqa: E402
from training.training_server import LatencyPredictor, TrainingEntry  # noqa: E402

SLOW_TOK_S = 50.0  # e.g. a bf16 endpoint
FAST_TOK_S = 100.0  # e.g. a quantized endpoint serving the same model


def _sample(i: int, speed: float) -> dict:
    running = 1 + i % 4
    return TrainingEntry(
        kv_cache_percentage=0.2 + (i % 5) * 0.1,
        input_token_length=200 + (i % 7) * 50,
        num_request_waiting=0,
        num_request_running=running,
        actual_ttft_ms=50.0,
        # TPOT is set by the endpoint's speed plus a small load term
        actual_tpot_ms=1000.0 / speed + running * 0.5,
        num_tokens_generated=10,
        prefix_cache_score=0.0,
        endpoint_decode_tokens_per_sec=speed,
        timestamp=datetime.now(UTC),
    ).model_dump()


def _features(speed: float | None) -> dict:
    f = {
        "kv_cache_percentage": 0.3,
        "input_token_length": 300,
        "num_request_waiting": 0,
        "num_request_running": 2,
        "num_tokens_generated": 10,
        "prefix_cache_score": 0.0,
        "pod_type": "",
    }
    if speed is not None:
        f["endpoint_decode_tokens_per_sec"] = speed
    return f


@pytest.fixture()
def settings_for(tmp_path, monkeypatch):
    """Return a function that pins both servers' settings with the flag on or off."""

    def apply(enabled: bool):
        for mod in (ts, ps):
            monkeypatch.setattr(mod.settings, "ENABLE_ENDPOINT_SPEED_FEATURE", enabled)
            monkeypatch.setattr(mod.settings, "OBJECTIVE_TYPE", ObjectiveType.MEAN)
            monkeypatch.setattr(mod.settings, "ENSEMBLE_MODE", False)
        monkeypatch.setattr(ts.settings, "MODEL_TYPE", ModelType.XGBOOST)
        monkeypatch.setattr(ps.settings, "MODEL_TYPE", ModelType.XGBOOST)
        for attr in ["TTFT_MODEL_PATH", "TPOT_MODEL_PATH", "TTFT_SCALER_PATH", "TPOT_SCALER_PATH"]:
            monkeypatch.setattr(ts.settings, attr, str(tmp_path / f"{attr}.joblib"))
        for attr in ["TTFT_GATED_MODEL_PATH", "TPOT_GATED_MODEL_PATH"]:
            monkeypatch.setattr(ts.settings, attr, str(tmp_path / f"{attr}.joblib"))
        monkeypatch.setattr(ts.settings, "MIN_SAMPLES_FOR_RETRAIN", 20)
        monkeypatch.setattr(ts.settings, "MIN_SAMPLES_FOR_ENSEMBLE_SPLIT", 5)

    return apply


def _trained_predictor() -> LatencyPredictor:
    predictor = LatencyPredictor(model_type=ModelType.XGBOOST)
    predictor.objective_type = ObjectiveType.MEAN
    for i in range(120):
        for speed in (SLOW_TOK_S, FAST_TOK_S):
            s = _sample(i, speed)
            predictor.tpot_data_buckets[predictor._get_bucket_key(s)].append(s)
            predictor.ttft_data_buckets[predictor._get_bucket_key(s)].append(s)
    predictor.train()
    assert predictor.tpot_model is not None
    return predictor


def _tpot(predictor: LatencyPredictor, speed: float | None) -> float:
    _, tpot, _, _ = predictor.predict(_features(speed))
    return float(tpot)


def test_flag_off_column_is_not_a_feature(settings_for):
    settings_for(False)
    predictor = LatencyPredictor(model_type=ModelType.XGBOOST)
    df = ts.pd.DataFrame([{**_features(SLOW_TOK_S)}])
    cols = predictor._prepare_features_with_interaction(df, "tpot").columns
    assert "endpoint_decode_tokens_per_sec" not in cols


def test_flag_on_column_is_a_tpot_feature_only(settings_for):
    settings_for(True)
    predictor = LatencyPredictor(model_type=ModelType.XGBOOST)
    tpot_cols = predictor._prepare_features_with_interaction(ts.pd.DataFrame([_features(None)]), "tpot").columns
    ttft_cols = predictor._prepare_features_with_interaction(ts.pd.DataFrame([_features(None)]), "ttft").columns
    assert "endpoint_decode_tokens_per_sec" in tpot_cols
    assert "endpoint_decode_tokens_per_sec" not in ttft_cols


def test_flag_off_cannot_separate_endpoints(settings_for):
    settings_for(False)
    predictor = _trained_predictor()
    slow, fast = _tpot(predictor, SLOW_TOK_S), _tpot(predictor, FAST_TOK_S)
    assert slow == pytest.approx(fast)


def test_flag_on_separates_endpoints(settings_for):
    settings_for(True)
    predictor = _trained_predictor()
    slow, fast = _tpot(predictor, SLOW_TOK_S), _tpot(predictor, FAST_TOK_S)
    # True TPOT at running=2: 21 ms (slow) vs 11 ms (fast)
    assert slow == pytest.approx(21.0, rel=0.15)
    assert fast == pytest.approx(11.0, rel=0.15)


def test_flag_on_missing_speed_still_predicts(settings_for):
    settings_for(True)
    predictor = _trained_predictor()
    assert _tpot(predictor, None) > 0


def test_flag_on_ensemble_trains(settings_for, monkeypatch):
    settings_for(True)
    monkeypatch.setattr(ts.settings, "ENSEMBLE_MODE", True)
    predictor = LatencyPredictor(model_type=ModelType.XGBOOST)
    for i in range(60):
        for speed in (SLOW_TOK_S, FAST_TOK_S):
            s = _sample(i, speed)
            s["num_request_waiting"] = i % 2
            predictor.tpot_data_buckets[predictor._get_bucket_key(s)].append(s)
            predictor.ttft_data_buckets[predictor._get_bucket_key(s)].append(s)
    predictor.train()
    assert predictor.ensemble_active is True


@pytest.mark.parametrize("enabled", [False, True])
def test_prediction_server_paths_agree(settings_for, enabled):
    """/predict, /predict/bulk and /predict/bulk/strict give the same TPOT for the same request."""
    settings_for(enabled)
    trained = _trained_predictor()

    server = ps.LightweightPredictor()
    server.ttft_model, server.tpot_model = trained.ttft_model, trained.tpot_model
    server.ensemble_active = False

    for speed in (SLOW_TOK_S, FAST_TOK_S, None):
        feats = _features(speed)
        _, single = server.predict(dict(feats))
        _, batch = server.predict_batch([dict(feats)])
        _, fast = server.predict_batch_fast([ps.PredictionRequest(**feats)])
        assert float(single) == pytest.approx(float(batch[0]))
        assert float(single) == pytest.approx(float(fast[0]))
        assert float(single) == pytest.approx(_tpot(trained, speed))

    _, slow = server.predict(_features(SLOW_TOK_S))
    _, fast = server.predict(_features(FAST_TOK_S))
    if enabled:
        assert float(slow) > 1.5 * float(fast)
    else:
        assert float(slow) == pytest.approx(float(fast))
