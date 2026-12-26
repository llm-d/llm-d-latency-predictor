import importlib
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler

from common.types import ModelType, QueueGatedModel

PATH_ENV = {
    f"LOCAL_{kind}_{suffix}_PATH": f"{kind.lower()}_{suffix.lower()}.joblib"
    for kind in ("TTFT", "TPOT")
    for suffix in ("MODEL", "SCALER", "GATED_MODEL")
}
BASE = {"kv_cache_percentage": 0.35, "input_token_length": 256, "num_request_waiting": 0, "num_request_running": 2}
BASE = BASE | {"num_tokens_generated": 64, "prefix_cache_score": 0.25}
BASE = BASE | {"encoder_matched_size": 0, "encoder_input_size": 0, "pod_type": ""}
TIF_KEYS = ("prefill_tokens_in_flight", "decode_tokens_in_flight")
FEATURE_KEYS = (*BASE, *TIF_KEYS)
PAYLOAD_FIELDS = (*TIF_KEYS, "encoder_matched_size", "encoder_input_size", "pod_type")
TTFT_W = dict(zip(TIF_KEYS, (0.002, 0.0007), strict=True)) | {"encoder_matched_size": 0.3, "encoder_input_size": 0.1}
TTFT_W = TTFT_W | {"pod_type_prefill": 0.4, "pod_type_decode": 0.7}
TPOT_W = dict(zip(TIF_KEYS, (0.0003, 0.0005), strict=True)) | {"num_tokens_generated": 0.004}
TPOT_W = TPOT_W | {"pod_type_prefill": 0.4, "pod_type_decode": 0.2}
WEIGHTS = {"ttft": (100.0, TTFT_W), "tpot": (5.0, TPOT_W)}
TIF_CASES = [(0, 0), (120, 0), (0, 30), (120, 30)]
CASES = [(*case, 0, 0, "") for case in TIF_CASES] + [(60, 15, 8, 12, "prefill"), (30, 20, 4, 6, "decode")]


def _payload(prefill=0, decode=0, enc_matched=0, enc_input=0, pod=""):
    return BASE | dict(zip(PAYLOAD_FIELDS, (prefill, decode, enc_matched, enc_input, pod), strict=True))


@pytest.fixture
def loader(monkeypatch):
    env_before = dict(os.environ)
    env_before.pop("PYTEST_CURRENT_TEST", None)
    original_module = sys.modules.get("prediction.prediction_server")
    parent = importlib.import_module("prediction")
    parent_before = parent.__dict__.get("prediction_server")
    monkeypatch.setitem(sys.modules, "prediction.prediction_server", original_module)
    monkeypatch.setitem(parent.__dict__, "prediction_server", parent_before)
    loaded = []

    def load(enable_tif=True, enable_encoder=True):
        tmp = tempfile.TemporaryDirectory(prefix="lp116-models-")
        loaded.append((tmp, None))
        env = {key: str(Path(tmp.name) / filename) for key, filename in PATH_ENV.items()}
        env |= {
            "LATENCY_MODEL_TYPE": "bayesian_ridge",
            "LATENCY_ENSEMBLE_MODE": "true",
            "LATENCY_ENABLE_TOKEN_IN_FLIGHT_FEATURES": str(enable_tif).lower(),
            "LATENCY_ENABLE_ENCODER_FEATURES": str(enable_encoder).lower(),
        }
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        sys.modules.pop("prediction.prediction_server", None)
        module = importlib.import_module("prediction.prediction_server")
        loaded[-1] = (tmp, module)
        return module

    yield load
    for tmp, module in loaded:
        if module is not None and (http := getattr(module.model_syncer, "_http", None)) is not None:
            http.close()
        tmp.cleanup()
        assert not Path(tmp.name).exists()
    monkeypatch.undo()
    assert {key: value for key, value in os.environ.items() if key != "PYTEST_CURRENT_TEST"} == env_before
    assert sys.modules.get("prediction.prediction_server") is original_module
    assert parent.__dict__.get("prediction_server") is parent_before


def _fit_pair(predictor, rows, regime=None):
    models, scalers = {}, {}
    for model_type, (base, weights) in WEIGHTS.items():
        frame = pd.DataFrame(rows)
        prep = predictor._prepare_features_with_interaction if not regime else predictor._prepare_features_for_ensemble
        frame = prep(frame, model_type) if not regime else prep(frame, model_type, regime)
        if model_type == "ttft":
            frame = frame.drop(columns=["prefill_score_bucket"], errors="ignore")
        design = pd.get_dummies(frame, columns=["pod_type_cat"], prefix="pod_type", drop_first=False)
        target = pd.Series(base, index=design.index) + sum(w * design.get(c, 0) for c, w in weights.items())
        scalers[model_type] = scaler = StandardScaler().fit(design)
        models[model_type] = BayesianRidge().fit(scaler.transform(design), target.to_numpy())
    return models["ttft"], models["tpot"], scalers["ttft"], scalers["tpot"]


def _build_predictor(server, ensemble):
    predictor = server.LightweightPredictor()
    predictor.model_type = ModelType.BAYESIAN_RIDGE
    rows = [
        _payload(50 * (i % 3), 10 * ((i // 2) % 3), 4 * (i % 3), 6 + i % 5, ("", "prefill", "decode")[i % 3])
        | {"kv_cache_percentage": 0.1 + 0.03 * i, "input_token_length": 80 + 7 * i}
        | {"num_request_waiting": 3 * (i % 2), "num_request_running": 1 + i % 4}
        | {"num_tokens_generated": 20 + 3 * i, "prefix_cache_score": 0.05 * (i % 5)}
        for i in range(24)
    ]
    predictor.ttft_model, predictor.tpot_model, predictor.ttft_scaler, predictor.tpot_scaler = _fit_pair(
        predictor, rows
    )
    predictor.ensemble_active = ensemble
    if ensemble:
        nq, q = _fit_pair(predictor, rows, "noqueue"), _fit_pair(predictor, rows, "queued")
        predictor.ttft_gated = QueueGatedModel(nq[0], q[0], nq[2], q[2])
        predictor.tpot_gated = QueueGatedModel(nq[1], q[1], nq[3], q[3])
    return predictor


def _oracle(predictor, payload):
    raw = {key: payload.get(key, 0) for key in FEATURE_KEYS} | {"pod_type": payload.get("pod_type") or ""}
    regime = ("noqueue" if raw["num_request_waiting"] == 0 else "queued") if predictor.ensemble_active else None
    frames, models, scalers = [], [], []
    for kind in ("ttft", "tpot"):
        source = predictor if not regime else getattr(predictor, f"{kind}_gated")
        key = kind if not regime else regime
        prep = predictor._prepare_features_with_interaction if not regime else predictor._prepare_features_for_ensemble
        frames.append(prep(pd.DataFrame([raw]), kind) if not regime else prep(pd.DataFrame([raw]), kind, regime))
        models.append(getattr(source, f"{key}_model"))
        scalers.append(getattr(source, f"{key}_scaler"))
    ttft, tpot = predictor._predict_with_models(*frames, *models, *scalers)
    return max(0.0, float(ttft[0])), max(0.0, float(tpot[0]))


def _predict_all(client, payload, expected_status=200):
    responses = [
        client.post("/predict", json=payload),
        client.post("/predict/bulk", json={"requests": [payload]}),
        client.post("/predict/bulk/strict", json={"requests": [payload]}),
    ]
    assert [response.status_code for response in responses] == [expected_status] * 3
    if expected_status != 200:
        return []
    return [responses[0].json(), responses[1].json()["predictions"][0], responses[2].json()["predictions"][0]]


@pytest.mark.parametrize("ensemble", [False, True], ids=["standard", "ensemble"])
def test_prediction_contract(loader, monkeypatch, ensemble):
    server = loader()
    predictor = _build_predictor(server, ensemble)
    monkeypatch.setattr(server, "predictor", predictor)
    client = TestClient(server.app)
    outputs = []
    for case in CASES:
        payload = _payload(*case)
        expected = _oracle(predictor, payload)
        for body in _predict_all(client, payload):
            assert (body["ttft_ms"], body["tpot_ms"]) == pytest.approx(expected, rel=1e-9, abs=1e-9)
        outputs.append((round(expected[0], 6), round(expected[1], 6)))
    assert len(set(outputs)) == len(CASES)
    requests = [{**_payload(*case), "num_request_waiting": 3 * (i % 2)} for i, case in enumerate(CASES)]
    expected = [_oracle(predictor, request) for request in requests]
    for path in ("/predict/bulk", "/predict/bulk/strict"):
        response = client.post(path, json={"requests": requests})
        assert response.status_code == 200
        for body, oracle in zip(response.json()["predictions"], expected, strict=True):
            assert (body["ttft_ms"], body["tpot_ms"]) == pytest.approx(oracle, rel=1e-9, abs=1e-9)
    for request, oracle in zip(requests, expected, strict=True):
        for body in _predict_all(client, request):
            assert (body["ttft_ms"], body["tpot_ms"]) == pytest.approx(oracle, rel=1e-9, abs=1e-9)
    omitted, explicit = dict(BASE), _payload()
    oracle = _oracle(predictor, explicit)
    for o_body, e_body in zip(_predict_all(client, omitted), _predict_all(client, explicit), strict=True):
        assert (o_body["ttft_ms"], o_body["tpot_ms"]) == pytest.approx(oracle, rel=1e-9, abs=1e-9)
        assert (o_body["ttft_ms"], o_body["tpot_ms"]) == (e_body["ttft_ms"], e_body["tpot_ms"])
    assert predictor.predict(omitted) == pytest.approx(predictor.predict(explicit), rel=1e-12, abs=1e-12)
    batch_pairs = [predictor.predict_batch([request]) for request in (omitted, explicit)]
    assert (batch_pairs[0][0][0], batch_pairs[0][1][0]) == pytest.approx(
        (batch_pairs[1][0][0], batch_pairs[1][1][0]), rel=1e-12, abs=1e-12
    )
    for field in TIF_KEYS:
        for bad_value in (None, -1):
            _predict_all(client, {**explicit, field: bad_value}, 422)


def test_flag_combinations(loader, monkeypatch):
    configs = (
        (False, True, _payload(0, 0, 4, 6, "prefill"), _payload(900, 120, 4, 6, "prefill")),
        (True, False, _payload(120, 30, 4, 6, "prefill"), _payload(0, 0, 8, 12, "prefill")),
    )
    for enable_tif, enable_encoder, first, second in configs:
        server = loader(enable_tif=enable_tif, enable_encoder=enable_encoder)
        predictor = _build_predictor(server, False)
        monkeypatch.setattr(server, "predictor", predictor)
        client = TestClient(server.app)
        expected = [_oracle(predictor, first), _oracle(predictor, second)]
        assert (expected[0] == pytest.approx(expected[1], rel=1e-12, abs=1e-12)) is (not enable_tif)
        for request, oracle in zip((first, second), expected, strict=True):
            for body in _predict_all(client, request):
                assert (body["ttft_ms"], body["tpot_ms"]) == pytest.approx(oracle, rel=1e-9, abs=1e-9)
