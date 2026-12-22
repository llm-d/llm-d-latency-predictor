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

import io
import json
import tarfile

import training.training_server as ts
from common.protocol import latency_pb2 as pb
from common.types import ModelType


class FeatureRegressor:
    def __init__(self):
        self.frames = []

    def predict(self, frame):
        self.frames.append(frame.copy())
        return frame["prefill_tokens_in_flight"].to_numpy() + frame["decode_tokens_in_flight"].to_numpy()


def test_export_metadata_uses_shared_protocol(tmp_path, monkeypatch):
    predictor = ts.LatencyPredictor(ModelType.XGBOOST)
    predictor.ttft_model = predictor.tpot_model = FeatureRegressor()
    monkeypatch.setattr(ts, "predictor", predictor)
    monkeypatch.setattr(ts, "_get_model_paths", lambda: {})
    response = ts.export_models()

    async def read():
        return b"".join([chunk async for chunk in response.body_iterator])

    import asyncio

    with tarfile.open(fileobj=io.BytesIO(asyncio.run(read())), mode="r:gz") as archive:
        metadata = json.load(archive.extractfile("metadata.json"))
    assert metadata["model_type"] == "xgboost"
    assert metadata["ttft_samples"] == 0
    assert metadata["tpot_samples"] == 0
    from common.protocol.json_codec import from_dict, to_dict

    assert to_dict(from_dict(metadata, pb.ModelExportMetadata())) == metadata
