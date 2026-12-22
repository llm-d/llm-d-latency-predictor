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
from unittest.mock import Mock

from tests import test_dual_server_client as client


def test_wait_requires_both_served_targets_to_change(monkeypatch):
    # The trainer has published both files. The first reload is a no-op,
    # the next updates only TTFT, and the last picks up TPOT too.
    def versions(timestamp):
        return {"models": {name: {"exists": True, "last_modified": timestamp} for name in ("ttft", "tpot")}}

    def prediction(ttft, tpot):
        return {"predictions": [{"ttft_ms": ttft, "tpot_ms": tpot}]}

    def response(data):
        return Mock(status_code=200, json=lambda: data)

    before, after = response(versions("old")), response(versions("new"))
    get = Mock(side_effect=[before, after, after, after])
    ready = {"loaded": True, "is_ready": True}
    post = Mock(
        side_effect=[
            response(prediction(20, 20)),
            Mock(status_code=202),
            response(dict(ready, synced=False)),
            response(prediction(20, 20)),
            response(dict(ready, synced=True)),
            response(prediction(80, 20)),
            response(dict(ready, synced=False)),
            response(prediction(80, 80)),
        ]
    )
    monkeypatch.setattr(client.requests, "get", get)
    monkeypatch.setattr(client.requests, "post", post)
    monkeypatch.setattr(client.time, "sleep", lambda _: None)
    client._train_and_reload([{"input_token_length": 100, "actual_ttft_ms": 80, "actual_tpot_ms": 80}])
    assert sum(call.args[0].endswith("/reload") for call in post.call_args_list) == 3
