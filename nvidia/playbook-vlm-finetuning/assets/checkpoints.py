#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import json
from pathlib import Path


def has_complete_weights(checkpoint):
    for filename in ("model.safetensors", "pytorch_model.bin"):
        if (checkpoint / filename).is_file():
            return True
        index = checkpoint / f"{filename}.index.json"
        if not index.is_file():
            continue
        try:
            weight_map = json.loads(index.read_text())["weight_map"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if isinstance(weight_map, dict) and weight_map and all(
            isinstance(shard, str) and (checkpoint / shard).is_file()
            for shard in weight_map.values()
        ):
            return True
    return False


def _has_trainer_state(checkpoint):
    try:
        state = json.loads((checkpoint / "trainer_state.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(state, dict) and isinstance(state.get("global_step"), int)


def get_complete_checkpoint(output_dir, *, for_resume=False):
    checkpoints = (
        path for path in Path(output_dir).glob("checkpoint-*")
        if path.name.removeprefix("checkpoint-").isdigit()
        and (path / "config.json").is_file()
        and has_complete_weights(path)
        and not (path / "adapter_config.json").exists()
        and (not for_resume or _has_trainer_state(path))
    )
    latest = max(checkpoints, key=lambda path: int(path.name.removeprefix("checkpoint-")), default=None)
    return str(latest) if latest is not None else None
