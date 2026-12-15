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

from threading import Lock
from unittest.mock import patch

from transformers import AutoConfig, AutoModel
from transformers.dynamic_module_utils import get_class_from_dynamic_module


NEXAR_PROMPT = (
    "Analyze the dashcam video and return a JSON object. "
    "Set event_type to collision_or_near_miss or no_incident, and identify the scene. "
    "Set caption, rule_violations, intended_action, traffic_density, and visibility to null."
)


_model_load_lock = Lock()


def load_internvl(model_path, **kwargs):
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    with _model_load_lock:
        model_class = get_class_from_dynamic_module(config.auto_map["AutoModel"], model_path)
        original_init = model_class.__init__

        def initialize(self, *args, **init_kwargs):
            original_init(self, *args, **init_kwargs)
            # The published InternVL wrapper skips Transformers 5 model initialization metadata.
            if not hasattr(self, "all_tied_weights_keys"):
                self.post_init()

        with patch.object(model_class, "__init__", initialize):
            return AutoModel.from_pretrained(
                model_path, config=config, trust_remote_code=True, **kwargs
            )
