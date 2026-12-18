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

"""Offline inference with the in-process SGLang Engine (no HTTP server).

Run it inside the SGLang container, where the sglang package is installed.
The Instructions tab (Next steps) has the docker command.
"""

import argparse
import os

import sglang as sgl
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="Generate text with the in-process SGLang Engine")
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL_HANDLE") or "Qwen/Qwen3-8B",
        help="Hugging Face model handle (default: $MODEL_HANDLE, else Qwen/Qwen3-8B)",
    )
    parser.add_argument(
        "--attention-backend",
        default="flashinfer",
        help="Attention backend; flashinfer is the one validated on Blackwell (GB10 and GB300)",
    )
    parser.add_argument(
        "--mem-fraction-static",
        type=float,
        default=0.85,
        help="Fraction of GPU memory for weights and KV cache; lower it on unified memory",
    )
    parser.add_argument(
        "--prompt",
        default="Explain in two sentences what a KV cache does in LLM inference.",
        help="User message to answer",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Output-token limit")
    args = parser.parse_args()

    print(f"Loading {args.model} (attention backend: {args.attention_backend}).", flush=True)
    print("The first run downloads the weights and tunes kernels, which can take several minutes.", flush=True)
    llm = sgl.Engine(
        model_path=args.model,
        attention_backend=args.attention_backend,
        mem_fraction_static=args.mem_fraction_static,
        trust_remote_code=True,
    )
    try:
        # The Engine completes raw text, so format the message with the model's
        # chat template first. enable_thinking=False keeps Qwen3-style reasoning
        # models from spending the token limit on <think> text; templates that
        # do not define it ignore it. A checkpoint without a chat template
        # (plain text generation) gets the prompt as is.
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        if getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": args.prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        else:
            text = args.prompt
        sampling_params = {"temperature": 0.7, "max_new_tokens": args.max_new_tokens}
        output = llm.generate(text, sampling_params)
        print(f"Prompt: {args.prompt}")
        print(f"Output: {output['text']}")
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
