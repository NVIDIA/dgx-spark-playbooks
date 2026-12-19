//
// SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
import assert from "node:assert/strict";
import { test } from "node:test";
import { StructuredOutputParser } from "@langchain/classic/output_parsers";
import { OutputParserException } from "@langchain/core/output_parsers";
import { z } from "zod";
import { parseTripleResponse } from "../lib/parse-triple-response.ts";

const parser = StructuredOutputParser.fromZodSchema(z.array(z.object({
  subject: z.string(),
  confidence: z.number().min(0).max(1),
  metadata: z.object({ context: z.string() }),
})));
const triples = [{
  subject: "Docker Compose",
  confidence: 0.95,
  metadata: { context: "Stop services:\n```bash\ndocker compose down\n```" },
}];
const json = JSON.stringify(triples, null, 2);
const fenced = ["```json", json, "```"].join("\n");

test("extracts fenced JSON without losing the code block in its context", async () => {
  assert.deepEqual(await parseTripleResponse(fenced, parser), triples);
  assert.deepEqual(await parseTripleResponse("Results:\n" + fenced + "\nDone.", parser), triples);
});

test("keeps code examples inside unfenced JSON arrays", async () => {
  assert.deepEqual(await parseTripleResponse(json, parser), triples);
  const example = [{ ...triples[0], metadata: { context: "Example: ```json[]```" } }];
  assert.deepEqual(await parseTripleResponse(JSON.stringify(example), parser), example);
});

test("preserves the parser's other formats and reports invalid responses", async () => {
  assert.deepEqual(await parseTripleResponse("[Result] ```json[]```", parser), []);
  const invalid = fenced.replace("0.95", "2");
  for (const text of [invalid, fenced.replace("]", "")]) {
    await assert.rejects(parseTripleResponse(text, parser), error =>
      error instanceof OutputParserException && error.llmOutput === text
    );
  }
});
