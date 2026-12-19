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
import { OutputParserException } from "@langchain/core/output_parsers";

interface TripleParser<T> {
  parse(text: string): Promise<T>;
  schema: { parseAsync(value: unknown): Promise<T> };
}

export async function parseTripleResponse<T>(text: string, parser: TripleParser<T>): Promise<T> {
  // Markdown fences occupy their own lines. Newlines inside JSON strings are escaped.
  const block = text.match(/^[ \t]*```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n[ \t]*```[ \t]*\r?$/im);
  try {
    return await parser.schema.parseAsync(JSON.parse(block?.[1] ?? text));
  } catch (error) {
    if (!block && error instanceof SyntaxError) {
      return parser.parse(text);
    }
    throw new OutputParserException(`Failed to parse. Text: "${text}". Error: ${error}`, text);
  }
}
