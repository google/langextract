# Copyright 2025 Google LLC.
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

"""Tests for token usage tracking across providers and AnnotatedDocument."""

from __future__ import annotations

import types as py_types
from typing import Iterator, Sequence
from unittest import mock

from absl.testing import absltest
import requests

from langextract import data_lib
import langextract as lx
from langextract.core import base_model
from langextract.core import data
from langextract.core import types as core_types
from langextract.providers import gemini
from langextract.providers import ollama
from langextract.providers import openai


class _FakeUsageModel(base_model.BaseLanguageModel):
  """Test model returning fixed output and per-call TokenUsage."""

  def __init__(self, response: str, per_call_usage: core_types.TokenUsage):
    super().__init__()
    self.response = response
    self.per_call_usage = per_call_usage

  def infer(
      self, batch_prompts: Sequence[str], **kwargs
  ) -> Iterator[Sequence[core_types.ScoredOutput]]:
    for _ in batch_prompts:
      yield [
          core_types.ScoredOutput(
              score=1.0, output=self.response, usage=self.per_call_usage
          )
      ]


class TokenUsageTest(absltest.TestCase):
  """Unit tests for TokenUsage extraction and aggregation."""

  def test_token_usage_addition_and_data_lib_roundtrip(self):
    u1 = core_types.TokenUsage(
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        cached_tokens=2,
        api_calls=1,
    )
    u2 = core_types.TokenUsage(
        input_tokens=20,
        output_tokens=8,
        total_tokens=28,
        cached_tokens=0,
        api_calls=1,
    )
    combined = u1 + u2
    self.assertEqual(combined.input_tokens, 30)
    self.assertEqual(combined.output_tokens, 13)
    self.assertEqual(combined.total_tokens, 43)
    self.assertEqual(combined.cached_tokens, 2)
    self.assertEqual(combined.api_calls, 2)

    doc_no_usage = data.AnnotatedDocument(document_id="d0", text="hi")
    self.assertNotIn("usage", data_lib.annotated_document_to_dict(doc_no_usage))

    doc = data.AnnotatedDocument(document_id="d1", text="hi", usage=combined)
    serialized = data_lib.annotated_document_to_dict(doc)
    self.assertEqual(serialized["usage"]["total_tokens"], 43)
    restored = data_lib.dict_to_annotated_document(serialized)
    self.assertEqual(restored.usage, combined)

  def test_extract_aggregates_usage_across_passes(self):
    per_call = core_types.TokenUsage(
        input_tokens=12,
        output_tokens=4,
        total_tokens=16,
        cached_tokens=3,
        api_calls=1,
    )
    model = _FakeUsageModel('{"extractions": [{"entity": "Alpha"}]}', per_call)
    examples = [
        data.ExampleData(
            text="Alpha.",
            extractions=[
                data.Extraction(
                    extraction_class="entity", extraction_text="Alpha"
                )
            ],
        )
    ]
    res = lx.extract(
        text_or_documents="Alpha first sentence. Alpha second sentence.",
        prompt_description="Extract entities.",
        examples=examples,
        model=model,
        max_char_buffer=25,
        extraction_passes=2,
        show_progress=False,
    )
    # 2 chunks * 2 passes = 4 model calls
    self.assertEqual(
        res.usage,
        core_types.TokenUsage(
            input_tokens=48,
            output_tokens=16,
            total_tokens=64,
            cached_tokens=12,
            api_calls=4,
        ),
    )

  @mock.patch("google.genai.Client", autospec=True)
  def test_gemini_extracts_usage_metadata(self, mock_client_cls):
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.return_value = py_types.SimpleNamespace(
        text='{"extractions": []}',
        candidates=[],
        usage_metadata=py_types.SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=25,
            total_token_count=125,
            cached_content_token_count=40,
        ),
    )
    model = gemini.GeminiLanguageModel(
        model_id="gemini-2.5-flash", api_key="test-key"
    )
    out = list(model.infer(["Prompt"]))[0][0]
    self.assertEqual(
        out.usage,
        core_types.TokenUsage(
            input_tokens=100,
            output_tokens=25,
            total_tokens=125,
            cached_tokens=40,
            api_calls=1,
        ),
    )

    mock_client.models.generate_content.return_value = mock.Mock(
        text='{"extractions": []}'
    )
    out_missing = list(model.infer(["Prompt"]))[0][0]
    self.assertIsNone(out_missing.usage)

  @mock.patch("openai.OpenAI", autospec=True)
  def test_openai_extracts_usage(self, mock_openai_cls):
    mock_client = mock.Mock()
    mock_openai_cls.return_value = mock_client
    mock_client.chat.completions.create.return_value = py_types.SimpleNamespace(
        choices=[
            py_types.SimpleNamespace(
                message=py_types.SimpleNamespace(
                    content='{"extractions": []}', refusal=None
                ),
                finish_reason="stop",
            )
        ],
        usage=py_types.SimpleNamespace(
            prompt_tokens=60,
            completion_tokens=15,
            total_tokens=75,
            prompt_tokens_details=py_types.SimpleNamespace(cached_tokens=10),
        ),
    )
    model = openai.OpenAILanguageModel(model_id="gpt-4o", api_key="test-key")
    out = list(model.infer(["Prompt"]))[0][0]
    self.assertEqual(
        out.usage,
        core_types.TokenUsage(
            input_tokens=60,
            output_tokens=15,
            total_tokens=75,
            cached_tokens=10,
            api_calls=1,
        ),
    )

  @mock.patch.object(requests, "post", autospec=True)
  def test_ollama_extracts_eval_counts(self, mock_post):
    mock_post.return_value = mock.Mock(
        status_code=200,
        json=mock.Mock(
            return_value={
                "response": '{"extractions": []}',
                "prompt_eval_count": 32,
                "eval_count": 18,
            }
        ),
    )
    model = ollama.OllamaLanguageModel(model_id="gemma2:2b")
    out = list(model.infer(["Prompt"]))[0][0]
    self.assertEqual(
        out.usage,
        core_types.TokenUsage(
            input_tokens=32,
            output_tokens=18,
            total_tokens=50,
            cached_tokens=0,
            api_calls=1,
        ),
    )

    mock_post.return_value = mock.Mock(
        status_code=200,
        json=mock.Mock(return_value={"response": '{"extractions": []}'}),
    )
    self.assertIsNone(list(model.infer(["Prompt"]))[0][0].usage)


if __name__ == "__main__":
  absltest.main()
