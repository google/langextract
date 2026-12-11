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

"""Tests for Gemini Batch API functionality."""

import dataclasses
import enum
import io
import json
import logging
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from google import genai
from google.api_core import exceptions

from langextract.core import exceptions as core_exceptions
from langextract.providers import gemini
from langextract.providers import gemini_batch as gb
from langextract.providers import schemas


def create_mock_batch_job(
    state=genai.types.JobState.JOB_STATE_SUCCEEDED,
    gcs_uri=f"gs://bucket/output/file{gb._EXT_JSONL}",
):
  """Create a mock BatchJob for testing."""
  job = mock.create_autospec(genai.types.BatchJob, instance=True)
  job.name = "batches/123"
  job.state = state
  job.dest = mock.create_autospec(
      genai.types.BatchJobDestination, instance=True
  )
  job.dest.gcs_uri = gcs_uri
  return job


def _create_batch_response(idx, text_content):
  """Helper to create a batch output line with response."""
  if not isinstance(text_content, str):
    text_content = json.dumps(text_content, separators=(",", ":"))
  return json.dumps({
      "key": f"{gb._KEY_IDX}{idx}",
      "response": {
          "candidates": [{"content": {"parts": [{"text": text_content}]}}]
      },
  })


def _create_batch_error(idx, code, message):
  """Helper to create a batch output line with error."""
  return json.dumps({
      "key": f"{gb._KEY_IDX}{idx}",
      "error": {"code": code, "message": message},
  })


class TestGeminiBatchAPI(absltest.TestCase):
  """Test Gemini Batch API routing and functionality."""

  def setUp(self):
    super().setUp()
    self.mock_storage_cls = self.enter_context(
        mock.patch.object(gb.storage, "Client", autospec=True)
    )
    self.mock_storage_client = self.mock_storage_cls.return_value
    self.mock_bucket = self.mock_storage_client.bucket.return_value
    self.mock_blob = self.mock_bucket.blob.return_value

  @mock.patch.object(genai, "Client", autospec=True)
  def test_batch_routing_vertex(self, mock_client_cls):
    """Test that batch API is used when enabled and threshold is met (Vertex)."""
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True

    self.mock_storage_client.create_bucket.return_value = self.mock_bucket

    output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
    output_blob.name = "output.jsonl"
    # Mock blob.open context manager
    output_blob.open.return_value.__enter__.return_value = io.StringIO(
        "\n".join([
            _create_batch_response(0, {"ok": 1}),
            _create_batch_response(1, {"ok": 2}),
        ])
    )
    self.mock_bucket.list_blobs.return_value = [output_blob]

    mock_client.batches.create.return_value = create_mock_batch_job()
    mock_client.batches.get.return_value = create_mock_batch_job()

    model = gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project="test-project",
        location=gb._DEFAULT_LOCATION,
        batch={
            "enabled": True,
            "threshold": 2,
            "poll_interval": 1,
            "enable_caching": False,
            "retention_days": None,
        },
    )
    prompts = ["p1", "p2"]
    outs = list(model.infer(prompts))

    self.assertLen(outs, 2)
    self.assertEqual(outs[0][0].output, '{"ok":1}')
    self.assertEqual(outs[1][0].output, '{"ok":2}')

    self.mock_blob.upload_from_filename.assert_called()

    mock_client.batches.create.assert_called()

  @mock.patch.object(genai, "Client", autospec=True)
  def test_realtime_when_disabled(self, mock_client_cls):
    """Test that real-time API is used when batch is disabled."""
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True
    mock_response = mock.create_autospec(
        genai.types.GenerateContentResponse, instance=True
    )
    mock_response.text = '{"ok":1}'
    mock_client.models.generate_content.return_value = mock_response

    model = gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project="p",
        location="l",
        batch={"enabled": False},
    )
    outs = list(model.infer(["hello"]))

    self.assertLen(outs, 1)
    self.assertEqual(outs[0][0].output, '{"ok":1}')
    mock_client.models.generate_content.assert_called()
    mock_client.batches.create.assert_not_called()

  @mock.patch.object(genai, "Client", autospec=True)
  def test_realtime_when_below_threshold(self, mock_client_cls):
    """Test that real-time API is used when prompt count is below threshold."""
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True
    mock_response = mock.create_autospec(
        genai.types.GenerateContentResponse, instance=True
    )
    mock_response.text = '{"ok":1}'
    mock_client.models.generate_content.return_value = mock_response

    model = gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project="p",
        location="l",
        batch={
            "enabled": True,
            "threshold": 10,
            "enable_caching": False,
            "retention_days": None,
        },
    )
    outs = list(model.infer(["hello"]))

    self.assertLen(outs, 1)
    self.assertEqual(outs[0][0].output, '{"ok":1}')
    mock_client.models.generate_content.assert_called()
    mock_client.batches.create.assert_not_called()

  @mock.patch.object(genai, "Client", autospec=True)
  def test_batch_forwards_constructor_generation_params(self, mock_client_cls):
    """Batch requests forward constructor generation settings."""
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True

    output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
    output_blob.name = f"output{gb._EXT_JSONL}"
    output_blob.open.return_value.__enter__.return_value = io.StringIO(
        _create_batch_response(0, {"name": "test"})
    )
    self.mock_bucket.list_blobs.return_value = [output_blob]

    mock_client.batches.create.return_value = create_mock_batch_job()
    mock_client.batches.get.return_value = create_mock_batch_job()

    model = gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project="p",
        location="l",
        max_output_tokens=8192,
        top_p=0.95,
        top_k=40,
        batch={
            "enabled": True,
            "threshold": 1,
            "enable_caching": False,
            "retention_days": None,
        },
    )

    with mock.patch.object(gb, "_submit_file", autospec=True) as mock_submit:
      mock_submit.return_value = create_mock_batch_job()

      outs = list(model.infer(["test prompt"]))

    self.assertLen(outs, 1)
    self.assertEqual(outs[0][0].output, '{"name":"test"}')
    request = mock_submit.call_args.args[2][0]
    self.assertDictEqual(
        {
            "maxOutputTokens": 8192,
            "temperature": 0.0,
            "topK": 40,
            "topP": 0.95,
        },
        request["generationConfig"],
    )

  @mock.patch.object(genai, "Client", autospec=True)
  def test_batch_schema_runtime_generation_params_override_constructor(
      self, mock_client_cls
  ):
    """Batch schema requests prefer runtime generation settings."""
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True

    output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
    output_blob.name = f"output{gb._EXT_JSONL}"
    output_blob.open.return_value.__enter__.return_value = io.StringIO(
        _create_batch_response(0, {"name": "test"})
    )
    self.mock_bucket.list_blobs.return_value = [output_blob]

    mock_client.batches.create.return_value = create_mock_batch_job()
    mock_client.batches.get.return_value = create_mock_batch_job()

    gemini_schema = schemas.gemini.GeminiSchema(
        _schema_dict={
            "type": "object",
            "properties": {"name": {"type": "string"}},
        }
    )

    model = gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project="p",
        location="l",
        gemini_schema=gemini_schema,
        max_output_tokens=8192,
        top_p=0.95,
        top_k=40,
        batch={
            "enabled": True,
            "threshold": 1,
            "enable_caching": False,
            "retention_days": None,
        },
    )

    # Mock _submit_file to verify the request payload contains the schema.
    with mock.patch.object(gb, "_submit_file", autospec=True) as mock_submit:
      mock_submit.return_value = create_mock_batch_job()

      outs = list(
          model.infer(
              ["test prompt"],
              max_output_tokens=4096,
              top_p=0.8,
              top_k=20,
          )
      )

      self.assertLen(outs, 1)
      self.assertEqual(outs[0][0].output, '{"name":"test"}')

      # Verify _submit_file was called with project and location parameters.
      mock_submit.assert_called_with(
          mock_client,
          "gemini-3.5-flash",
          [{
              "contents": [
                  {"role": "user", "parts": [{"text": "test prompt"}]}
              ],
              "generationConfig": {
                  "maxOutputTokens": 4096,
                  "responseMimeType": "application/json",
                  "responseSchema": gemini_schema.schema_dict,
                  "temperature": 0.0,
                  "topK": 20,
                  "topP": 0.8,
              },
          }],
          mock.ANY,  # Display name contains timestamp/random.
          None,  # retention_days
          "p",  # project
          "l",  # location
      )

    self.assertEqual(model.gemini_schema.schema_dict, gemini_schema.schema_dict)

  @mock.patch.object(genai, "Client", autospec=True)
  def test_batch_runtime_none_clears_constructor_generation_params(
      self, mock_client_cls
  ):
    """Batch runtime None omits constructor generation settings."""
    mock_client_cls.return_value.vertexai = True
    model = gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project="p",
        location="l",
        max_output_tokens=8192,
        top_p=0.95,
        top_k=40,
        batch={
            "enabled": True,
            "threshold": 1,
            "enable_caching": False,
            "retention_days": None,
        },
    )

    with mock.patch.object(
        gb, "infer_batch", autospec=True, return_value=['{"result": "test"}']
    ) as mock_infer_batch:
      list(
          model.infer(
              ["test prompt"],
              temperature=None,
              max_output_tokens=None,
              top_p=None,
              top_k=None,
          )
      )

    gen_config = mock_infer_batch.call_args.kwargs["gen_config"]
    for key in ["temperature", "max_output_tokens", "top_p", "top_k"]:
      self.assertNotIn(key, gen_config)

  @mock.patch.object(genai, "Client", autospec=True)
  def test_batch_runtime_none_clears_only_selected_generation_param(
      self, mock_client_cls
  ):
    """Batch runtime None clears one setting without clearing siblings."""
    mock_client_cls.return_value.vertexai = True
    model = gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project="p",
        location="l",
        max_output_tokens=8192,
        top_p=0.95,
        top_k=40,
        batch={
            "enabled": True,
            "threshold": 1,
            "enable_caching": False,
            "retention_days": None,
        },
    )

    with mock.patch.object(
        gb, "infer_batch", autospec=True, return_value=['{"result": "test"}']
    ) as mock_infer_batch:
      list(model.infer(["test prompt"], max_output_tokens=None, top_p=0.8))

    gen_config = mock_infer_batch.call_args.kwargs["gen_config"]
    self.assertNotIn("max_output_tokens", gen_config)
    self.assertEqual(0.0, gen_config["temperature"])
    self.assertEqual(0.8, gen_config["top_p"])
    self.assertEqual(40, gen_config["top_k"])

  @mock.patch.object(genai, "Client", autospec=True)
  def test_batch_error_handling(self, mock_client_cls):
    """Test that batch errors are properly handled and raised."""
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True
    mock_client.batches.create.side_effect = Exception("Batch API error")

    model = gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project="p",
        location="l",
        batch={
            "enabled": True,
            "threshold": 1,
            "enable_caching": False,
            "retention_days": None,
        },
    )

    with self.assertRaisesRegex(Exception, "Gemini Batch API error"):
      list(model.infer(["test prompt"]))

  @mock.patch.object(genai, "Client", autospec=True)
  def test_file_based_ordering(self, mock_client_cls):
    """Test that file-based results are returned in correct order."""
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True

    # Define inputs and expected outputs
    prompts = ["prompt 0", "prompt 1", "prompt 2"]
    # Simulate shuffled response in the file
    output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
    output_blob.name = f"output{gb._EXT_JSONL}"
    output_blob.open.return_value.__enter__.return_value = io.StringIO(
        "\n".join([
            _create_batch_response(2, "response 2"),
            _create_batch_response(0, "response 0"),
            _create_batch_response(1, "response 1"),
        ])
    )
    self.mock_bucket.list_blobs.return_value = [output_blob]

    job = create_mock_batch_job()
    mock_client.batches.create.return_value = job
    mock_client.batches.get.return_value = job

    model = gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project="p",
        location="l",
        batch={
            "enabled": True,
            "threshold": 1,
            "enable_caching": False,
            "retention_days": None,
        },
    )

    results = list(model.infer(prompts))

    # Verify results are in original order despite shuffled response
    self.assertListEqual(
        [r[0].output for r in results],
        ["response 0", "response 1", "response 2"],
    )

  @mock.patch.object(genai, "Client", autospec=True)
  def test_max_prompts_per_job(self, mock_client_cls):
    """Test that requests are split into multiple batch jobs when they exceed max_prompts_per_job.

    This verifies that:
    1. Large requests are chunked correctly based on the limit.
    2. Multiple batch jobs are submitted.
    3. Results are aggregated and returned in the correct order.
    """
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True

    # Define inputs and expected behavior
    prompts = ["p1", "p2", "p3", "p4", "p5"]
    max_prompts_per_job = 2
    # Expected chunks: ["p1", "p2"], ["p3", "p4"], ["p5"]

    # Setup mock storage and blobs for 3 separate jobs
    blob0 = mock.create_autospec(gb.storage.Blob, instance=True)
    blob0.name = f"out0{gb._EXT_JSONL}"
    blob0.open.return_value.__enter__.return_value = io.StringIO(
        "\n".join([
            _create_batch_response(0, "r1"),
            _create_batch_response(1, "r2"),
        ])
    )

    blob1 = mock.create_autospec(gb.storage.Blob, instance=True)
    blob1.name = f"out1{gb._EXT_JSONL}"
    blob1.open.return_value.__enter__.return_value = io.StringIO(
        "\n".join([
            _create_batch_response(0, "r3"),
            _create_batch_response(1, "r4"),
        ])
    )

    blob2 = mock.create_autospec(gb.storage.Blob, instance=True)
    blob2.name = f"out2{gb._EXT_JSONL}"
    blob2.open.return_value.__enter__.return_value = io.StringIO(
        _create_batch_response(0, "r5")
    )

    def list_blobs_side_effect(prefix=None):
      if "part-0" in prefix:
        return [blob0]
      if "part-1" in prefix:
        return [blob1]
      if "part-2" in prefix:
        return [blob2]
      return []

    self.mock_bucket.list_blobs.side_effect = list_blobs_side_effect

    # Setup mock jobs
    job0 = create_mock_batch_job(gcs_uri="gs://b/batch-input/part-0/out")
    job1 = create_mock_batch_job(gcs_uri="gs://b/batch-input/part-1/out")
    job2 = create_mock_batch_job(gcs_uri="gs://b/batch-input/part-2/out")

    mock_client.batches.create.side_effect = [job0, job1, job2]
    mock_client.batches.get.side_effect = [job0, job1, job2]

    model = gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project="p",
        location="l",
        batch={
            "enabled": True,
            "threshold": 1,
            "max_prompts_per_job": max_prompts_per_job,
            "enable_caching": False,
            "retention_days": None,
        },
    )

    results = list(model.infer(prompts))

    self.assertEqual(mock_client.batches.create.call_count, 3)
    self.assertListEqual(
        [r[0].output for r in results], ["r1", "r2", "r3", "r4", "r5"]
    )

  @mock.patch.object(genai, "Client", autospec=True)
  def test_batch_item_error(self, mock_client_cls):
    """Test that batch item errors raise exception."""
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True

    output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
    output_blob.name = f"output{gb._EXT_JSONL}"
    output_blob.open.return_value.__enter__.return_value = io.StringIO(
        _create_batch_error(0, 13, "Internal error")
    )
    self.mock_bucket.list_blobs.return_value = [output_blob]

    job = create_mock_batch_job()
    mock_client.batches.create.return_value = job
    mock_client.batches.get.return_value = job

    model = gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project="p",
        location="l",
        batch={
            "enabled": True,
            "threshold": 1,
            "enable_caching": False,
            "retention_days": None,
        },
    )

    with self.assertRaisesRegex(Exception, "Batch item error"):
      list(model.infer(["test"]))


class BatchParseItemTest(parameterized.TestCase):

  def test_vertex_status_error_raises(self):
    outputs = {}
    line = json.dumps({
        "key": "idx-2",
        "status": "Bad Request: invalid role",
        "response": {},
    })

    with self.assertRaisesRegex(
        core_exceptions.InferenceRuntimeError, "Bad Request: invalid role"
    ):
      gb._parse_batch_line(line, outputs, gb.BatchConfig())

    self.assertEmpty(outputs)

  def test_error_field_raises_with_provider(self):
    outputs = {}
    line = json.dumps(
        {"key": "idx-2", "error": {"code": 13, "message": "boom"}}
    )

    with self.assertRaisesRegex(
        core_exceptions.InferenceRuntimeError, "boom"
    ) as raised:
      gb._parse_batch_line(line, outputs, gb.BatchConfig())

    self.assertEqual(raised.exception.provider, "Gemini")
    self.assertEmpty(outputs)

  def test_empty_vertex_status_preserves_text(self):
    outputs = {}
    response = json.loads(_create_batch_response(2, "third"))
    response["status"] = ""

    gb._parse_batch_line(json.dumps(response), outputs, gb.BatchConfig())

    self.assertDictEqual(outputs, {2: "third"})

  def test_ignored_vertex_status_preserves_indices(self):
    outputs = {0: "first", 2: "third"}
    line = json.dumps({
        "key": "idx-1",
        "status": "Bad Request: invalid role",
        "response": {},
    })

    gb._parse_batch_line(line, outputs, gb.BatchConfig(ignore_item_errors=True))

    self.assertDictEqual(outputs, {0: "first", 1: "", 2: "third"})

  @parameterized.named_parameters(
      dict(
          testcase_name="status",
          line={
              "key": "idx-1",
              "status": "Bad Request: invalid role",
              "response": {},
          },
          expected="Bad Request: invalid role",
      ),
      dict(
          testcase_name="error",
          line={"key": "idx-1", "error": {"code": 13, "message": "boom"}},
          expected="boom",
      ),
      dict(
          testcase_name="blocked",
          line={
              "key": "idx-1",
              "response": {"promptFeedback": {"blockReason": "SAFETY"}},
          },
          expected="block_reason=SAFETY",
      ),
  )
  def test_ignored_item_failure_is_logged(self, line, expected):
    outputs = {}

    with self.assertLogs(level="WARNING") as logs:
      gb._parse_batch_line(
          json.dumps(line), outputs, gb.BatchConfig(ignore_item_errors=True)
      )

    self.assertDictEqual(outputs, {1: ""})
    self.assertLen(logs.output, 1)
    self.assertIn("idx-1", logs.output[0])
    self.assertIn(expected, logs.output[0])

  @parameterized.named_parameters(
      dict(
          testcase_name="camel_case",
          finish_fields={"finishReason": "MAX_TOKENS"},
      ),
      dict(
          testcase_name="snake_case",
          finish_fields={"finish_reason": "MAX_TOKENS"},
      ),
      dict(
          testcase_name="numeric",
          finish_fields={"finishReason": 2},
      ),
  )
  def test_truncated_item_is_kept_and_logged(self, finish_fields):
    truncated_json = '{"extractions": [{"a'
    line = {
        "key": "idx-3",
        "response": {
            "candidates": [{
                "content": {"parts": [{"text": truncated_json}]},
                **finish_fields,
            }]
        },
    }
    outputs = {}

    with self.assertLogs(level="WARNING") as logs:
      gb._parse_batch_line(json.dumps(line), outputs, gb.BatchConfig())

    self.assertDictEqual(outputs, {3: truncated_json})
    self.assertLen(logs.output, 1)
    self.assertIn("idx-3", logs.output[0])
    self.assertIn("MAX_TOKENS", logs.output[0])

  @parameterized.named_parameters(
      dict(testcase_name="stop", finish_reason="STOP"),
      dict(testcase_name="bool_rejected", finish_reason=True),
  )
  def test_complete_item_is_not_logged(self, finish_reason):
    complete_json = '{"extractions": []}'
    line = {
        "key": "idx-3",
        "response": {
            "candidates": [{
                "content": {"parts": [{"text": complete_json}]},
                "finishReason": finish_reason,
            }]
        },
    }
    outputs = {}

    with self.assertNoLogs(level="WARNING"):
      gb._parse_batch_line(json.dumps(line), outputs, gb.BatchConfig())

    self.assertDictEqual(outputs, {3: complete_json})

  def test_is_max_tokens_finish_accepts_finish_reason_enum(self):
    resp = {
        "candidates": [{"finishReason": genai.types.FinishReason.MAX_TOKENS}]
    }

    self.assertTrue(gb._is_max_tokens_finish(resp))

  @parameterized.named_parameters(
      dict(
          testcase_name="prompt_camel",
          response={"promptFeedback": {"blockReason": "SAFETY"}},
          diagnostic="block_reason=SAFETY",
      ),
      dict(
          testcase_name="prompt_snake",
          response={"prompt_feedback": {"block_reason": "BLOCKLIST"}},
          diagnostic="block_reason=BLOCKLIST",
      ),
      dict(
          testcase_name="prompt_numeric",
          response={"promptFeedback": {"blockReason": 1}},
          diagnostic="block_reason=1",
      ),
      dict(
          testcase_name="prompt_with_message",
          response={
              "promptFeedback": {
                  "blockReason": "SAFETY",
                  "blockReasonMessage": "Blocked by safety filters",
              }
          },
          diagnostic="block_reason=SAFETY: Blocked by safety filters",
      ),
      dict(
          testcase_name="prompt_malformed_message",
          response={
              "promptFeedback": {
                  "blockReason": "SAFETY",
                  "blockReasonMessage": {"unexpected": "shape"},
              }
          },
          diagnostic="block_reason=SAFETY$",
      ),
      dict(
          testcase_name="candidate_camel",
          response={"candidates": [{"finishReason": "SAFETY"}]},
          diagnostic="finish_reason=SAFETY",
      ),
      dict(
          testcase_name="candidate_snake",
          response={"candidates": [{"finish_reason": "RECITATION"}]},
          diagnostic="finish_reason=RECITATION",
      ),
      dict(
          testcase_name="token_limit",
          response={"candidates": [{"finishReason": "MAX_TOKENS"}]},
          diagnostic="finish_reason=MAX_TOKENS",
      ),
      dict(
          testcase_name="future_reason",
          response={"candidates": [{"finishReason": "NEW_REASON"}]},
          diagnostic="finish_reason=NEW_REASON",
      ),
      dict(
          testcase_name="candidate_numeric",
          response={"candidates": [{"finishReason": 3}]},
          diagnostic="finish_reason=3",
      ),
      dict(
          testcase_name="explicit_empty_text",
          response={
              "candidates": [{
                  "finishReason": "SAFETY",
                  "content": {"parts": [{"text": ""}]},
              }]
          },
          diagnostic="finish_reason=SAFETY",
      ),
  )
  def test_blocked_item_raises(self, response, diagnostic):
    outputs = {}
    line = json.dumps({"key": "idx-2", "response": response})

    with self.assertRaisesRegex(
        core_exceptions.InferenceRuntimeError, diagnostic
    ):
      gb._parse_batch_line(line, outputs, gb.BatchConfig())

    self.assertEmpty(outputs)

  @parameterized.named_parameters(
      dict(testcase_name="absent", response={}),
      dict(testcase_name="null_response", response=None),
      dict(
          testcase_name="stop",
          response={"candidates": [{"finishReason": "STOP"}]},
      ),
      dict(
          testcase_name="numeric_stop",
          response={"candidates": [{"finishReason": 1}]},
      ),
      dict(
          testcase_name="numeric_unspecified",
          response={
              "promptFeedback": {"blockReason": 0},
              "candidates": [{"finishReason": 0}],
          },
      ),
      dict(
          testcase_name="finish_unspecified",
          response={
              "candidates": [{"finishReason": "FINISH_REASON_UNSPECIFIED"}]
          },
      ),
      dict(
          testcase_name="block_unspecified",
          response={
              "promptFeedback": {"blockReason": "BLOCK_REASON_UNSPECIFIED"}
          },
      ),
      dict(
          testcase_name="blocked_unspecified",
          response={
              "promptFeedback": {"blockReason": "BLOCKED_REASON_UNSPECIFIED"}
          },
      ),
      dict(
          testcase_name="malformed_reasons",
          response={
              "promptFeedback": {"blockReason": {"unknown": "value"}},
              "candidates": [{"finishReason": ["SAFETY"]}],
          },
      ),
      dict(
          testcase_name="malformed_scalars",
          response={
              "promptFeedback": {"blockReason": True},
              "candidates": [{"finishReason": 2.0}],
          },
      ),
      dict(
          testcase_name="malformed_containers",
          response={"promptFeedback": ["SAFETY"], "candidates": [None]},
      ),
  )
  def test_no_valid_diagnostic_preserves_empty_output(self, response):
    outputs = {}
    line = json.dumps({"key": "idx-2", "response": response})

    gb._parse_batch_line(line, outputs, gb.BatchConfig())

    self.assertDictEqual(outputs, {2: ""})

  def test_nonempty_text_with_abnormal_finish_is_preserved(self):
    outputs = {}
    line = json.dumps({
        "key": "idx-2",
        "response": {
            "candidates": [{
                "finishReason": "MAX_TOKENS",
                "content": {"parts": [{"text": "partial output"}]},
            }]
        },
    })

    gb._parse_batch_line(line, outputs, gb.BatchConfig())

    self.assertDictEqual(outputs, {2: "partial output"})

  def test_ignore_errors_preserves_other_rows_and_indices(self):
    outputs = {}
    cfg = gb.BatchConfig(ignore_item_errors=True)
    blocked = json.dumps({
        "key": "idx-1",
        "response": {"promptFeedback": {"blockReason": "SAFETY"}},
    })

    gb._parse_batch_line(_create_batch_response(2, "third"), outputs, cfg)
    gb._parse_batch_line(blocked, outputs, cfg)
    gb._parse_batch_line(_create_batch_response(0, "first"), outputs, cfg)

    self.assertDictEqual(outputs, {0: "first", 1: "", 2: "third"})

  @parameterized.named_parameters(
      dict(
          testcase_name="truncated_json",
          line='{"key": "idx-1", "response": {"text": "Patient Alice',
          problem="not valid JSON",
      ),
      dict(
          testcase_name="json_array",
          line='["Patient Alice"]',
          problem=r"not an object \(got list\)",
      ),
  )
  def test_unusable_line_raises_without_its_text(self, line, problem):
    outputs = {}

    with self.assertRaisesRegex(
        core_exceptions.InferenceRuntimeError, problem
    ) as raised:
      gb._parse_batch_line(line, outputs, gb.BatchConfig())

    self.assertEqual(raised.exception.provider, "Gemini")
    self.assertNotIn("Patient Alice", str(raised.exception))
    self.assertEmpty(outputs)

  def test_invalid_json_line_error_keeps_the_decode_error(self):
    with self.assertRaises(core_exceptions.InferenceRuntimeError) as raised:
      gb._parse_batch_line('{"key": "idx-1", "resp', {}, gb.BatchConfig())

    self.assertIsInstance(raised.exception.__cause__, json.JSONDecodeError)
    self.assertIs(raised.exception.original, raised.exception.__cause__)

  @parameterized.named_parameters(
      dict(
          testcase_name="truncated_json",
          line='{"key": "idx-1", "response": {"text": "Patient Alice',
          problem="not valid JSON",
      ),
      dict(
          testcase_name="json_string",
          line='"Patient Alice"',
          problem="not an object (got str)",
      ),
  )
  def test_ignored_unusable_line_is_logged_and_skipped(self, line, problem):
    outputs = {0: "first"}
    cfg = gb.BatchConfig(ignore_item_errors=True)

    with self.assertLogs(level="WARNING") as logs:
      gb._parse_batch_line(line, outputs, cfg)

    self.assertDictEqual(outputs, {0: "first"})
    self.assertLen(logs.output, 1)
    self.assertIn(problem, logs.output[0])
    self.assertNotIn("Patient Alice", logs.output[0])


class BatchConfigValidationTest(parameterized.TestCase):
  """Test BatchConfig validation logic."""

  @parameterized.named_parameters(
      dict(testcase_name="threshold_lt_1", threshold=0),
      dict(testcase_name="poll_interval_le_0", poll_interval=0),
      dict(testcase_name="timeout_le_0", timeout=0),
      dict(testcase_name="max_prompts_per_job_le_0", max_prompts_per_job=0),
  )
  def test_validation_errors(self, **overrides):
    """Verify validation errors for invalid config values."""
    with self.assertRaises(ValueError):
      gb.BatchConfig(**overrides)


class EmptyAndPaddingTest(absltest.TestCase):
  """Test empty prompt handling and result padding/trimming."""

  @mock.patch.object(genai, "Client", autospec=True)
  def test_empty_prompts_fast_path(self, mock_client_cls):
    """Verify empty prompts return immediately without API calls."""
    outs = gb.infer_batch(
        client=mock_client_cls.return_value,
        model_id="m",
        prompts=[],
        schema_config=None,
        gen_config={},
        cfg=gb.BatchConfig(
            enabled=True,
            poll_interval=1,
            enable_caching=False,
            retention_days=None,
        ),
    )
    self.assertEqual(outs, [])

  @mock.patch.object(genai, "Client", autospec=True)
  def test_file_pad_to_expected_count(self, mock_client_cls):
    """Verify padding to maintain 1:1 alignment with input prompts."""
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True

    with mock.patch.object(gb.storage, "Client", autospec=True) as mock_storage:
      mock_bucket = mock_storage.return_value.bucket.return_value
      output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
      output_blob.name = f"output{gb._EXT_JSONL}"
      output_blob.open.return_value.__enter__.return_value = io.StringIO(
          _create_batch_response(0, "only_one")
      )
      mock_bucket.list_blobs.return_value = [output_blob]

      job = create_mock_batch_job()
      mock_client.batches.create.return_value = job
      mock_client.batches.get.return_value = job

      cfg = gb.BatchConfig(
          enabled=True,
          threshold=1,
          poll_interval=1,
          enable_caching=False,
          retention_days=None,
      )
      outs = gb.infer_batch(
          client=mock_client,
          model_id="m",
          prompts=["p1", "p2"],
          schema_config=None,
          gen_config={},
          cfg=cfg,
          project="test-project",
      )
      self.assertEqual(outs, ["only_one", ""])  # padded


class GCSBatchCachingTest(parameterized.TestCase):
  """Test GCS batch caching functionality."""

  def setUp(self):
    super().setUp()
    self.mock_storage_cls = self.enter_context(
        mock.patch.object(gb.storage, "Client", autospec=True)
    )
    self.mock_storage_client = self.mock_storage_cls.return_value
    self.mock_bucket = self.mock_storage_client.bucket.return_value
    self.mock_blob = self.mock_bucket.blob.return_value

  @parameterized.named_parameters(
      dict(testcase_name="cached", enable_caching=True),
      dict(testcase_name="uncached", enable_caching=False),
  )
  @mock.patch.object(genai, "Client", autospec=True)
  def test_typed_config_serializes_to_uploaded_jsonl(
      self, mock_client_cls, enable_caching
  ):
    client = mock_client_cls.return_value
    client.vertexai = True
    client.batches.create.return_value = create_mock_batch_job()
    client.batches.get.return_value = create_mock_batch_job()
    self.mock_storage_client.create_bucket.return_value = self.mock_bucket
    self.mock_blob.download_as_text.side_effect = exceptions.NotFound("miss")
    output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
    output_blob.name = "output.jsonl"
    output_blob.open.return_value.__enter__.return_value = io.StringIO(
        _create_batch_response(0, {"extractions": []})
    )
    self.mock_bucket.list_blobs.return_value = [output_blob]
    uploaded = []

    def capture_upload(filename):
      with open(filename, encoding="utf-8") as stream:
        uploaded.extend(json.loads(line) for line in stream)

    self.mock_blob.upload_from_filename.side_effect = capture_upload
    model = gemini.GeminiLanguageModel(
        vertexai=True,
        project="test-project",
        location="us-central1",
        thinking_config=genai.types.ThinkingConfig(thinking_budget=0),
        tools=[genai.types.Tool(google_search=genai.types.GoogleSearch())],
        batch={
            "enabled": True,
            "threshold": 1,
            "enable_caching": enable_caching,
            "retention_days": None,
        },
    )

    results = list(model.infer(["prompt"]))

    self.assertLen(results, 1)
    self.assertLen(uploaded, 1)
    request = uploaded[0]["request"]
    self.assertEqual(
        request["tools"], [{"googleSearch": {"excludeDomains": []}}]
    )
    self.assertNotIn("tools", request["generationConfig"])
    self.assertEqual(
        request["generationConfig"]["thinkingConfig"], {"thinkingBudget": 0}
    )

  def test_cache_hashing_serializes_typed_thinking_config(self):
    cache = gb.GCSBatchCache("b")
    typed = {"thinking_config": genai.types.ThinkingConfig(thinking_budget=0)}
    normalized = {"thinking_config": {"thinkingBudget": 0}}

    self.assertEqual(
        cache._compute_hash(typed), cache._compute_hash(normalized)
    )
    self.assertNotEqual(
        cache._compute_hash(typed),
        cache._compute_hash({"thinking_config": {"thinkingBudget": 128}}),
    )

  @mock.patch.object(genai, "Client", autospec=True)
  def test_infer_batch_preserves_positional_project_location(self, client_cls):
    client = client_cls.return_value
    client.vertexai = True
    submit = self.enter_context(
        mock.patch.object(gb, "_submit_file", autospec=True)
    )
    self.enter_context(mock.patch.object(gb, "_poll_completion", autospec=True))
    self.enter_context(
        mock.patch.object(
            gb, "_extract_from_file", autospec=True, return_value=["result"]
        )
    )

    results = gb.infer_batch(
        client,
        "gemini-3.5-flash",
        ["prompt"],
        None,
        {},
        gb.BatchConfig(enable_caching=False),
        None,
        None,
        "test-project",
        "us-central1",
    )

    self.assertEqual(results, ["result"])
    self.assertEqual(submit.call_args.args[5:], ("test-project", "us-central1"))
    self.assertNotIn("tools", submit.call_args.args[2][0])

  @parameterized.named_parameters(
      dict(
          testcase_name="nonempty",
          cached_text="cached_response",
          ignore_item_errors=False,
      ),
      dict(
          testcase_name="ignored_empty", cached_text="", ignore_item_errors=True
      ),
  )
  @mock.patch.object(genai, "Client", autospec=True)
  def test_cache_hit_skips_inference(
      self, mock_client_cls, cached_text, ignore_item_errors
  ):
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True
    mock_client.project = "p"
    mock_client.location = "l"

    self.mock_blob.download_as_text.return_value = json.dumps(
        {"text": cached_text}
    )

    cfg = gb.BatchConfig(
        enabled=True,
        threshold=1,
        enable_caching=True,
        retention_days=None,
        ignore_item_errors=ignore_item_errors,
    )

    outs = gb.infer_batch(
        client=mock_client,
        model_id="m",
        prompts=["p1"],
        schema_config=None,
        gen_config={},
        cfg=cfg,
    )

    self.assertListEqual(outs, [cached_text])

    mock_client.batches.create.assert_not_called()

    self.mock_bucket.blob.assert_called()

  @parameterized.named_parameters(
      dict(testcase_name="new_request", cached_results={}),
      dict(testcase_name="old_empty_cache", cached_results={0: ""}),
  )
  @mock.patch.object(genai, "Client", autospec=True)
  @mock.patch.object(gb, "GCSBatchCache", autospec=True)
  def test_strict_blocked_item_raises_before_cache_write(
      self, mock_cache_cls, mock_client_cls, cached_results
  ):
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True
    cache = mock_cache_cls.return_value
    cache.get_multi.return_value = cached_results
    output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
    output_blob.name = "output.jsonl"
    output_blob.open.return_value.__enter__.return_value = io.StringIO(
        json.dumps({
            "key": "idx-0",
            "response": {"promptFeedback": {"blockReason": "SAFETY"}},
        })
    )
    self.mock_bucket.list_blobs.return_value = [output_blob]
    mock_client.batches.create.return_value = create_mock_batch_job()
    mock_client.batches.get.return_value = create_mock_batch_job()
    model = gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project="p",
        location="l",
        batch={
            "enabled": True,
            "threshold": 1,
            "enable_caching": True,
            "retention_days": None,
        },
    )

    with self.assertRaisesRegex(
        core_exceptions.InferenceRuntimeError, "block_reason=SAFETY"
    ):
      list(model.infer(["test"]))

    mock_client.batches.create.assert_called_once()
    cache.set_multi.assert_not_called()

  @mock.patch.object(genai, "Client", autospec=True)
  @mock.patch.object(gb, "GCSBatchCache", autospec=True)
  def test_strict_mode_rechecks_only_empty_cache_entries(
      self, mock_cache_cls, mock_client_cls
  ):
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True
    cache = mock_cache_cls.return_value
    cache.get_multi.return_value = {0: "cached", 1: ""}
    output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
    output_blob.name = "output.jsonl"
    output_blob.open.return_value.__enter__.return_value = io.StringIO(
        _create_batch_response(0, "new")
    )
    self.mock_bucket.list_blobs.return_value = [output_blob]
    mock_client.batches.create.return_value = create_mock_batch_job()
    mock_client.batches.get.return_value = create_mock_batch_job()

    results = gb.infer_batch(
        client=mock_client,
        model_id="m",
        prompts=["cached prompt", "empty prompt"],
        schema_config=None,
        gen_config={},
        cfg=gb.BatchConfig(
            enabled=True,
            enable_caching=True,
            retention_days=None,
        ),
        project="p",
        location="l",
    )

    self.assertListEqual(results, ["cached", "new"])
    mock_client.batches.create.assert_called_once()
    uploads = cache.set_multi.call_args.args[0]
    self.assertLen(uploads, 1)
    request, text = uploads[0]
    self.assertEqual(request["prompt"], "empty prompt")
    self.assertEqual(text, "new")

  @mock.patch.object(genai, "Client", autospec=True)
  def test_partial_cache_hit(self, mock_client_cls):
    """Test that partial cache hits only submit missing prompts."""
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True
    mock_client.project = "p"
    mock_client.location = "l"

    # Mock GCS cache: hit for "cached_prompt", miss for "new_prompt"
    # We mock _compute_hash to avoid dealing with complex hashing in test
    with mock.patch.object(
        gb.GCSBatchCache, "_compute_hash", autospec=True
    ) as mock_hash:
      mock_hash.side_effect = lambda _, k: f"hash_{k['prompt']}"

      # Pre-configure blobs
      blob_hit = mock.create_autospec(gb.storage.Blob, instance=True)
      blob_hit.download_as_text.return_value = '{"text": "cached_response"}'

      blob_miss = mock.create_autospec(gb.storage.Blob, instance=True)
      blob_miss.download_as_text.side_effect = exceptions.NotFound("Not found")

      def get_blob(name):
        if "hash_cached_prompt" in name:
          return blob_hit
        return blob_miss

      self.mock_bucket.blob.side_effect = get_blob

      # Mock list_blobs to return the batch output file for the new prompt
      output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
      output_blob.name = f"output{gb._EXT_JSONL}"
      output_blob.open.return_value.__enter__.return_value = io.StringIO(
          _create_batch_response(0, "new_response")
      )
      self.mock_bucket.list_blobs.return_value = [output_blob]

      job = create_mock_batch_job()
      mock_client.batches.create.return_value = job
      mock_client.batches.get.return_value = job

      cfg = gb.BatchConfig(
          enabled=True,
          threshold=1,
          enable_caching=True,
          retention_days=None,
      )

      outs = gb.infer_batch(
          client=mock_client,
          model_id="m",
          prompts=["cached_prompt", "new_prompt"],
          schema_config=None,
          gen_config={},
          cfg=cfg,
      )

      self.assertListEqual(outs, ["cached_response", "new_response"])
      mock_client.batches.create.assert_called_once()

      # Verify "new_response" was uploaded to cache (using the miss blob)
      # The blob used for upload is blob_miss because it was returned for the miss key
      upload_calls = [
          call
          for call in blob_miss.upload_from_string.mock_calls
          if "new_response" in str(call)
      ]
      self.assertTrue(
          upload_calls, "Should have uploaded new_response to cache"
      )

  @mock.patch.object(genai, "Client", autospec=True)
  @mock.patch.dict("os.environ", {}, clear=True)
  def test_project_passed_to_storage_client(self, mock_client_cls):
    """Test that project parameter is passed to storage.Client constructor."""
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True
    if hasattr(mock_client, "project"):
      del mock_client.project

    self.mock_storage_client.create_bucket.return_value = self.mock_bucket

    output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
    output_blob.name = f"output{gb._EXT_JSONL}"
    output_blob.open.return_value.__enter__.return_value = io.StringIO(
        _create_batch_response(0, {"result": "ok"})
    )
    self.mock_bucket.list_blobs.return_value = [output_blob]

    mock_client.batches.create.return_value = create_mock_batch_job()
    mock_client.batches.get.return_value = create_mock_batch_job()

    # Create model with specific project and location
    test_project = "test-project-123"
    test_location = "us-central1"

    model = gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project=test_project,
        location=test_location,
        batch={
            "enabled": True,
            "threshold": 1,
            "poll_interval": 0.1,
            "enable_caching": False,
            "retention_days": None,
        },
    )

    list(model.infer(["test prompt"]))

    # Verify storage.Client was called with the correct project parameter.
    storage_calls = self.mock_storage_cls.call_args_list

    project_calls = [
        call
        for call in storage_calls
        if call.kwargs.get("project") == test_project
    ]

    self.assertGreaterEqual(
        len(project_calls),
        1,
        f"storage.Client should be called with project={test_project}, "
        f"but was called with: {[call.kwargs for call in storage_calls]}",
    )

  def test_cache_hashing_stability(self):
    """Test that hash is stable for same inputs."""
    cache = gb.GCSBatchCache("b")
    data1 = {"a": 1, "b": 2}
    data2 = {"b": 2, "a": 1}
    self.assertEqual(cache._compute_hash(data1), cache._compute_hash(data2))

  def test_cache_hashing_serializes_enum_and_dataclass(self):
    """Test that complex provider settings can be hashed deterministically."""

    class _SafetyLevel(enum.Enum):
      LOW = "low"

    @dataclasses.dataclass(frozen=True)
    class _SafetySetting:
      level: _SafetyLevel
      threshold: int

    cache = gb.GCSBatchCache("b")
    with_complex_types = {
        "prompt": "p1",
        "gen_config": {
            "safety": _SafetySetting(level=_SafetyLevel.LOW, threshold=1)
        },
    }
    normalized = {
        "gen_config": {"safety": {"level": "low", "threshold": 1}},
        "prompt": "p1",
    }

    self.assertEqual(
        cache._compute_hash(with_complex_types), cache._compute_hash(normalized)
    )


class BatchOutputSchemaRequestTest(absltest.TestCase):
  """Tests for lowering provider schema config into batch REST requests."""

  def test_build_request_omits_generation_config_without_values(self):
    request = gb._build_request("prompt", None, {})

    self.assertNotIn("generationConfig", request)

  def test_build_request_lowers_json_schema_config(self):
    schema_config = {
        "response_json_schema": {"type": "object", "properties": {}},
        "response_mime_type": "application/json",
    }

    request = gb._build_request("prompt", schema_config, None)

    generation_config = request["generationConfig"]
    self.assertEqual(
        generation_config["responseJsonSchema"],
        schema_config["response_json_schema"],
    )
    self.assertEqual(generation_config["responseMimeType"], "application/json")
    self.assertNotIn("responseSchema", generation_config)

  def test_build_request_lowers_response_schema_config(self):
    schema_config = {
        "response_schema": {"type": "object", "properties": {}},
        "response_mime_type": "application/json",
    }

    request = gb._build_request("prompt", schema_config, None)

    generation_config = request["generationConfig"]
    self.assertEqual(
        generation_config["responseSchema"], schema_config["response_schema"]
    )
    self.assertNotIn("responseJsonSchema", generation_config)

  @mock.patch.object(genai, "Client", autospec=True)
  def test_batch_with_output_schema_uses_json_schema_field(
      self, mock_client_cls
  ):
    """User output_schema flows to batch requests as responseJsonSchema."""
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True

    with mock.patch.object(gb.storage, "Client", autospec=True) as storage_cls:
      bucket = storage_cls.return_value.bucket.return_value
      output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
      output_blob.name = f"output{gb._EXT_JSONL}"
      output_blob.open.return_value.__enter__.return_value = io.StringIO(
          _create_batch_response(0, {"extractions": []})
      )
      bucket.list_blobs.return_value = [output_blob]

      mock_client.batches.create.return_value = create_mock_batch_job()
      mock_client.batches.get.return_value = create_mock_batch_job()

      output_schema = {
          "type": "object",
          "properties": {
              "extractions": {
                  "type": "array",
                  "items": {
                      "type": "object",
                      "properties": {"condition": {"type": "string"}},
                  },
              }
          },
          "required": ["extractions"],
      }
      model = gemini.GeminiLanguageModel(
          model_id="gemini-3.5-flash",
          vertexai=True,
          project="p",
          location="l",
          batch={
              "enabled": True,
              "threshold": 1,
              "enable_caching": False,
              "retention_days": None,
          },
      )
      model.apply_output_schema(output_schema)

      with mock.patch.object(gb, "_submit_file", autospec=True) as mock_submit:
        mock_submit.return_value = create_mock_batch_job()

        list(model.infer(["test prompt"]))

        request = mock_submit.call_args[0][2][0]
        generation_config = request["generationConfig"]
        self.assertEqual(generation_config["responseJsonSchema"], output_schema)
        self.assertEqual(
            generation_config["responseMimeType"], "application/json"
        )

  def test_build_request_places_tools_at_top_level(self):
    tools = [{"google_search": {}}]
    request = gb._build_request(
        "prompt",
        None,
        {"temperature": 0.0, "candidate_count": 1},
        tools=tools,
    )

    self.assertEqual(
        request["tools"], [{"google_search": {"exclude_domains": []}}]
    )
    self.assertNotIn("tools", request["generationConfig"])
    self.assertEqual(
        request["generationConfig"],
        {"temperature": 0.0, "candidateCount": 1},
    )

  def test_build_request_lifts_tools_out_of_gen_config(self):
    tools = [{"google_search": {}}]
    gen_config = {"tools": tools}
    request = gb._build_request("prompt", None, gen_config)

    self.assertEqual(
        request["tools"], [{"google_search": {"exclude_domains": []}}]
    )
    self.assertNotIn("generationConfig", request)
    self.assertEqual(gen_config, {"tools": [{"google_search": {}}]})

  @mock.patch.object(genai, "Client", autospec=True)
  def test_batch_places_tools_at_top_level_and_forwards_thinking_config(
      self, mock_client_cls
  ):
    """Batch requests place tools at top level and forward thinkingConfig."""
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True

    with mock.patch.object(gb.storage, "Client", autospec=True) as storage_cls:
      bucket = storage_cls.return_value.bucket.return_value
      output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
      output_blob.name = f"output{gb._EXT_JSONL}"
      output_blob.open.return_value.__enter__.return_value = io.StringIO(
          _create_batch_response(0, {"extractions": []})
      )
      bucket.list_blobs.return_value = [output_blob]

      mock_client.batches.create.return_value = create_mock_batch_job()
      mock_client.batches.get.return_value = create_mock_batch_job()

      tools = [{"google_search": {}}]
      thinking_config = {"thinking_level": "minimal"}
      model = gemini.GeminiLanguageModel(
          model_id="gemini-3.5-flash",
          vertexai=True,
          project="p",
          location="l",
          tools=tools,
          thinking_config=thinking_config,
          batch={
              "enabled": True,
              "threshold": 1,
              "enable_caching": False,
              "retention_days": None,
          },
      )

      with mock.patch.object(gb, "_submit_file", autospec=True) as mock_submit:
        mock_submit.return_value = create_mock_batch_job()

        list(model.infer(["test prompt"]))

        request = mock_submit.call_args[0][2][0]
        self.assertEqual(
            request["tools"], [{"google_search": {"exclude_domains": []}}]
        )
        generation_config = request["generationConfig"]
        self.assertNotIn("tools", generation_config)
        self.assertEqual(
            generation_config["thinkingConfig"], {"thinkingLevel": "MINIMAL"}
        )


class BatchToolEncodingTest(parameterized.TestCase):
  """Tests for encoding tools so that Vertex AI batch can import them."""

  @parameterized.named_parameters(
      dict(
          testcase_name="typed",
          tool=genai.types.Tool(google_search=genai.types.GoogleSearch()),
          expected={"googleSearch": {"excludeDomains": []}},
      ),
      dict(
          testcase_name="camel_case_dict",
          tool={"googleSearch": {}},
          expected={"googleSearch": {"excludeDomains": []}},
      ),
      dict(
          testcase_name="snake_case_dict",
          tool={"google_search": {}},
          expected={"google_search": {"exclude_domains": []}},
      ),
  )
  def test_default_google_search_gets_empty_exclusion_list(
      self, tool, expected
  ):
    request = gb._build_request("prompt", None, None, tools=[tool])

    self.assertEqual(request["tools"], [expected])

  def test_configured_google_search_is_unchanged(self):
    tools = [{"googleSearch": {"excludeDomains": ["example.com"]}}]

    request = gb._build_request("prompt", None, None, tools=tools)

    self.assertEqual(request["tools"], tools)

  def test_caller_tools_are_not_modified(self):
    tools = [{"google_search": {}}]

    gb._build_request("prompt", None, None, tools=tools)

    self.assertEqual(tools, [{"google_search": {}}])

  @parameterized.named_parameters(
      dict(
          testcase_name="typed_code_execution",
          tool=genai.types.Tool(code_execution=genai.types.ToolCodeExecution()),
          path="tools[0].codeExecution",
      ),
      dict(
          testcase_name="url_context_dict",
          tool={"url_context": {}},
          path="tools[0].url_context",
      ),
  )
  def test_other_empty_tool_config_is_rejected(self, tool, path):
    with self.assertRaises(core_exceptions.InferenceConfigError) as raised:
      gb._build_request("prompt", None, None, tools=[tool])

    self.assertIn(path, str(raised.exception))

  @mock.patch.object(genai, "Client", autospec=True)
  def test_rejected_tool_fails_before_upload(self, mock_client_cls):
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True

    with mock.patch.object(gb, "_submit_file", autospec=True) as mock_submit:
      with self.assertRaises(core_exceptions.InferenceConfigError):
        gb.infer_batch(
            mock_client,
            "gemini-3.5-flash",
            ["prompt"],
            None,
            {},
            gb.BatchConfig(enable_caching=False),
            project="p",
            location="l",
            tools=[{"code_execution": {}}],
        )

    mock_submit.assert_not_called()


class BatchHttpLoggerSuppressionTest(parameterized.TestCase):
  """Tests for suppressing verbose HTTP transport loggers during batch runs."""

  def setUp(self):
    super().setUp()
    mock_client_cls = self.enter_context(
        mock.patch.object(genai, "Client", autospec=True)
    )
    self.mock_client = mock_client_cls.return_value
    self.mock_client.vertexai = True

    job = create_mock_batch_job()
    self.enter_context(
        mock.patch.object(gb, "_submit_file", autospec=True, return_value=job)
    )
    self.enter_context(
        mock.patch.object(
            gb, "_poll_completion", autospec=True, return_value=job
        )
    )
    self.enter_context(
        mock.patch.object(
            gb, "_extract_from_file", autospec=True, return_value=["{}"]
        )
    )

  def _get_clean_logger(self, logger_name: str) -> logging.Logger:
    logger = logging.getLogger(logger_name)
    orig_level = logger.level
    orig_disabled = logger.disabled
    self.addCleanup(setattr, logger, "disabled", orig_disabled)
    self.addCleanup(logger.setLevel, orig_level)
    logger.setLevel(logging.DEBUG)
    logger.disabled = False
    return logger

  @parameterized.named_parameters(
      dict(testcase_name="httpx", logger_name="httpx"),
      dict(testcase_name="httpx2", logger_name="httpx2"),
      dict(testcase_name="httpcore", logger_name="httpcore"),
      dict(testcase_name="httpcore2", logger_name="httpcore2"),
  )
  def test_infer_batch_sets_transport_logger_to_warning(self, logger_name: str):
    logger = self._get_clean_logger(logger_name)

    gb.infer_batch(
        self.mock_client,
        "gemini-3.5-flash",
        ["prompt"],
        None,
        {},
        gb.BatchConfig(enable_caching=False),
        project="p",
        location="l",
    )

    self.assertEqual(logger.level, logging.WARNING)

  @parameterized.named_parameters(
      dict(testcase_name="httpx", logger_name="httpx"),
      dict(testcase_name="httpx2", logger_name="httpx2"),
  )
  def test_infer_batch_disables_httpx_logger(self, logger_name: str):
    logger = self._get_clean_logger(logger_name)

    gb.infer_batch(
        self.mock_client,
        "gemini-3.5-flash",
        ["prompt"],
        None,
        {},
        gb.BatchConfig(enable_caching=False),
        project="p",
        location="l",
    )

    self.assertTrue(logger.disabled)


class BatchCallerSchemaConfigTest(parameterized.TestCase):

  def _make_batch_model(self, **extra_kwargs):
    return gemini.GeminiLanguageModel(
        model_id="gemini-3.5-flash",
        vertexai=True,
        project="p",
        location="l",
        batch={
            "enabled": True,
            "threshold": 1,
            "enable_caching": False,
            "retention_days": None,
        },
        **extra_kwargs,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="response_json_schema_init",
          init_kwargs={"response_json_schema": {"type": "object"}},
          infer_kwargs={},
          expected_schema_config={"response_json_schema": {"type": "object"}},
      ),
      dict(
          testcase_name="response_schema_init",
          init_kwargs={"response_schema": {"type": "object"}},
          infer_kwargs={},
          expected_schema_config={"response_schema": {"type": "object"}},
      ),
      dict(
          testcase_name="response_mime_type_init",
          init_kwargs={"response_mime_type": "text/plain"},
          infer_kwargs={},
          expected_schema_config={"response_mime_type": "text/plain"},
      ),
      dict(
          testcase_name="per_call_infer_kwargs",
          init_kwargs={},
          infer_kwargs={
              "response_json_schema": {"type": "object"},
              "response_mime_type": "application/json",
          },
          expected_schema_config={
              "response_json_schema": {"type": "object"},
              "response_mime_type": "application/json",
          },
      ),
  )
  @mock.patch.object(genai, "Client", autospec=True)
  @mock.patch.object(gb, "infer_batch", autospec=True, return_value=["{}"])
  def test_forwards_caller_schema_kwargs_without_gemini_schema(
      self,
      mock_infer_batch,
      mock_client_cls,
      init_kwargs,
      infer_kwargs,
      expected_schema_config,
  ):
    mock_client_cls.return_value.vertexai = True
    model = self._make_batch_model(**init_kwargs)

    list(model.infer(["prompt"], **infer_kwargs))

    mock_infer_batch.assert_called_once()
    call_kwargs = mock_infer_batch.call_args.kwargs
    self.assertEqual(call_kwargs["schema_config"], expected_schema_config)
    for key in (
        "response_mime_type",
        "response_schema",
        "response_json_schema",
    ):
      self.assertNotIn(key, call_kwargs["gen_config"])

  @mock.patch.object(genai, "Client", autospec=True)
  @mock.patch.object(gb, "infer_batch", autospec=True, return_value=["{}"])
  def test_no_schema_kwargs_keeps_schema_config_none(
      self, mock_infer_batch, mock_client_cls
  ):
    mock_client_cls.return_value.vertexai = True
    model = self._make_batch_model()

    list(model.infer(["prompt"]))

    mock_infer_batch.assert_called_once()
    self.assertIsNone(mock_infer_batch.call_args.kwargs["schema_config"])

  @mock.patch.object(genai, "Client", autospec=True)
  @mock.patch.object(gb, "infer_batch", autospec=True, return_value=["{}"])
  def test_gemini_schema_takes_precedence_over_caller_kwargs(
      self, mock_infer_batch, mock_client_cls
  ):
    mock_client_cls.return_value.vertexai = True
    model = self._make_batch_model()
    output_schema = {
        "type": "object",
        "properties": {
            "extractions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"item": {"type": "string"}},
                },
            }
        },
        "required": ["extractions"],
    }
    model.apply_output_schema(output_schema)

    list(model.infer(["prompt"], response_mime_type="text/plain"))

    mock_infer_batch.assert_called_once()
    call_kwargs = mock_infer_batch.call_args.kwargs
    self.assertEqual(
        call_kwargs["schema_config"],
        {
            "response_mime_type": "application/json",
            "response_json_schema": output_schema,
        },
    )
    self.assertNotIn("response_mime_type", call_kwargs["gen_config"])

  @mock.patch.object(genai, "Client", autospec=True)
  def test_caller_response_json_schema_reaches_batch_request(
      self, mock_client_cls
  ):
    mock_client = mock_client_cls.return_value
    mock_client.vertexai = True
    caller_schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
    }
    model = self._make_batch_model(response_json_schema=caller_schema)

    with mock.patch.object(gb.storage, "Client", autospec=True) as storage_cls:
      bucket = storage_cls.return_value.bucket.return_value
      output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
      output_blob.name = f"output{gb._EXT_JSONL}"
      output_blob.open.return_value.__enter__.return_value = io.StringIO(
          _create_batch_response(0, {"name": "Alice"})
      )
      bucket.list_blobs.return_value = [output_blob]
      mock_client.batches.get.return_value = create_mock_batch_job()

      with mock.patch.object(gb, "_submit_file", autospec=True) as mock_submit:
        mock_submit.return_value = create_mock_batch_job()

        list(model.infer(["test prompt"]))

        request = mock_submit.call_args[0][2][0]
        generation_config = request["generationConfig"]
        self.assertEqual(generation_config["responseJsonSchema"], caller_schema)
        self.assertEqual(
            generation_config["responseMimeType"], "application/json"
        )


class BatchProjectAndUnsetConfigTest(parameterized.TestCase):

  def test_unset_sentinel_is_falsy_and_skips_lifecycle(self):
    cfg = gb.BatchConfig()
    self.assertIs(cfg.enable_caching, gb._UNSET)
    self.assertIs(cfg.retention_days, gb._UNSET)
    self.assertFalse(cfg.enable_caching)
    self.assertFalse(cfg.retention_days)

    bucket = mock.create_autospec(gb.storage.Bucket, instance=True)
    gb._ensure_bucket_lifecycle(bucket, gb._UNSET)
    bucket.add_lifecycle_delete_rule.assert_not_called()
    bucket.patch.assert_not_called()

  def test_infer_batch_with_default_config_skips_cache_and_lifecycle(self):
    mock_client = mock.create_autospec(genai.Client, instance=True)
    mock_client.vertexai = True
    mock_client.batches = mock.MagicMock()
    mock_client.batches.create.return_value = create_mock_batch_job()
    mock_client.batches.get.return_value = create_mock_batch_job()

    with (
        mock.patch.object(gb, "GCSBatchCache", autospec=True) as mock_cache_cls,
        mock.patch.object(
            gb, "_ensure_bucket_lifecycle", autospec=True
        ) as mock_lifecycle,
        mock.patch.object(gb.storage, "Client", autospec=True) as storage_cls,
    ):
      bucket = storage_cls.return_value.bucket.return_value
      output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
      output_blob.name = f"output{gb._EXT_JSONL}"
      output_blob.open.return_value.__enter__.return_value = io.StringIO(
          _create_batch_response(0, {"extractions": []})
      )
      bucket.list_blobs.return_value = [output_blob]

      outputs = gb.infer_batch(
          mock_client,
          "gemini-3.5-flash",
          ["prompt"],
          None,
          {},
          gb.BatchConfig(),
          project="my-proj",
          location="us-central1",
      )

    self.assertLen(outputs, 1)
    mock_cache_cls.assert_not_called()
    mock_lifecycle.assert_not_called()

  @parameterized.named_parameters(
      dict(testcase_name="none", project=None),
      dict(testcase_name="empty", project=""),
      dict(testcase_name="whitespace", project="   "),
  )
  def test_get_bucket_name_rejects_missing_or_blank_project(self, project):
    with self.assertRaisesRegex(
        core_exceptions.InferenceConfigError, "Google Cloud project is required"
    ):
      gb._get_bucket_name(project, "us-central1")

  def test_infer_batch_rejects_missing_project(self):
    mock_client = mock.create_autospec(genai.Client, instance=True)
    mock_client.vertexai = True

    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(gb, "_submit_file", autospec=True) as mock_submit,
        mock.patch.object(gb.storage, "Client", autospec=True) as storage_cls,
    ):
      mock_submit.side_effect = AssertionError("submitted without a project")
      with self.assertRaisesRegex(
          core_exceptions.InferenceConfigError,
          "Google Cloud project is required",
      ):
        gb.infer_batch(
            mock_client,
            "gemini-3.5-flash",
            ["prompt"],
            None,
            {},
            gb.BatchConfig(enable_caching=False, retention_days=None),
            project=None,
            location="us-central1",
        )
      storage_cls.assert_not_called()

  def test_infer_batch_forwards_project_to_extract_from_file(self):
    mock_client = mock.create_autospec(genai.Client, instance=True)
    mock_client.vertexai = True
    mock_client.batches = mock.MagicMock()
    mock_client.batches.get.return_value = create_mock_batch_job()

    with (
        mock.patch.dict(
            os.environ,
            {"GOOGLE_CLOUD_PROJECT": "wrong-env-project"},
            clear=False,
        ),
        mock.patch.object(gb, "_submit_file", autospec=True) as mock_submit,
        mock.patch.object(gb.storage, "Client", autospec=True) as storage_cls,
    ):
      mock_submit.return_value = create_mock_batch_job()
      bucket = storage_cls.return_value.bucket.return_value
      output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
      output_blob.name = f"output{gb._EXT_JSONL}"
      output_blob.open.return_value.__enter__.return_value = io.StringIO(
          _create_batch_response(0, {"extractions": []})
      )
      bucket.list_blobs.return_value = [output_blob]

      outputs = gb.infer_batch(
          mock_client,
          "gemini-3.5-flash",
          ["prompt"],
          None,
          {},
          gb.BatchConfig(enable_caching=False, retention_days=None),
          project="explicit-project",
          location="us-central1",
      )

    self.assertLen(outputs, 1)
    storage_cls.assert_called_once_with(project="explicit-project")


class BatchGemini4Test(parameterized.TestCase):
  """Tests for Gemini 4 thinking_config normalization and global buckets."""

  def setUp(self):
    super().setUp()
    self.mock_storage_cls = self.enter_context(
        mock.patch.object(gb.storage, "Client", autospec=True)
    )
    self.mock_storage_client = self.mock_storage_cls.return_value
    self.mock_bucket = self.mock_storage_client.bucket.return_value
    self.mock_blob = self.mock_bucket.blob.return_value

  @mock.patch.object(genai, "Client", autospec=True)
  def test_gemini_4_batch_serializes_default_thinking_and_uses_regional_bucket(
      self, mock_client_cls
  ):
    client = mock_client_cls.return_value
    client.vertexai = True
    client.batches.create.return_value = create_mock_batch_job()
    client.batches.get.return_value = create_mock_batch_job()
    self.mock_storage_client.create_bucket.return_value = self.mock_bucket
    self.mock_blob.download_as_text.side_effect = exceptions.NotFound("miss")
    output_blob = mock.create_autospec(gb.storage.Blob, instance=True)
    output_blob.name = f"output{gb._EXT_JSONL}"
    output_blob.open.return_value.__enter__.return_value = io.StringIO(
        _create_batch_response(0, {"extractions": []})
    )
    self.mock_bucket.list_blobs.return_value = [output_blob]
    uploaded = []

    def capture_upload(filename):
      with open(filename, encoding="utf-8") as stream:
        uploaded.extend(json.loads(line) for line in stream)

    self.mock_blob.upload_from_filename.side_effect = capture_upload

    model = gemini.GeminiLanguageModel(
        model_id="gemini-4-hydrogen",
        vertexai=True,
        project="test-project",
        batch={
            "enabled": True,
            "threshold": 1,
            "enable_caching": True,
            "retention_days": None,
        },
    )

    results = list(model.infer(["prompt"]))

    self.assertLen(results, 1)
    self.assertEqual(model.location, "global")
    self.assertLen(uploaded, 1)
    request = uploaded[0]["request"]
    self.assertEqual(
        request["generationConfig"]["thinkingConfig"],
        {"thinkingLevel": "LOW"},
    )
    self.mock_storage_client.create_bucket.assert_called_once_with(
        "langextract-test-project-us-central1-batch",
        location="us-central1",
    )
    self.assertEqual(
        self.mock_storage_client.bucket.call_args_list[0],
        mock.call("langextract-test-project-us-central1-batch"),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="global_lower",
          location="global",
          expected="us-central1",
      ),
      dict(
          testcase_name="global_upper",
          location="GLOBAL",
          expected="us-central1",
      ),
      dict(
          testcase_name="regional_passthrough",
          location="europe-west4",
          expected="europe-west4",
      ),
  )
  def test_resolve_bucket_location(self, location, expected):
    self.assertEqual(gb._resolve_bucket_location(location), expected)

  @parameterized.named_parameters(
      dict(
          testcase_name="snake_case_level",
          thinking_config={"thinking_level": "low"},
          expected={"thinkingLevel": "LOW"},
      ),
      dict(
          testcase_name="camel_case_level",
          thinking_config={"thinkingLevel": "medium"},
          expected={"thinkingLevel": "MEDIUM"},
      ),
      dict(
          testcase_name="typed_level",
          thinking_config=genai.types.ThinkingConfig(thinking_level="high"),
          expected={"thinkingLevel": "HIGH"},
      ),
      dict(
          testcase_name="snake_case_budget_and_thoughts",
          thinking_config={"thinking_budget": 0, "include_thoughts": False},
          expected={"includeThoughts": False, "thinkingBudget": 0},
      ),
  )
  def test_build_request_normalizes_thinking_config(
      self, thinking_config, expected
  ):
    request = gb._build_request(
        "prompt", None, {"thinking_config": thinking_config}
    )

    self.assertEqual(request["generationConfig"]["thinkingConfig"], expected)

  @parameterized.named_parameters(
      dict(testcase_name="empty_dict", thinking_config={}),
      dict(
          testcase_name="all_none_dict",
          thinking_config={"thinking_level": None},
      ),
      dict(
          testcase_name="empty_typed",
          thinking_config=genai.types.ThinkingConfig(),
      ),
      dict(testcase_name="none", thinking_config=None),
  )
  def test_build_request_omits_empty_thinking_config_and_generation_config(
      self, thinking_config
  ):
    request = gb._build_request(
        "prompt", None, {"thinking_config": thinking_config}
    )

    self.assertNotIn("generationConfig", request)

  @parameterized.named_parameters(
      dict(testcase_name="unknown_field", thinking_config={"unknown_key": 1}),
      dict(
          testcase_name="invalid_budget_type",
          thinking_config={"thinking_budget": "fast"},
      ),
      dict(testcase_name="wrong_type", thinking_config="low"),
  )
  def test_build_request_rejects_invalid_thinking_config(self, thinking_config):
    with self.assertRaisesRegex(
        core_exceptions.InferenceConfigError, "Invalid thinking_config"
    ):
      gb._build_request("prompt", None, {"thinking_config": thinking_config})

  def test_build_request_rejects_duplicate_thinking_config_keys(self):
    with self.assertRaisesRegex(
        core_exceptions.InferenceConfigError,
        "Specify only one of thinking_config or thinkingConfig",
    ):
      gb._build_request(
          "prompt",
          None,
          {
              "thinking_config": {"thinking_level": "low"},
              "thinkingConfig": {"thinkingLevel": "LOW"},
          },
      )

  @mock.patch.object(genai, "Client", autospec=True)
  def test_infer_batch_rejects_invalid_thinking_config_before_gcs(
      self, mock_client_cls
  ):
    client = mock_client_cls.return_value
    client.vertexai = True

    with self.assertRaisesRegex(
        core_exceptions.InferenceConfigError, "Invalid thinking_config"
    ):
      gb.infer_batch(
          client=client,
          model_id="gemini-4-hydrogen",
          prompts=["prompt"],
          schema_config=None,
          gen_config={"thinking_config": {"unknown_key": 1}},
          cfg=gb.BatchConfig(
              enabled=True,
              threshold=1,
              enable_caching=True,
              retention_days=None,
          ),
          project="test-project",
          location="global",
      )

    self.mock_storage_client.create_bucket.assert_not_called()
    client.batches.create.assert_not_called()

  @mock.patch.object(genai, "Client", autospec=True)
  def test_infer_batch_shares_cache_keys_across_thinking_config_spellings(
      self, mock_client_cls
  ):
    client = mock_client_cls.return_value
    client.vertexai = True
    seen_key_hashes = []

    def capture_get_multi(cache, key_data_list):
      seen_key_hashes.append(cache._compute_hash(key_data_list[0]))
      return {0: '{"extractions": []}'}

    cfg = gb.BatchConfig(
        enabled=True,
        threshold=1,
        enable_caching=True,
        retention_days=None,
    )
    configs = [
        {"temperature": 0.0, "thinking_config": {"thinking_level": "low"}},
        {"temperature": 0.0, "thinking_config": {"thinkingLevel": "LOW"}},
        {
            "temperature": 0.0,
            "thinking_config": genai.types.ThinkingConfig(thinking_level="low"),
        },
        {"temperature": 0.0, "thinkingConfig": {"thinking_level": "low"}},
    ]

    with mock.patch.object(
        gb.GCSBatchCache,
        "get_multi",
        autospec=True,
        side_effect=capture_get_multi,
    ):
      for gen_config in configs:
        gb.infer_batch(
            client=client,
            model_id="gemini-4-hydrogen",
            prompts=["prompt"],
            schema_config=None,
            gen_config=gen_config,
            cfg=cfg,
            project="test-project",
            location="global",
        )

    self.assertLen(set(seen_key_hashes), 1)

  @parameterized.named_parameters(
      dict(
          testcase_name="gen_config_dict",
          gen_config={"temperature": 0.0, "max_output_tokens": 1024},
          expected_hash=(
              "c5dda60c9105a78f5442b05b729d548d6d679670a66f44e36e42fb0aa1d0046b"
          ),
      ),
      dict(
          testcase_name="gen_config_none",
          gen_config=None,
          expected_hash=(
              "2053643fd97095fba48ccb65866e5968bab37ae9f57612bcd03decd384aa9bd3"
          ),
      ),
  )
  @mock.patch.object(genai, "Client", autospec=True)
  def test_infer_batch_cache_hash_pinned_without_thinking_config(
      self, mock_client_cls, gen_config, expected_hash
  ):
    client = mock_client_cls.return_value
    client.vertexai = True
    seen_hashes = []

    def capture_get_multi(cache, key_data_list):
      seen_hashes.append(cache._compute_hash(key_data_list[0]))
      return {0: '{"extractions": []}'}

    with mock.patch.object(
        gb.GCSBatchCache,
        "get_multi",
        autospec=True,
        side_effect=capture_get_multi,
    ):
      gb.infer_batch(
          client=client,
          model_id="gemini-3.5-flash",
          prompts=["Extract entities"],
          schema_config=None,
          gen_config=gen_config,
          cfg=gb.BatchConfig(
              enabled=True,
              threshold=1,
              enable_caching=True,
              retention_days=None,
          ),
          project="test-project",
          location="us-central1",
      )

    self.assertEqual(seen_hashes, [expected_hash])


if __name__ == "__main__":
  absltest.main()
