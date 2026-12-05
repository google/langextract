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

"""Tests for provider schema discovery and implementations."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import openai as openai_sdk
from openai.resources import chat as chat_resources
from openai.types import chat

from langextract import exceptions
from langextract import factory
from langextract import schema
import langextract as lx
from langextract.core import data
from langextract.core import schema as core_schema
from langextract.providers import gemini
from langextract.providers import ollama
from langextract.providers import openai
from langextract.providers import schemas


class ProviderSchemaDiscoveryTest(absltest.TestCase):
  """Tests for provider schema discovery via get_schema_class()."""

  def test_gemini_returns_gemini_schema(self):
    """Test that GeminiLanguageModel returns GeminiSchema."""
    schema_class = gemini.GeminiLanguageModel.get_schema_class()
    self.assertEqual(
        schema_class,
        schemas.gemini.GeminiSchema,
        msg="GeminiLanguageModel should return GeminiSchema class",
    )

  def test_ollama_returns_format_mode_schema(self):
    """Test that OllamaLanguageModel returns FormatModeSchema."""
    schema_class = ollama.OllamaLanguageModel.get_schema_class()
    self.assertEqual(
        schema_class,
        schema.FormatModeSchema,
        msg="OllamaLanguageModel should return FormatModeSchema class",
    )

  def test_openai_returns_openai_schema(self):
    """OpenAILanguageModel advertises OpenAISchema support."""
    schema_class = openai.OpenAILanguageModel.get_schema_class()
    self.assertIs(
        schema_class,
        schemas.openai.OpenAISchema,
        msg="OpenAILanguageModel should return OpenAISchema class",
    )


class FormatModeSchemaTest(absltest.TestCase):
  """Tests for FormatModeSchema implementation."""

  def test_from_examples_ignores_examples(self):
    """Test that FormatModeSchema ignores examples and returns JSON mode."""
    examples_data = [
        data.ExampleData(
            text="Test text",
            extractions=[
                data.Extraction(
                    extraction_class="test_class",
                    extraction_text="test extraction",
                    attributes={"key": "value"},
                )
            ],
        )
    ]

    test_schema = schema.FormatModeSchema.from_examples(examples_data)
    self.assertEqual(
        test_schema._format,
        "json",
        msg="FormatModeSchema should default to JSON format",
    )

  def test_to_provider_config_returns_format(self):
    """Test that to_provider_config returns format parameter."""
    examples_data = []
    test_schema = schema.FormatModeSchema.from_examples(examples_data)

    provider_config = test_schema.to_provider_config()

    self.assertEqual(
        provider_config,
        {"format": "json"},
        msg="Provider config should contain format: json",
    )

  def test_requires_raw_output_returns_true(self):
    """Test that FormatModeSchema requires raw output for JSON."""
    examples_data = []
    test_schema = schema.FormatModeSchema.from_examples(examples_data)

    self.assertTrue(
        test_schema.requires_raw_output,
        msg="FormatModeSchema with JSON should require raw output",
    )

  def test_different_examples_same_output(self):
    """Test that different examples produce the same schema for Ollama."""
    examples1 = [
        data.ExampleData(
            text="Text 1",
            extractions=[
                data.Extraction(
                    extraction_class="class1", extraction_text="text1"
                )
            ],
        )
    ]

    examples2 = [
        data.ExampleData(
            text="Text 2",
            extractions=[
                data.Extraction(
                    extraction_class="class2",
                    extraction_text="text2",
                    attributes={"attr": "value"},
                )
            ],
        )
    ]

    schema1 = schema.FormatModeSchema.from_examples(examples1)
    schema2 = schema.FormatModeSchema.from_examples(examples2)

    # Examples are ignored by FormatModeSchema
    self.assertEqual(
        schema1.to_provider_config(),
        schema2.to_provider_config(),
        msg="Different examples should produce same config for Ollama",
    )


class OllamaFormatParameterTest(absltest.TestCase):
  """Tests for Ollama format parameter handling."""

  def test_ollama_json_format_in_request_payload(self):
    """Test that JSON format is passed to Ollama API by default."""
    with mock.patch("requests.post", autospec=True) as mock_post:
      mock_response = mock.Mock(spec=["status_code", "json"])
      mock_response.status_code = 200
      mock_response.json.return_value = {"response": '{"test": "value"}'}
      mock_post.return_value = mock_response

      model = ollama.OllamaLanguageModel(
          model_id="test-model",
          format_type=data.FormatType.JSON,
      )

      list(model.infer(["Test prompt"]))

      mock_post.assert_called_once()
      call_kwargs = mock_post.call_args[1]
      payload = call_kwargs["json"]

      self.assertEqual(payload["format"], "json", msg="Format should be json")
      self.assertEqual(
          payload["model"], "test-model", msg="Model ID should match"
      )
      self.assertEqual(
          payload["prompt"], "Test prompt", msg="Prompt should match"
      )
      self.assertFalse(payload["stream"], msg="Stream should be False")

  def test_ollama_default_format_is_json(self):
    """Test that JSON is the default format when not specified."""
    with mock.patch("requests.post", autospec=True) as mock_post:
      mock_response = mock.Mock(spec=["status_code", "json"])
      mock_response.status_code = 200
      mock_response.json.return_value = {"response": '{"test": "value"}'}
      mock_post.return_value = mock_response

      model = ollama.OllamaLanguageModel(model_id="test-model")

      list(model.infer(["Test prompt"]))

      mock_post.assert_called_once()
      call_kwargs = mock_post.call_args[1]
      payload = call_kwargs["json"]

      self.assertEqual(
          payload["format"], "json", msg="Default format should be json"
      )

  def test_extract_with_ollama_passes_json_format(self):
    """Test that lx.extract() correctly passes JSON format to Ollama API."""
    with mock.patch("requests.post", autospec=True) as mock_post:
      mock_response = mock.Mock(spec=["status_code", "json"])
      mock_response.status_code = 200
      mock_response.json.return_value = {
          "response": (
              '{"extractions": [{"extraction_class": "test", "extraction_text":'
              ' "example"}]}'
          )
      }
      mock_post.return_value = mock_response

      # Mock the registry to return OllamaLanguageModel
      with mock.patch(
          "langextract.providers.registry.resolve", autospec=True
      ) as mock_resolve:
        mock_resolve.return_value = ollama.OllamaLanguageModel

        examples = [
            data.ExampleData(
                text="Sample text",
                extractions=[
                    data.Extraction(
                        extraction_class="test",
                        extraction_text="sample",
                    )
                ],
            )
        ]

        result = lx.extract(
            text_or_documents="Test document",
            prompt_description="Extract test information",
            examples=examples,
            model_id="gemma2:2b",
            model_url="http://localhost:11434",
            format_type=data.FormatType.JSON,
            use_schema_constraints=True,
        )

        mock_post.assert_called()

        last_call = mock_post.call_args_list[-1]
        payload = last_call[1]["json"]

        self.assertEqual(
            payload["format"],
            "json",
            msg="Format should be json in extract() call",
        )
        self.assertEqual(
            payload["model"], "gemma2:2b", msg="Model ID should match"
        )

        self.assertIsNotNone(result)
        self.assertIsInstance(result, data.AnnotatedDocument)

  def test_extract_with_ollama_passes_think_parameter(self):
    """Test that lx.extract() passes Ollama think parameter correctly."""
    with mock.patch("requests.post", autospec=True) as mock_post:
      mock_response = mock.Mock(spec=["status_code", "json"])
      mock_response.status_code = 200
      mock_response.json.return_value = {
          "response": (
              '{"extractions": [{"extraction_class": "test", "extraction_text":'
              ' "example"}]}'
          )
      }
      mock_post.return_value = mock_response

      with mock.patch(
          "langextract.providers.registry.resolve", autospec=True
      ) as mock_resolve:
        mock_resolve.return_value = ollama.OllamaLanguageModel

        examples = [
            data.ExampleData(
                text="Sample text",
                extractions=[
                    data.Extraction(
                        extraction_class="test",
                        extraction_text="sample",
                    )
                ],
            )
        ]

        lx.extract(
            text_or_documents="Test document",
            prompt_description="Extract test information",
            examples=examples,
            model_id="gemma2:2b",
            model_url="http://localhost:11434",
            format_type=data.FormatType.JSON,
            language_model_params={"think": True},
            use_schema_constraints=True,
        )

        mock_post.assert_called()

        last_call = mock_post.call_args_list[-1]
        payload = last_call[1]["json"]

        self.assertIs(
            payload["think"],
            True,
            msg="think should be top-level in the Ollama request",
        )
        self.assertNotIn(
            "think",
            payload["options"],
            msg="think should not be passed inside Ollama options",
        )


class OllamaYAMLOverrideTest(absltest.TestCase):
  """Tests for Ollama YAML format override behavior."""

  def test_ollama_yaml_format_in_request_payload(self):
    """Test that YAML format override appears in Ollama request payload."""
    with mock.patch("requests.post", autospec=True) as mock_post:
      mock_response = mock.Mock(spec=["status_code", "json"])
      mock_response.status_code = 200
      mock_response.json.return_value = {"response": '{"extractions": []}'}
      mock_post.return_value = mock_response

      model = ollama.OllamaLanguageModel(model_id="gemma2:2b", format="yaml")

      list(model.infer(["Test prompt"]))

      mock_post.assert_called_once()
      call_kwargs = mock_post.call_args[1]
      self.assertIn(
          "json", call_kwargs, msg="Request should use json parameter"
      )
      payload = call_kwargs["json"]
      self.assertIn("format", payload, msg="Payload should contain format key")
      self.assertEqual(payload["format"], "yaml", msg="Format should be yaml")

  def test_yaml_override_sets_fence_output_true(self):
    """Test that overriding to YAML format sets fence_output to True."""

    examples_data = [
        data.ExampleData(
            text="Test text",
            extractions=[
                data.Extraction(
                    extraction_class="test_class",
                    extraction_text="test extraction",
                )
            ],
        )
    ]

    with mock.patch("requests.post", autospec=True) as mock_post:
      mock_response = mock.Mock(spec=["status_code", "json"])
      mock_response.status_code = 200
      mock_response.json.return_value = {"response": '{"extractions": []}'}
      mock_post.return_value = mock_response

      with mock.patch(
          "langextract.providers.registry.resolve", autospec=True
      ) as mock_resolve:
        mock_resolve.return_value = ollama.OllamaLanguageModel

        config = factory.ModelConfig(
            model_id="gemma2:2b",
            provider_kwargs={"format": "yaml"},
        )

        model = factory.create_model(
            config=config,
            examples=examples_data,
            use_schema_constraints=True,
            fence_output=None,  # Let it be computed
        )

        self.assertTrue(
            model.requires_fence_output, msg="YAML format should require fences"
        )

  def test_json_format_keeps_fence_output_false(self):
    """Test that JSON format keeps fence_output False."""

    examples_data = [
        data.ExampleData(
            text="Test text",
            extractions=[
                data.Extraction(
                    extraction_class="test_class",
                    extraction_text="test extraction",
                )
            ],
        )
    ]

    with mock.patch("requests.post", autospec=True) as mock_post:
      mock_response = mock.Mock(spec=["status_code", "json"])
      mock_response.status_code = 200
      mock_response.json.return_value = {"response": '{"extractions": []}'}
      mock_post.return_value = mock_response

      with mock.patch(
          "langextract.providers.registry.resolve", autospec=True
      ) as mock_resolve:
        mock_resolve.return_value = ollama.OllamaLanguageModel

        config = factory.ModelConfig(
            model_id="gemma2:2b",
            provider_kwargs={"format": "json"},
        )

        model = factory.create_model(
            config=config,
            examples=examples_data,
            use_schema_constraints=True,
            fence_output=None,  # Let it be computed
        )

        self.assertFalse(
            model.requires_fence_output,
            msg="JSON format should not require fences",
        )


class GeminiSchemaProviderIntegrationTest(absltest.TestCase):
  """Tests for GeminiSchema provider integration."""

  def test_gemini_schema_to_provider_config(self):
    """Test that GeminiSchema.to_provider_config includes response_schema."""
    examples_data = [
        data.ExampleData(
            text="Patient has diabetes",
            extractions=[
                data.Extraction(
                    extraction_class="condition",
                    extraction_text="diabetes",
                    attributes={"severity": "moderate"},
                )
            ],
        )
    ]

    gemini_schema = schemas.gemini.GeminiSchema.from_examples(examples_data)
    provider_config = gemini_schema.to_provider_config()

    self.assertIn(
        "response_schema",
        provider_config,
        msg="GeminiSchema config should contain response_schema",
    )
    self.assertIsInstance(
        provider_config["response_schema"],
        dict,
        msg="response_schema should be a dictionary",
    )
    self.assertIn(
        "properties",
        provider_config["response_schema"],
        msg="response_schema should contain properties field",
    )

    self.assertIn(
        "response_mime_type",
        provider_config,
        msg="GeminiSchema config should contain response_mime_type",
    )
    self.assertEqual(
        provider_config["response_mime_type"],
        "application/json",
        msg="response_mime_type should be application/json",
    )

  def test_gemini_requires_raw_output(self):
    """Test that GeminiSchema requires raw output."""
    examples_data = []
    gemini_schema = schemas.gemini.GeminiSchema.from_examples(examples_data)
    self.assertTrue(
        gemini_schema.requires_raw_output,
        msg="GeminiSchema should require raw output",
    )

  def test_gemini_rejects_yaml_with_schema(self):
    """Test that Gemini raises error when YAML format is used with schema."""

    examples_data = [
        data.ExampleData(
            text="Test",
            extractions=[
                data.Extraction(
                    extraction_class="test",
                    extraction_text="test text",
                )
            ],
        )
    ]
    test_schema = schemas.gemini.GeminiSchema.from_examples(examples_data)

    with mock.patch("google.genai.Client", autospec=True):
      model = gemini.GeminiLanguageModel(
          model_id="gemini-3.5-flash",
          api_key="test_key",
          format_type=data.FormatType.YAML,
      )
      model.apply_schema(test_schema)

      prompt = "Test prompt"
      config = {"temperature": 0.5}
      with self.assertRaises(exceptions.InferenceRuntimeError) as cm:
        _ = model._process_single_prompt(prompt, config)

      self.assertIn(
          "only supports JSON format",
          str(cm.exception),
          msg="Error should mention JSON-only constraint",
      )

  def test_gemini_forwards_schema_to_genai_client(self):
    """Test that GeminiLanguageModel forwards schema config to genai client."""

    examples_data = [
        data.ExampleData(
            text="Test",
            extractions=[
                data.Extraction(
                    extraction_class="test",
                    extraction_text="test text",
                )
            ],
        )
    ]
    test_schema = schemas.gemini.GeminiSchema.from_examples(examples_data)

    with mock.patch("google.genai.Client", autospec=True) as mock_client:
      mock_model_instance = mock.Mock(spec=["return_value"])
      mock_client.return_value.models.generate_content = mock_model_instance
      mock_model_instance.return_value.text = '{"extractions": []}'

      model = gemini.GeminiLanguageModel(
          model_id="gemini-3.5-flash",
          api_key="test_key",
          response_schema=test_schema.schema_dict,
          response_mime_type="application/json",
      )

      prompt = "Test prompt"
      config = {"temperature": 0.5}
      _ = model._process_single_prompt(prompt, config)

      mock_model_instance.assert_called_once()
      call_kwargs = mock_model_instance.call_args[1]
      self.assertIn(
          "config",
          call_kwargs,
          msg="genai.generate_content should receive config parameter",
      )
      self.assertIn(
          "response_schema",
          call_kwargs["config"],
          msg="Config should contain response_schema from GeminiSchema",
      )
      self.assertIn(
          "response_mime_type",
          call_kwargs["config"],
          msg="Config should contain response_mime_type",
      )
      self.assertEqual(
          call_kwargs["config"]["response_mime_type"],
          "application/json",
          msg="response_mime_type should be application/json",
      )

  def test_gemini_doesnt_forward_non_api_kwargs(self):
    """Test that GeminiLanguageModel doesn't forward non-API kwargs to genai."""

    with mock.patch("google.genai.Client", autospec=True) as mock_client:
      mock_model_instance = mock.Mock(spec=["return_value"])
      mock_client.return_value.models.generate_content = mock_model_instance
      mock_model_instance.return_value.text = '{"extractions": []}'

      model = gemini.GeminiLanguageModel(
          model_id="gemini-3.5-flash",
          api_key="test_key",
          max_workers=5,
          response_schema={"test": "schema"},  # API parameter
      )

      prompt = "Test prompt"
      config = {"temperature": 0.5}
      _ = model._process_single_prompt(prompt, config)

      mock_model_instance.assert_called_once()
      call_kwargs = mock_model_instance.call_args[1]

      self.assertNotIn(
          "max_workers",
          call_kwargs["config"],
          msg="max_workers should not be forwarded to genai API config",
      )

      self.assertIn(
          "response_schema",
          call_kwargs["config"],
          msg="response_schema should be forwarded to genai API config",
      )


class SchemaShimTest(absltest.TestCase):
  """Tests for backward compatibility shims in schema module."""

  def test_constraint_types_import(self):
    """Test that Constraint and ConstraintType can be imported."""
    from langextract import schema as lx_schema  # pylint: disable=reimported,import-outside-toplevel

    constraint = lx_schema.Constraint()
    self.assertEqual(
        constraint.constraint_type,
        lx_schema.ConstraintType.NONE,
        msg="Default Constraint should have type NONE",
    )

    self.assertEqual(
        lx_schema.ConstraintType.NONE.value,
        "none",
        msg="ConstraintType.NONE should have value 'none'",
    )

  def test_provider_schema_imports(self):
    """Test that provider schemas can be imported from schema module."""
    from langextract import schema as lx_schema  # pylint: disable=reimported,import-outside-toplevel

    # Backward compatibility: re-exported from providers.schemas.gemini
    self.assertTrue(
        hasattr(lx_schema, "GeminiSchema"),
        msg=(
            "GeminiSchema should be importable from schema module for backward"
            " compatibility"
        ),
    )


class ApplyOutputSchemaTest(absltest.TestCase):
  """Tests for BaseLanguageModel.apply_output_schema across providers."""

  def setUp(self):
    super().setUp()
    self.output_schema = schema.extractions_schema(
        schema.extraction_item_schema("condition")
    )

  def test_gemini_output_schema_reaches_generate_config(self):
    with mock.patch("google.genai.Client", autospec=True) as mock_client:
      mock_generate = mock.Mock(spec=["return_value"])
      mock_client.return_value.models.generate_content = mock_generate
      mock_generate.return_value.text = '{"extractions": []}'

      model = gemini.GeminiLanguageModel(
          model_id="gemini-3.5-flash", api_key="test_key"
      )
      model.apply_output_schema(self.output_schema)
      list(model.infer(["Test prompt"]))

      config = mock_generate.call_args[1]["config"]
      self.assertEqual(config["response_json_schema"], self.output_schema)
      self.assertEqual(config["response_mime_type"], "application/json")

  def test_openai_output_schema_reaches_response_format(self):
    with mock.patch("openai.OpenAI", autospec=True) as mock_client_cls:
      mock_client = mock.Mock()
      mock_client_cls.return_value = mock_client
      mock_response = mock.Mock()
      mock_response.choices = [
          mock.Mock(
              message=mock.Mock(content='{"extractions": []}', refusal=None),
              finish_reason="stop",
          )
      ]
      mock_client.chat.completions.create.return_value = mock_response

      model = openai.OpenAILanguageModel(model_id="gpt-4o", api_key="test_key")
      model.apply_output_schema(self.output_schema)
      list(model.infer(["Test prompt"]))

      call_kwargs = mock_client.chat.completions.create.call_args.kwargs
      response_format = call_kwargs["response_format"]
      self.assertEqual(response_format["type"], "json_schema")
      self.assertEqual(
          response_format["json_schema"]["schema"], self.output_schema
      )

  def test_ollama_apply_output_schema_raises(self):
    model = ollama.OllamaLanguageModel(model_id="gemma2:2b")

    with self.assertRaisesRegex(
        exceptions.InferenceConfigError, "does not support output_schema"
    ):
      model.apply_output_schema(self.output_schema)

  def test_apply_output_schema_rejects_conflicting_schema_kwargs(self):
    with mock.patch("google.genai.Client", autospec=True):
      model = gemini.GeminiLanguageModel(
          model_id="gemini-3.5-flash",
          api_key="test_key",
          response_schema={"type": "object"},
      )

      with self.assertRaisesRegex(
          exceptions.InferenceConfigError, "response_schema"
      ):
        model.apply_output_schema(self.output_schema)

  def test_apply_output_schema_is_idempotent_for_same_schema(self):
    with mock.patch("google.genai.Client", autospec=True):
      model = gemini.GeminiLanguageModel(
          model_id="gemini-3.5-flash", api_key="test_key"
      )

      model.apply_output_schema(self.output_schema)
      model.apply_output_schema(self.output_schema)

      self.assertTrue(model.schema.from_output_schema)

  def test_apply_output_schema_rejects_different_schema(self):
    with mock.patch("google.genai.Client", autospec=True):
      model = gemini.GeminiLanguageModel(
          model_id="gemini-3.5-flash", api_key="test_key"
      )
      model.apply_output_schema(self.output_schema)

      other_schema = schema.extractions_schema(
          schema.extraction_item_schema("medication")
      )
      with self.assertRaisesRegex(
          exceptions.InferenceConfigError, "already has a schema"
      ):
        model.apply_output_schema(other_schema)

  def test_apply_output_schema_rejects_constructor_gemini_schema(self):
    with mock.patch("google.genai.Client", autospec=True):
      example_schema = schemas.gemini.GeminiSchema(
          _schema_dict={"type": "object", "properties": {}}
      )
      model = gemini.GeminiLanguageModel(
          model_id="gemini-3.5-flash",
          api_key="test_key",
          gemini_schema=example_schema,
      )

      with self.assertRaisesRegex(
          exceptions.InferenceConfigError, "already has a schema"
      ):
        model.apply_output_schema(self.output_schema)


class OpenAINoContentResponseTest(parameterized.TestCase):
  """Responses without content must raise, not report empty success (#491)."""

  def setUp(self):
    super().setUp()
    mock_client_cls = self.enter_context(
        mock.patch.object(openai_sdk, "OpenAI", autospec=True)
    )
    mock_client = mock_client_cls.return_value
    mock_client.chat = chat_resources.Chat(mock_client)
    self.mock_create = self.enter_context(
        mock.patch.object(chat_resources.Completions, "create", autospec=True)
    )
    self.model = openai.OpenAILanguageModel(
        model_id="gpt-4o", api_key="test_key"
    )

  def test_content_returns_scored_output(self):
    self.mock_create.return_value.choices = [
        mock.Mock(
            message=mock.Mock(content='{"ok": 1}', refusal=None),
            finish_reason="stop",
        )
    ]

    result = self.model._process_single_prompt("prompt", {})

    self.assertEqual(result.output, '{"ok": 1}')
    self.assertEqual(result.score, 1.0)

  def test_refusal_raises_with_refusal_message(self):
    self.mock_create.return_value.choices = [
        mock.Mock(
            message=mock.Mock(content=None, refusal="I can't help with that."),
            finish_reason="stop",
        )
    ]

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError,
        "OpenAI refused the request: I can't help with that.",
    ) as cm:
      self.model._process_single_prompt("prompt", {})

    self.assertEqual(cm.exception.provider, "OpenAI")

  def test_refusal_with_content_still_raises(self):
    self.mock_create.return_value.choices = [
        mock.Mock(
            message=mock.Mock(content="partial", refusal="Request refused"),
            finish_reason="stop",
        )
    ]

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError,
        "OpenAI refused the request: Request refused",
    ):
      self.model._process_single_prompt("prompt", {})

  @parameterized.named_parameters(
      dict(
          testcase_name="none_content_filter",
          content=None,
          finish_reason="content_filter",
      ),
      dict(
          testcase_name="empty_content_filter",
          content="",
          finish_reason="content_filter",
      ),
      dict(
          testcase_name="none_tool_call",
          content=None,
          finish_reason="tool_calls",
      ),
      dict(
          testcase_name="empty_tool_call",
          content="",
          finish_reason="tool_calls",
      ),
      dict(
          testcase_name="none_unknown_finish_reason",
          content=None,
          finish_reason="future_reason",
      ),
      dict(
          testcase_name="empty_unknown_finish_reason",
          content="",
          finish_reason="future_reason",
      ),
  )
  def test_missing_content_raises_with_finish_reason(
      self, content, finish_reason
  ):
    self.mock_create.return_value.choices = [
        mock.Mock(
            message=mock.Mock(content=content, refusal=None),
            finish_reason=finish_reason,
        )
    ]

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError,
        rf"no message content \(finish_reason={finish_reason}\)",
    ):
      self.model._process_single_prompt("prompt", {})

  @parameterized.named_parameters(
      dict(testcase_name="none_content", content=None),
      dict(testcase_name="empty_content", content=""),
  )
  def test_exhausted_budget_raises_with_hint(self, content):
    self.mock_create.return_value.choices = [
        mock.Mock(
            message=mock.Mock(content=content, refusal=None),
            finish_reason="length",
        )
    ]

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError,
        r"finish_reason=length.*max_output_tokens",
    ):
      self.model._process_single_prompt("prompt", {})

  def test_empty_content_with_normal_stop_passes_through(self):
    self.mock_create.return_value.choices = [
        mock.Mock(
            message=mock.Mock(content="", refusal=None),
            finish_reason="stop",
        )
    ]

    result = self.model._process_single_prompt("prompt", {})

    self.assertEqual(result.output, "")

  def test_no_choices_raises(self):
    self.mock_create.return_value.choices = []

    with self.assertRaisesRegex(exceptions.InferenceRuntimeError, "no choices"):
      self.model._process_single_prompt("prompt", {})

  def test_no_content_error_is_not_rewrapped(self):
    self.mock_create.return_value.choices = [
        mock.Mock(
            message=mock.Mock(content=None, refusal=None),
            finish_reason=None,
        )
    ]

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError, r"^OpenAI response contained"
    ):
      self.model._process_single_prompt("prompt", {})

  def test_parallel_infer_preserves_no_content_error(self):
    self.mock_create.return_value.choices = [
        mock.Mock(
            message=mock.Mock(content=None, refusal=None),
            finish_reason="content_filter",
        )
    ]
    model = openai.OpenAILanguageModel(
        model_id="gpt-4o", api_key="test_key", max_workers=2
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError,
        r"^OpenAI response contained no message content",
    ) as cm:
      list(model.infer(["prompt one", "prompt two"]))

    self.assertEqual(cm.exception.provider, "OpenAI")

  @parameterized.named_parameters(
      dict(testcase_name="sequential", max_workers=1),
      dict(testcase_name="parallel", max_workers=2),
  )
  def test_extract_propagates_refusal(self, max_workers):
    self.mock_create.return_value = chat.ChatCompletion(
        id="test-completion",
        created=0,
        model="gpt-4o",
        object="chat.completion",
        choices=[
            chat.chat_completion.Choice(
                index=0,
                finish_reason="stop",
                message=chat.ChatCompletionMessage(
                    role="assistant", content=None, refusal="Request refused"
                ),
            )
        ],
    )
    examples = [
        data.ExampleData(
            text="Alice lives in Paris.",
            extractions=[
                data.Extraction(
                    extraction_class="person", extraction_text="Alice"
                )
            ],
        )
    ]
    model = openai.OpenAILanguageModel(
        model_id="gpt-4o", api_key="test_key", max_workers=max_workers
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError,
        r"^OpenAI refused the request: Request refused",
    ) as cm:
      lx.extract(
          text_or_documents="Alice lives in Paris. Bob lives in London.",
          prompt_description="Extract person names.",
          examples=examples,
          model=model,
          use_schema_constraints=False,
          max_char_buffer=24,
          batch_length=2,
          max_workers=max_workers,
          show_progress=False,
      )

    self.assertEqual(cm.exception.provider, "OpenAI")
    self.assertEqual(self.mock_create.call_count, max_workers)


class FormatModeSchemaSyncTest(parameterized.TestCase):
  """Tests FormatModeSchema sync when format_type overrides format defaults."""

  @parameterized.named_parameters(
      dict(
          testcase_name="format_type_yaml_overrides_default_json_format",
          kwargs={"format": "json", "format_type": data.FormatType.YAML},
          expected_format_type=data.FormatType.YAML,
          expected_format_str="yaml",
          expected_raw_output=False,
      ),
      dict(
          testcase_name="format_type_json_overrides_yaml_format",
          kwargs={"format": "yaml", "format_type": data.FormatType.JSON},
          expected_format_type=data.FormatType.JSON,
          expected_format_str="json",
          expected_raw_output=True,
      ),
      dict(
          testcase_name="string_format_type_yaml_overrides_json_format",
          kwargs={"format": "json", "format_type": "yaml"},
          expected_format_type=data.FormatType.YAML,
          expected_format_str="yaml",
          expected_raw_output=False,
      ),
      dict(
          testcase_name="string_format_type_json_overrides_yaml_format",
          kwargs={"format": "yaml", "format_type": "json"},
          expected_format_type=data.FormatType.JSON,
          expected_format_str="json",
          expected_raw_output=True,
      ),
      dict(
          testcase_name="none_format_type_preserves_format_yaml",
          kwargs={"format": "yaml", "format_type": None},
          expected_format_type=data.FormatType.YAML,
          expected_format_str="yaml",
          expected_raw_output=False,
      ),
      dict(
          testcase_name="none_format_type_preserves_format_json",
          kwargs={"format": "json", "format_type": None},
          expected_format_type=data.FormatType.JSON,
          expected_format_str="json",
          expected_raw_output=True,
      ),
      dict(
          testcase_name=(
              "none_format_type_without_format_preserves_default_json"
          ),
          kwargs={"format_type": None},
          expected_format_type=data.FormatType.JSON,
          expected_format_str="json",
          expected_raw_output=True,
      ),
  )
  def test_sync_with_provider_kwargs_precedence(
      self,
      kwargs,
      expected_format_type,
      expected_format_str,
      expected_raw_output,
  ):
    schema_obj = core_schema.FormatModeSchema()
    mutable_kwargs = dict(kwargs)

    schema_obj.sync_with_provider_kwargs(mutable_kwargs)

    self.assertEqual(schema_obj.format_type, expected_format_type)
    self.assertEqual(schema_obj.requires_raw_output, expected_raw_output)
    self.assertEqual(
        schema_obj.to_provider_config(), {"format": expected_format_str}
    )
    if kwargs.get("format_type") is not None:
      self.assertEqual(mutable_kwargs["format_type"], expected_format_type)
    if isinstance(kwargs.get("format"), (data.FormatType, str)):
      self.assertEqual(mutable_kwargs["format"], expected_format_str)

  def test_init_with_none_defaults_to_json(self):
    schema_obj = core_schema.FormatModeSchema(None)

    self.assertEqual(schema_obj.format_type, data.FormatType.JSON)
    self.assertEqual(schema_obj.to_provider_config(), {"format": "json"})
    self.assertTrue(schema_obj.requires_raw_output)

  def test_init_with_invalid_string_raises_value_error(self):
    with self.assertRaises(ValueError):
      core_schema.FormatModeSchema("xml")

  @parameterized.named_parameters(
      dict(testcase_name="dict_value", invalid_value={"type": "object"}),
      dict(testcase_name="int_value", invalid_value=123),
  )
  def test_init_with_non_string_non_enum_raises_type_error(self, invalid_value):
    with self.assertRaises(TypeError):
      core_schema.FormatModeSchema(invalid_value)

  def test_sync_with_invalid_format_type_raises_type_error(self):
    schema_obj = core_schema.FormatModeSchema()

    with self.assertRaises(TypeError):
      schema_obj.sync_with_provider_kwargs({"format_type": {"type": "object"}})

  def test_sync_preserves_dict_format_without_format_type(self):
    json_schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
    }
    schema_obj = core_schema.FormatModeSchema()
    mutable_kwargs = {"format": json_schema}

    schema_obj.sync_with_provider_kwargs(mutable_kwargs)

    self.assertEqual(schema_obj.format_type, data.FormatType.JSON)
    self.assertTrue(schema_obj.requires_raw_output)
    self.assertIs(mutable_kwargs["format"], json_schema)

  def test_sync_preserves_dict_format_with_string_format_type_json(self):
    json_schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
    }
    schema_obj = core_schema.FormatModeSchema()
    mutable_kwargs = {"format": json_schema, "format_type": "json"}

    schema_obj.sync_with_provider_kwargs(mutable_kwargs)

    self.assertEqual(schema_obj.format_type, data.FormatType.JSON)
    self.assertTrue(schema_obj.requires_raw_output)
    self.assertEqual(mutable_kwargs["format_type"], data.FormatType.JSON)
    self.assertIs(mutable_kwargs["format"], json_schema)

  def test_sync_preserves_legacy_custom_string_format(self):
    schema_obj = core_schema.FormatModeSchema()
    mutable_kwargs = {"format": "custom"}

    schema_obj.sync_with_provider_kwargs(mutable_kwargs)

    self.assertEqual(schema_obj.format_type, data.FormatType.YAML)
    self.assertFalse(schema_obj.requires_raw_output)
    self.assertEqual(schema_obj.to_provider_config(), {"format": "custom"})

  @parameterized.named_parameters(
      dict(
          testcase_name="enum_json",
          format_type=data.FormatType.JSON,
          expected_format_type=data.FormatType.JSON,
          expected_payload_format="json",
          expected_fence_output=False,
      ),
      dict(
          testcase_name="enum_yaml",
          format_type=data.FormatType.YAML,
          expected_format_type=data.FormatType.YAML,
          expected_payload_format="yaml",
          expected_fence_output=True,
      ),
      dict(
          testcase_name="string_json_lower",
          format_type="json",
          expected_format_type=data.FormatType.JSON,
          expected_payload_format="json",
          expected_fence_output=False,
      ),
      dict(
          testcase_name="string_json_upper",
          format_type="JSON",
          expected_format_type=data.FormatType.JSON,
          expected_payload_format="json",
          expected_fence_output=False,
      ),
      dict(
          testcase_name="string_yaml_lower",
          format_type="yaml",
          expected_format_type=data.FormatType.YAML,
          expected_payload_format="yaml",
          expected_fence_output=True,
      ),
      dict(
          testcase_name="string_yaml_upper",
          format_type="YAML",
          expected_format_type=data.FormatType.YAML,
          expected_payload_format="yaml",
          expected_fence_output=True,
      ),
  )
  def test_factory_create_model_and_ollama_infer_format_type_sync(
      self,
      format_type,
      expected_format_type,
      expected_payload_format,
      expected_fence_output,
  ):
    examples = [
        data.ExampleData(
            text="Bob met Carol.",
            extractions=[
                data.Extraction(
                    extraction_class="person", extraction_text="Bob"
                )
            ],
        )
    ]

    with mock.patch("requests.post", autospec=True) as mock_post:
      mock_response = mock.Mock(spec=["status_code", "json"])
      mock_response.status_code = 200
      mock_response.json.return_value = {"response": '{"extractions": []}'}
      mock_post.return_value = mock_response

      model = factory.create_model(
          factory.ModelConfig(
              model_id="gemma2:2b",
              provider_kwargs={"format_type": format_type},
          ),
          examples=examples,
          use_schema_constraints=True,
          fence_output=None,
      )

      self.assertEqual(model.format_type, expected_format_type)
      self.assertIsNotNone(model.schema)
      self.assertEqual(model.schema.format_type, expected_format_type)
      self.assertEqual(model.requires_fence_output, expected_fence_output)

      list(model.infer(["Test prompt"]))
      mock_post.assert_called_once()
      payload = mock_post.call_args.kwargs["json"]
      self.assertEqual(payload["format"], expected_payload_format)

  def test_factory_create_model_with_format_type_yaml_sets_fence_output_true(
      self,
  ):
    examples = [
        data.ExampleData(
            text="Bob met Carol.",
            extractions=[
                data.Extraction(
                    extraction_class="person", extraction_text="Bob"
                )
            ],
        )
    ]

    model = factory.create_model(
        factory.ModelConfig(
            model_id="gemma2:2b",
            provider_kwargs={"format_type": data.FormatType.YAML},
        ),
        examples=examples,
        use_schema_constraints=True,
        fence_output=None,
    )

    self.assertEqual(model.format_type, data.FormatType.YAML)
    self.assertTrue(model.requires_fence_output)
    self.assertIsNotNone(model.schema)
    self.assertEqual(model.schema.format_type, data.FormatType.YAML)
    self.assertFalse(model.schema.requires_raw_output)
    self.assertEqual(model.schema.to_provider_config(), {"format": "yaml"})

  def test_factory_create_model_format_type_json_overrides_format_yaml(self):
    examples = [
        data.ExampleData(
            text="Bob met Carol.",
            extractions=[
                data.Extraction(
                    extraction_class="person", extraction_text="Bob"
                )
            ],
        )
    ]

    model = factory.create_model(
        factory.ModelConfig(
            model_id="gemma2:2b",
            provider_kwargs={
                "format": "yaml",
                "format_type": data.FormatType.JSON,
            },
        ),
        examples=examples,
        use_schema_constraints=True,
        fence_output=None,
    )

    self.assertEqual(model.format_type, data.FormatType.JSON)
    self.assertFalse(model.requires_fence_output)
    self.assertTrue(model.schema.requires_raw_output)

  @mock.patch("requests.post", autospec=True)
  def test_extract_ollama_yaml_uses_fences_and_parses_fenced_response(
      self, mock_post
  ):
    mock_response = mock.Mock(spec=["status_code", "json"])
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": (
            "Here are the extractions:\n"
            "```yaml\n"
            "extractions:\n"
            "- person: Alice\n"
            "```"
        )
    }
    mock_post.return_value = mock_response

    examples = [
        data.ExampleData(
            text="Bob met Carol.",
            extractions=[
                data.Extraction(
                    extraction_class="person", extraction_text="Bob"
                )
            ],
        )
    ]

    result = lx.extract(
        text_or_documents="Alice went home.",
        prompt_description="Extract people.",
        examples=examples,
        model_id="gemma2:2b",
        format_type=data.FormatType.YAML,
        show_progress=False,
    )

    mock_post.assert_called_once()
    payload = mock_post.call_args.kwargs["json"]
    self.assertEqual(payload["format"], "yaml")
    self.assertIn("```yaml\nextractions:", payload["prompt"])
    self.assertLen(result.extractions, 1)
    self.assertEqual(result.extractions[0].extraction_class, "person")
    self.assertEqual(result.extractions[0].extraction_text, "Alice")


if __name__ == "__main__":
  absltest.main()
