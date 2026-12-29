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

from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized

from langextract import factory
import langextract as lx
from langextract.core import base_model
from langextract.core import data
from langextract.core import types
from langextract.providers import openai


def _mock_language_model(
    requires_fence_output: bool = True,
) -> mock.NonCallableMagicMock:
  """Returns a mock that follows the BaseLanguageModel interface."""
  model = mock.create_autospec(base_model.BaseLanguageModel, instance=True)
  model.requires_fence_output = requires_fence_output
  # Autospec makes `schema.from_output_schema` a truthy mock, so extract()
  # would treat the model as having a preconfigured output schema.
  model.schema = None
  return model


class ExtractParameterPrecedenceTest(parameterized.TestCase):
  """Tests ensuring correct precedence among extract() parameters."""

  def setUp(self):
    super().setUp()
    self.examples = [
        data.ExampleData(
            text="example",
            extractions=[
                data.Extraction(
                    extraction_class="entity",
                    extraction_text="example",
                )
            ],
        )
    ]
    self.description = "description"

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_model_overrides_all_other_parameters(
      self, mock_create_model, mock_annotator_cls
  ):
    """Test that model parameter overrides all other model-related parameters."""
    provided_model = _mock_language_model()
    mock_annotator = mock_annotator_cls.return_value
    mock_annotator.annotate_text.return_value = "ok"

    config = factory.ModelConfig(model_id="config-id")

    result = lx.extract(
        text_or_documents="text",
        prompt_description=self.description,
        examples=self.examples,
        model=provided_model,
        config=config,
        model_id="ignored-model",
        api_key="ignored-key",
        language_model_type=openai.OpenAILanguageModel,
        use_schema_constraints=False,
    )

    mock_create_model.assert_not_called()
    _, kwargs = mock_annotator_cls.call_args
    self.assertIs(kwargs["language_model"], provided_model)
    self.assertEqual(result, "ok")

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_config_overrides_model_id_and_language_model_type(
      self, mock_create_model, mock_annotator_cls
  ):
    """Test that config parameter overrides model_id and language_model_type."""
    config = factory.ModelConfig(
        model_id="config-model", provider_kwargs={"api_key": "config-key"}
    )
    mock_model = _mock_language_model()
    mock_create_model.return_value = mock_model
    mock_annotator = mock_annotator_cls.return_value
    mock_annotator.annotate_text.return_value = "ok"

    with mock.patch(
        "langextract.extraction.factory.ModelConfig", autospec=True
    ) as mock_model_config:
      result = lx.extract(
          text_or_documents="text",
          prompt_description=self.description,
          examples=self.examples,
          config=config,
          model_id="other-model",
          api_key="other-key",
          language_model_type=openai.OpenAILanguageModel,
          use_schema_constraints=False,
      )
      mock_model_config.assert_not_called()

    mock_create_model.assert_called_once()
    called_config = mock_create_model.call_args[1]["config"]
    self.assertEqual(called_config.model_id, "config-model")
    self.assertEqual(called_config.provider_kwargs, {"api_key": "config-key"})

    _, kwargs = mock_annotator_cls.call_args
    self.assertIs(kwargs["language_model"], mock_model)
    self.assertEqual(result, "ok")

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_model_id_and_base_kwargs_override_language_model_type(
      self, mock_create_model, mock_annotator_cls
  ):
    """Test that model_id and other kwargs are used when no model or config."""
    mock_model = _mock_language_model()
    mock_create_model.return_value = mock_model
    mock_annotator_cls.return_value.annotate_text.return_value = "ok"
    mock_config = mock.create_autospec(factory.ModelConfig, instance=True)

    with mock.patch(
        "langextract.extraction.factory.ModelConfig",
        autospec=True,
        return_value=mock_config,
    ) as mock_model_config:
      with self.assertWarns(FutureWarning):
        result = lx.extract(
            text_or_documents="text",
            prompt_description=self.description,
            examples=self.examples,
            model_id="model-123",
            api_key="api-key",
            temperature=0.9,
            model_url="http://model",
            language_model_type=openai.OpenAILanguageModel,
            use_schema_constraints=False,
        )

    mock_model_config.assert_called_once()
    _, kwargs = mock_model_config.call_args
    self.assertEqual(kwargs["model_id"], "model-123")
    provider_kwargs = kwargs["provider_kwargs"]
    self.assertEqual(provider_kwargs["api_key"], "api-key")
    self.assertEqual(provider_kwargs["temperature"], 0.9)
    self.assertEqual(provider_kwargs["model_url"], "http://model")
    self.assertEqual(provider_kwargs["base_url"], "http://model")
    mock_create_model.assert_called_once()
    self.assertEqual(result, "ok")

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_temperature_merges_into_config_provider_kwargs(
      self, mock_create_model, mock_annotator_cls
  ):
    """Test that an explicit temperature reaches config.provider_kwargs."""
    config = factory.ModelConfig(
        model_id="config-model", provider_kwargs={"api_key": "config-key"}
    )
    mock_model = _mock_language_model()
    mock_create_model.return_value = mock_model
    mock_annotator_cls.return_value.annotate_text.return_value = "ok"

    lx.extract(
        text_or_documents="text",
        prompt_description=self.description,
        examples=self.examples,
        config=config,
        temperature=0.0,
        use_schema_constraints=False,
    )

    called_config = mock_create_model.call_args[1]["config"]
    self.assertEqual(
        called_config.provider_kwargs,
        {"api_key": "config-key", "temperature": 0.0},
    )
    self.assertEqual(called_config.model_id, "config-model")
    # The caller's config must not be mutated.
    self.assertEqual(config.provider_kwargs, {"api_key": "config-key"})

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_explicit_temperature_overrides_config_provider_kwargs(
      self, mock_create_model, mock_annotator_cls
  ):
    """Test that an explicit temperature wins over config.provider_kwargs."""
    config = factory.ModelConfig(
        model_id="config-model", provider_kwargs={"temperature": 0.9}
    )
    mock_model = _mock_language_model()
    mock_create_model.return_value = mock_model
    mock_annotator_cls.return_value.annotate_text.return_value = "ok"

    lx.extract(
        text_or_documents="text",
        prompt_description=self.description,
        examples=self.examples,
        config=config,
        temperature=0.0,
        use_schema_constraints=False,
    )

    called_config = mock_create_model.call_args[1]["config"]
    self.assertEqual(called_config.provider_kwargs["temperature"], 0.0)
    self.assertEqual(config.provider_kwargs["temperature"], 0.9)

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_config_temperature_preserved_without_explicit_temperature(
      self, mock_create_model, mock_annotator_cls
  ):
    """Test that config's temperature survives when extract() gets none."""
    config = factory.ModelConfig(
        model_id="config-model", provider_kwargs={"temperature": 0.9}
    )
    mock_model = _mock_language_model()
    mock_create_model.return_value = mock_model
    mock_annotator_cls.return_value.annotate_text.return_value = "ok"

    lx.extract(
        text_or_documents="text",
        prompt_description=self.description,
        examples=self.examples,
        config=config,
        use_schema_constraints=False,
    )

    called_config = mock_create_model.call_args[1]["config"]
    self.assertEqual(called_config.provider_kwargs["temperature"], 0.9)

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_temperature_with_model_emits_warning(
      self, mock_create_model, mock_annotator_cls
  ):
    """Test that temperature is reported, not dropped, when model is given."""
    provided_model = _mock_language_model()
    mock_annotator_cls.return_value.annotate_text.return_value = "ok"

    with self.assertWarnsRegex(UserWarning, "'temperature' is ignored"):
      lx.extract(
          text_or_documents="text",
          prompt_description=self.description,
          examples=self.examples,
          model=provided_model,
          temperature=0.0,
          use_schema_constraints=False,
      )

    mock_create_model.assert_not_called()

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  def test_model_without_temperature_emits_no_temperature_warning(
      self, mock_annotator_cls
  ):
    """Test that the model temperature warning needs an explicit value."""
    provided_model = _mock_language_model()
    mock_annotator_cls.return_value.annotate_text.return_value = "ok"

    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      lx.extract(
          text_or_documents="text",
          prompt_description=self.description,
          examples=self.examples,
          model=provided_model,
          use_schema_constraints=False,
      )

    self.assertEmpty(
        [w for w in caught if "'temperature' is ignored" in str(w.message)]
    )

  @parameterized.product(
      model_id=("gemini-3.5-flash", "gpt-4o-mini"),
      use_config=(True, False),
      use_schema_constraints=(True, False),
      case=(
          dict(argument=3, provider_value=None, expected=3),
          dict(argument=10, provider_value=2, expected=10),
          dict(argument=None, provider_value=2, expected=2),
          dict(argument=None, provider_value=None, expected=10),
      ),
  )
  @mock.patch("google.genai.Client", autospec=True)
  @mock.patch("langextract.annotation.Annotator", autospec=True)
  def test_max_workers_sets_provider_limit(
      self,
      mock_annotator_cls,
      mock_genai_client,
      model_id,
      use_config,
      use_schema_constraints,
      case,
  ):
    """Test that an explicit max_workers wins and is never required."""
    del mock_genai_client  # Only keeps the Gemini provider offline.
    params = {"api_key": "key"}
    if case["provider_value"] is not None:
      params["max_workers"] = case["provider_value"]
    original_params = dict(params)
    kwargs = {}
    if case["argument"] is not None:
      kwargs["max_workers"] = case["argument"]
    if use_config:
      kwargs["config"] = factory.ModelConfig(
          model_id=model_id, provider_kwargs=params
      )
    else:
      kwargs["model_id"] = model_id
      kwargs["language_model_params"] = params

    lx.extract(
        text_or_documents="text",
        prompt_description=self.description,
        examples=self.examples,
        use_schema_constraints=use_schema_constraints,
        **kwargs,
    )

    model = mock_annotator_cls.call_args.kwargs["language_model"]
    self.assertEqual(model.max_workers, case["expected"])
    # The caller's settings must not be mutated.
    self.assertEqual(params, original_params)

  @parameterized.named_parameters(
      dict(
          testcase_name="config",
          kwargs={"config": factory.ModelConfig(model_id="infer-only")},
          max_workers=3,
      ),
      dict(
          testcase_name="model_id",
          kwargs={
              "model_id": "infer-only",
              "language_model_params": {"max_workers": None},
          },
          max_workers=3,
      ),
      dict(
          testcase_name="config_none",
          kwargs={"config": factory.ModelConfig(model_id="infer-only")},
          max_workers=None,
      ),
      dict(
          testcase_name="model_id_none",
          kwargs={"model_id": "infer-only"},
          max_workers=None,
      ),
  )
  @mock.patch.object(factory.router, "resolve", autospec=True)
  def test_max_workers_reaches_provider_that_takes_it_only_in_infer(
      self, mock_resolve, kwargs, max_workers
  ):
    """Test that max_workers is not forced on a constructor without it."""
    infer_max_workers = []

    class InferOnlyModel(base_model.BaseLanguageModel):

      def __init__(self, model_id, format_type=None):
        super().__init__()

      def infer(self, batch_prompts, max_workers=None, **kwargs):
        infer_max_workers.append(max_workers)
        for _ in batch_prompts:
          yield [types.ScoredOutput(score=1.0, output='{"extractions": []}')]

    mock_resolve.return_value = InferOnlyModel

    lx.extract(
        text_or_documents="text",
        prompt_description=self.description,
        examples=self.examples,
        max_workers=max_workers,
        show_progress=False,
        **kwargs,
    )

    self.assertEqual(infer_max_workers, [max_workers])

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_explicit_temperature_overrides_language_model_params(
      self, mock_create_model, mock_annotator_cls
  ):
    """Test that an explicit temperature wins over language_model_params."""
    mock_model = _mock_language_model()
    mock_create_model.return_value = mock_model
    mock_annotator_cls.return_value.annotate_text.return_value = "ok"

    lx.extract(
        text_or_documents="text",
        prompt_description=self.description,
        examples=self.examples,
        model_id="gemini-3.5-flash",
        temperature=0.0,
        language_model_params={"temperature": 0.9},
        use_schema_constraints=False,
    )

    called_config = mock_create_model.call_args[1]["config"]
    self.assertEqual(called_config.provider_kwargs["temperature"], 0.0)

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_language_model_params_temperature_used_without_explicit_temperature(
      self, mock_create_model, mock_annotator_cls
  ):
    """Test that a temperature in language_model_params applies by default."""
    mock_model = _mock_language_model()
    mock_create_model.return_value = mock_model
    mock_annotator_cls.return_value.annotate_text.return_value = "ok"

    lx.extract(
        text_or_documents="text",
        prompt_description=self.description,
        examples=self.examples,
        model_id="gemini-3.5-flash",
        language_model_params={"temperature": 0.9},
        use_schema_constraints=False,
    )

    called_config = mock_create_model.call_args[1]["config"]
    self.assertEqual(called_config.provider_kwargs["temperature"], 0.9)

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_language_model_type_only_emits_warning_and_works(
      self, mock_create_model, mock_annotator_cls
  ):
    """Test that language_model_type emits deprecation warning but still works."""
    mock_model = _mock_language_model()
    mock_create_model.return_value = mock_model
    mock_annotator_cls.return_value.annotate_text.return_value = "ok"
    mock_config = mock.create_autospec(factory.ModelConfig, instance=True)

    with mock.patch(
        "langextract.extraction.factory.ModelConfig",
        autospec=True,
        return_value=mock_config,
    ) as mock_model_config:
      with self.assertWarns(FutureWarning):
        result = lx.extract(
            text_or_documents="text",
            prompt_description=self.description,
            examples=self.examples,
            language_model_type=openai.OpenAILanguageModel,
            use_schema_constraints=False,
        )

    mock_model_config.assert_called_once()
    _, kwargs = mock_model_config.call_args
    self.assertEqual(kwargs["model_id"], "gemini-3.5-flash")
    mock_create_model.assert_called_once()
    self.assertEqual(result, "ok")

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_language_model_params_forward_retry_knobs(
      self, mock_create_model, mock_annotator_cls
  ):
    """Test that provider-specific retry knobs flow through language_model_params."""
    mock_model = _mock_language_model()
    mock_create_model.return_value = mock_model
    mock_annotator_cls.return_value.annotate_text.return_value = "ok"
    mock_config = mock.create_autospec(factory.ModelConfig, instance=True)

    with mock.patch(
        "langextract.extraction.factory.ModelConfig",
        autospec=True,
        return_value=mock_config,
    ) as mock_model_config:
      result = lx.extract(
          text_or_documents="text",
          prompt_description=self.description,
          examples=self.examples,
          model_id="gemini-3.5-flash",
          api_key="api-key",
          language_model_params={
              "max_retries": 5,
              "retry_delay": 0.25,
              "max_retry_delay": 4.0,
          },
          use_schema_constraints=False,
      )

    mock_model_config.assert_called_once()
    _, kwargs = mock_model_config.call_args
    provider_kwargs = kwargs["provider_kwargs"]
    self.assertEqual(provider_kwargs["api_key"], "api-key")
    self.assertEqual(provider_kwargs["max_retries"], 5)
    self.assertEqual(provider_kwargs["retry_delay"], 0.25)
    self.assertEqual(provider_kwargs["max_retry_delay"], 4.0)
    mock_create_model.assert_called_once()
    self.assertEqual(result, "ok")

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_use_schema_constraints_warns_with_config(
      self, mock_create_model, mock_annotator_cls
  ):
    """Test that use_schema_constraints emits warning when used with config."""
    config = factory.ModelConfig(
        model_id="gemini-3.5-flash", provider_kwargs={"api_key": "test-key"}
    )

    mock_model = _mock_language_model()
    mock_create_model.return_value = mock_model
    mock_annotator = mock_annotator_cls.return_value
    mock_annotator.annotate_text.return_value = "ok"

    with self.assertWarns(UserWarning) as cm:
      result = lx.extract(
          text_or_documents="text",
          prompt_description=self.description,
          examples=self.examples,
          config=config,
          use_schema_constraints=True,
      )

    self.assertIn("schema constraints", str(cm.warning))
    self.assertIn("applied", str(cm.warning))
    mock_create_model.assert_called_once()
    called_config = mock_create_model.call_args[1]["config"]
    self.assertEqual(called_config.model_id, "gemini-3.5-flash")
    self.assertEqual(result, "ok")

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_use_schema_constraints_warns_with_model(
      self, mock_create_model, mock_annotator_cls
  ):
    """Test that use_schema_constraints emits warning when used with model."""
    provided_model = _mock_language_model()
    mock_annotator = mock_annotator_cls.return_value
    mock_annotator.annotate_text.return_value = "ok"

    with self.assertWarns(UserWarning) as cm:
      result = lx.extract(
          text_or_documents="text",
          prompt_description=self.description,
          examples=self.examples,
          model=provided_model,
          use_schema_constraints=True,
      )

    self.assertIn("use_schema_constraints", str(cm.warning))
    self.assertIn("ignored", str(cm.warning))
    mock_create_model.assert_not_called()
    self.assertEqual(result, "ok")


class ExtractAdditionalContextTest(parameterized.TestCase):
  """Tests for additional_context propagation in the document path of extract()."""

  def setUp(self):
    super().setUp()
    self.examples = [
        data.ExampleData(
            text="example",
            extractions=[
                data.Extraction(
                    extraction_class="entity",
                    extraction_text="example",
                )
            ],
        )
    ]
    self.description = "description"

  def _setup_mocks(self, mock_create_model, mock_annotator_cls):
    """Wire the patched create_model and Annotator for a single test."""
    mock_model = _mock_language_model(requires_fence_output=False)
    mock_create_model.return_value = mock_model
    mock_annotator = mock_annotator_cls.return_value
    mock_annotator.annotate_documents.return_value = iter([])
    return mock_model, mock_annotator

  @parameterized.named_parameters(
      dict(
          testcase_name="global_applied_when_doc_lacks_own",
          per_doc_ctxs=[None, None],
          global_ctx="Important disambiguation rule: treat X as a brand name.",
          expected=[
              "Important disambiguation rule: treat X as a brand name.",
              "Important disambiguation rule: treat X as a brand name.",
          ],
      ),
      dict(
          testcase_name="per_doc_takes_precedence_over_global",
          per_doc_ctxs=["Document-specific context.", None],
          global_ctx="Global context.",
          expected=["Document-specific context.", "Global context."],
      ),
      dict(
          testcase_name="empty_string_per_doc_takes_precedence_over_global",
          per_doc_ctxs=[""],
          global_ctx="Global context.",
          expected=[""],
      ),
      dict(
          testcase_name="empty_string_global_treated_as_non_none",
          per_doc_ctxs=[None],
          global_ctx="",
          expected=[""],
      ),
  )
  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_additional_context_propagated_to_passed_documents(
      self,
      mock_create_model,
      mock_annotator_cls,
      per_doc_ctxs,
      global_ctx,
      expected,
  ):
    mock_model, mock_annotator = self._setup_mocks(
        mock_create_model, mock_annotator_cls
    )
    docs = [
        data.Document(text=f"doc {i}", additional_context=ctx)
        for i, ctx in enumerate(per_doc_ctxs)
    ]

    lx.extract(
        text_or_documents=docs,
        prompt_description=self.description,
        examples=self.examples,
        model=mock_model,
        additional_context=global_ctx,
        use_schema_constraints=False,
    )

    passed_docs = list(
        mock_annotator.annotate_documents.call_args.kwargs["documents"]
    )
    actual = [doc.additional_context for doc in passed_docs]
    self.assertEqual(actual, expected)

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_no_additional_context_leaves_documents_unchanged(
      self, mock_create_model, mock_annotator_cls
  ):
    """When additional_context is None, documents are passed through as-is."""
    mock_model, mock_annotator = self._setup_mocks(
        mock_create_model, mock_annotator_cls
    )

    docs = [
        data.Document(text="doc one"),
        data.Document(text="doc two"),
    ]
    original_docs = list(docs)

    lx.extract(
        text_or_documents=docs,
        prompt_description=self.description,
        examples=self.examples,
        model=mock_model,
        additional_context=None,
        use_schema_constraints=False,
    )

    _, kwargs = mock_annotator.annotate_documents.call_args
    passed_docs = list(kwargs["documents"])
    self.assertLen(passed_docs, 2)
    for passed, original in zip(passed_docs, original_docs):
      self.assertIs(passed, original)
      self.assertIsNone(passed.additional_context)

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_document_ids_preserved_when_applying_global_context(
      self, mock_create_model, mock_annotator_cls
  ):
    """Document IDs are not lost when global additional_context is applied."""
    mock_model, mock_annotator = self._setup_mocks(
        mock_create_model, mock_annotator_cls
    )

    docs = [
        data.Document(text="doc one", document_id="custom-id-1"),
        data.Document(text="doc two", document_id="custom-id-2"),
    ]

    lx.extract(
        text_or_documents=docs,
        prompt_description=self.description,
        examples=self.examples,
        model=mock_model,
        additional_context="context",
        use_schema_constraints=False,
    )

    _, kwargs = mock_annotator.annotate_documents.call_args
    passed_docs = list(kwargs["documents"])
    self.assertLen(passed_docs, 2)
    self.assertEqual(passed_docs[0].document_id, "custom-id-1")
    self.assertEqual(passed_docs[1].document_id, "custom-id-2")

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_auto_generated_document_ids_preserved_with_global_context(
      self, mock_create_model, mock_annotator_cls
  ):
    """Generated IDs still correlate caller Documents with results."""
    mock_model, mock_annotator = self._setup_mocks(
        mock_create_model, mock_annotator_cls
    )

    docs = [
        data.Document(text="doc one"),
        data.Document(text="doc two"),
    ]

    lx.extract(
        text_or_documents=docs,
        prompt_description=self.description,
        examples=self.examples,
        model=mock_model,
        additional_context="context",
        use_schema_constraints=False,
    )

    _, kwargs = mock_annotator.annotate_documents.call_args
    passed_docs = list(kwargs["documents"])
    self.assertLen(passed_docs, 2)
    self.assertEqual(passed_docs[0].document_id, docs[0].document_id)
    self.assertEqual(passed_docs[1].document_id, docs[1].document_id)

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_generator_input_works_with_additional_context(
      self, mock_create_model, mock_annotator_cls
  ):
    """Generator inputs are fully consumed when additional_context is applied."""
    mock_model, mock_annotator = self._setup_mocks(
        mock_create_model, mock_annotator_cls
    )

    def doc_generator():
      yield data.Document(text="gen doc one")
      yield data.Document(text="gen doc two")

    lx.extract(
        text_or_documents=doc_generator(),
        prompt_description=self.description,
        examples=self.examples,
        model=mock_model,
        additional_context="global context",
        use_schema_constraints=False,
    )

    _, kwargs = mock_annotator.annotate_documents.call_args
    passed_docs = list(kwargs["documents"])
    self.assertLen(passed_docs, 2)
    for doc in passed_docs:
      self.assertEqual(doc.additional_context, "global context")

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_caller_documents_keep_context_and_token_cache(
      self, mock_create_model, mock_annotator_cls
  ):
    """Global context copies do not alter caller context or tokenization."""
    mock_model, mock_annotator = self._setup_mocks(
        mock_create_model, mock_annotator_cls
    )

    docs = [
        data.Document(text="doc one"),
        data.Document(text="doc two"),
    ]

    lx.extract(
        text_or_documents=docs,
        prompt_description=self.description,
        examples=self.examples,
        model=mock_model,
        additional_context="injected context",
        use_schema_constraints=False,
    )

    # Wrapping is lazy; force consumption so the copy path actually runs.
    list(mock_annotator.annotate_documents.call_args.kwargs["documents"])

    for original in docs:
      self.assertIsNone(original.additional_context)
      self.assertIsNone(original._tokenized_text)

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_pre_tokenized_text_preserved_when_applying_global_context(
      self, mock_create_model, mock_annotator_cls
  ):
    """A Document's pre-tokenized cache survives the global-context copy.

    Re-tokenizing on every copy would silently waste work for callers who
    already paid for tokenization upstream.
    """
    mock_model, mock_annotator = self._setup_mocks(
        mock_create_model, mock_annotator_cls
    )

    doc = data.Document(text="patient has diabetes")
    pre_tokenized = doc.tokenized_text  # triggers tokenization

    lx.extract(
        text_or_documents=[doc],
        prompt_description=self.description,
        examples=self.examples,
        model=mock_model,
        additional_context="global ctx",
        use_schema_constraints=False,
    )

    _, kwargs = mock_annotator.annotate_documents.call_args
    passed_docs = list(kwargs["documents"])
    self.assertLen(passed_docs, 1)
    self.assertIs(passed_docs[0].tokenized_text, pre_tokenized)
    self.assertEqual(passed_docs[0].additional_context, "global ctx")

  @mock.patch("langextract.annotation.Annotator", autospec=True)
  @mock.patch("langextract.extraction.factory.create_model", autospec=True)
  def test_string_and_document_paths_apply_additional_context_identically(
      self, mock_create_model, mock_annotator_cls
  ):
    """String and Document inputs deliver the same additional_context.

    Locks parity between lx.extract(text=..., additional_context=X) and
    lx.extract([Document(text=...)], additional_context=X). The drift
    between these two paths is exactly what produced #445.
    """
    text = "patient has diabetes"
    ctx = "Disambiguation rule: treat conditions as present unless stated."

    mock_model, mock_annotator = self._setup_mocks(
        mock_create_model, mock_annotator_cls
    )
    mock_annotator.annotate_text.return_value = mock.create_autospec(
        data.AnnotatedDocument, instance=True
    )

    lx.extract(
        text_or_documents=text,
        prompt_description=self.description,
        examples=self.examples,
        model=mock_model,
        additional_context=ctx,
        use_schema_constraints=False,
    )
    string_kwargs = mock_annotator.annotate_text.call_args.kwargs

    lx.extract(
        text_or_documents=[data.Document(text=text)],
        prompt_description=self.description,
        examples=self.examples,
        model=mock_model,
        additional_context=ctx,
        use_schema_constraints=False,
    )
    doc_kwargs = mock_annotator.annotate_documents.call_args.kwargs

    self.assertEqual(string_kwargs["additional_context"], ctx)
    passed_docs = list(doc_kwargs["documents"])
    self.assertLen(passed_docs, 1)
    self.assertEqual(passed_docs[0].additional_context, ctx)
    self.assertEqual(
        passed_docs[0].additional_context,
        string_kwargs["additional_context"],
    )


if __name__ == "__main__":
  absltest.main()
