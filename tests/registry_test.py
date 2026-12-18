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

"""Tests for the provider registry module.

Note: This file tests the deprecated registry module which is now an alias
for router. The no-name-in-module warning for providers.registry is expected.
Test helper classes also intentionally have few public methods.
"""
# pylint: disable=no-name-in-module

import importlib
import re
from unittest import mock

from absl.testing import absltest

from langextract import exceptions
from langextract import providers as providers_module
from langextract.core import base_model
from langextract.core import types
from langextract.providers import builtin_registry
from langextract.providers import openai
from langextract.providers import router


class FakeProvider(base_model.BaseLanguageModel):
  """Fake provider for testing."""

  def infer(self, batch_prompts, **kwargs):
    return [[types.ScoredOutput(score=1.0, output="test")]]

  def infer_batch(self, prompts, batch_size=32):
    return self.infer(prompts)


class AnotherFakeProvider(base_model.BaseLanguageModel):
  """Another fake provider for testing."""

  def infer(self, batch_prompts, **kwargs):
    return [[types.ScoredOutput(score=1.0, output="another")]]

  def infer_batch(self, prompts, batch_size=32):
    return self.infer(prompts)


class RegistryTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    router.clear()

  def tearDown(self):
    super().tearDown()
    router.clear()

  def test_register_decorator(self):
    """Test registering a provider using the decorator."""

    @router.register(r"^test-model")
    class TestProvider(FakeProvider):
      pass

    resolved = router.resolve("test-model-v1")
    self.assertEqual(resolved, TestProvider)

  def test_register_lazy(self):
    """Test lazy registration with string target."""
    # Use direct registration for test provider to avoid module path issues
    router.register(r"^fake-model")(FakeProvider)

    resolved = router.resolve("fake-model-v2")
    self.assertEqual(resolved, FakeProvider)

  def test_multiple_patterns(self):
    """Test registering multiple patterns for one provider."""
    # Use direct registration to avoid module path issues in Bazel
    router.register(r"^gemini", r"^palm")(FakeProvider)

    self.assertEqual(router.resolve("gemini-pro"), FakeProvider)
    self.assertEqual(router.resolve("palm-2"), FakeProvider)

  def test_priority_resolution(self):
    """Test that higher priority wins on conflicts."""
    # Use direct registration to avoid module path issues in Bazel
    router.register(r"^model", priority=0)(FakeProvider)
    router.register(r"^model", priority=10)(AnotherFakeProvider)

    resolved = router.resolve("model-v1")
    self.assertEqual(resolved, AnotherFakeProvider)

  def test_no_provider_registered(self):
    """Test error when no provider matches."""
    with self.assertRaisesRegex(
        exceptions.InferenceConfigError,
        "No provider registered for model_id='unknown-model'",
    ):
      router.resolve("unknown-model")

  def test_clear_registry(self):
    """Test clearing the router."""
    # Use direct registration for test provider to avoid module path issues
    router.register(r"^temp")(FakeProvider)

    # Should resolve before clear
    resolved = router.resolve("temp-model")
    self.assertEqual(resolved, FakeProvider)

    # Clear registry
    router.clear()

    # Should fail after clear
    with self.assertRaises(exceptions.InferenceConfigError):
      router.resolve("temp-model")

  def test_load_builtins_once_deduplicates_and_recovers_after_clear(self):
    """Built-in lazy registration can be repeated or restored after clear."""
    providers_module._builtins_loaded = False  # pylint: disable=protected-access

    providers_module.load_builtins_once()
    first_providers = router.list_providers()
    providers_module.load_builtins_once()

    self.assertLen(first_providers, len(builtin_registry.BUILTIN_PROVIDERS))
    self.assertEqual(router.list_providers(), first_providers)

    router.clear()
    providers_module.load_builtins_once()

    self.assertEqual(router.list_providers(), first_providers)

  def test_openai_patterns_cover_reasoning_and_gpt35_models(self):
    providers_module.load_builtins_once()

    for model_id in ("o1", "o3-mini", "o4-mini", "gpt-3.5-turbo", "gpt-4o"):
      with self.subTest(model_id=model_id):
        resolved = router.resolve(model_id)
        self.assertIs(resolved, openai.OpenAILanguageModel)

  def test_openai_patterns_cover_gpt6_models(self):
    providers_module.load_builtins_once()

    for model_id in ("gpt-6-luna", "gpt-6.1-sol"):
      with self.subTest(model_id=model_id):
        resolved = router.resolve(model_id)
        self.assertIs(resolved, openai.OpenAILanguageModel)

  def test_openai_patterns_do_not_capture_unrelated_o_prefix(self):
    providers_module.load_builtins_once()

    with self.assertRaises(exceptions.InferenceConfigError):
      router.resolve("openchat")

  def test_list_entries(self):
    """Test listing registered entries."""
    router.register_lazy(r"^test1", target="fake:Target1", priority=5)
    router.register_lazy(
        r"^test2", r"^test3", target="fake:Target2", priority=10
    )

    entries = router.list_entries()
    self.assertEqual(len(entries), 2)

    patterns1, priority1 = entries[0]
    self.assertEqual(patterns1, ["^test1"])
    self.assertEqual(priority1, 5)

    patterns2, priority2 = entries[1]
    self.assertEqual(set(patterns2), {"^test2", "^test3"})
    self.assertEqual(priority2, 10)

  def test_lazy_loading_defers_import(self):
    """Test that lazy registration doesn't import until resolve."""
    # Register with a module that would fail if imported
    router.register_lazy(r"^lazy", target="non.existent.module:Provider")

    # Registration should succeed without importing
    entries = router.list_entries()
    self.assertTrue(any("^lazy" in patterns for patterns, _ in entries))

    # Only on resolve should it try to import and fail
    with self.assertRaises(ModuleNotFoundError):
      router.resolve("lazy-model")

  def test_regex_pattern_objects(self):
    """Test using pre-compiled regex patterns."""
    pattern = re.compile(r"^custom-\d+")

    @router.register(pattern)
    class CustomProvider(FakeProvider):
      pass

    self.assertEqual(router.resolve("custom-123"), CustomProvider)

    # Should not match without digits
    with self.assertRaises(exceptions.InferenceConfigError):
      router.resolve("custom-abc")

  def test_resolve_provider_by_name(self):
    """Test resolving provider by exact name."""

    @router.register(r"^test-model", r"^TestProvider$")
    class TestProvider(FakeProvider):
      pass

    # Resolve by exact class name pattern
    provider = router.resolve_provider("TestProvider")
    self.assertEqual(provider, TestProvider)

    # Resolve by partial name match
    provider = router.resolve_provider("test")
    self.assertEqual(provider, TestProvider)

  def test_resolve_provider_not_found(self):
    """Test resolve_provider raises for unknown provider."""
    with self.assertRaises(exceptions.InferenceConfigError) as cm:
      router.resolve_provider("UnknownProvider")
    self.assertIn("No provider found matching", str(cm.exception))

  def test_hf_style_model_id_patterns(self):
    """Test that Hugging Face style model ID patterns work.

    This addresses issue #129 where HF-style model IDs like
    'meta-llama/Llama-3.2-1B-Instruct' weren't being recognized.
    """

    @router.register(
        r"^meta-llama/[Ll]lama",
        r"^google/gemma",
        r"^mistralai/[Mm]istral",
        r"^microsoft/phi",
        r"^Qwen/",
        r"^TinyLlama/",
        priority=100,
    )
    class TestHFProvider(base_model.BaseLanguageModel):  # pylint: disable=too-few-public-methods

      def infer(self, batch_prompts, **kwargs):
        return []

    hf_model_ids = [
        "meta-llama/Llama-3.2-1B-Instruct",
        "meta-llama/llama-2-7b",
        "google/gemma-2b",
        "mistralai/Mistral-7B-v0.1",
        "microsoft/phi-3-mini",
        "Qwen/Qwen2.5-7B",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ]

    for model_id in hf_model_ids:
      with self.subTest(model_id=model_id):
        provider_class = router.resolve(model_id)
        self.assertEqual(provider_class, TestHFProvider)


class RouterCacheTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    router.clear()

  def tearDown(self):
    super().tearDown()
    router.clear()

  def test_repeated_resolve_is_served_from_cache(self):
    router.register(r"^cached")(FakeProvider)

    router.resolve("cached-model")
    router.resolve("cached-model")

    self.assertEqual(router.resolve.cache_info().hits, 1)

  def test_resolve_sees_provider_registered_after_first_lookup(self):
    router.register(r"^model", priority=0)(FakeProvider)
    self.assertIs(router.resolve("model-v1"), FakeProvider)

    router.register(r"^model", priority=10)(AnotherFakeProvider)

    self.assertIs(router.resolve("model-v1"), AnotherFakeProvider)

  def test_resolve_provider_sees_provider_registered_after_first_lookup(self):
    router.register(r"^unrelated-model")(FakeProvider)
    # Matches FakeProvider by class name until an exact name is registered.
    self.assertIs(router.resolve_provider("fake"), FakeProvider)

    router.register(r"^fake$")(AnotherFakeProvider)

    self.assertIs(router.resolve_provider("fake"), AnotherFakeProvider)

  def test_resolve_provider_sees_higher_priority_override_after_first_lookup(
      self,
  ):
    router.register(r"^custom$", priority=0)(FakeProvider)
    self.assertIs(router.resolve_provider("custom"), FakeProvider)

    router.register(r"^custom$", priority=10)(AnotherFakeProvider)

    self.assertIs(router.resolve_provider("custom"), AnotherFakeProvider)
  

  def test_duplicate_registration_keeps_cache(self):
    # factory.create_model re-registers the built-ins on every call; that
    # must not flush resolutions that are already cached.
    router.register(r"^model")(FakeProvider)
    router.resolve("model-v1")

    router.register(r"^model")(FakeProvider)
    router.resolve("model-v1")

    self.assertEqual(router.resolve.cache_info().hits, 1)


class ResolveProviderTest(absltest.TestCase):
  """Tests for router.resolve_provider matching and error propagation."""

  def setUp(self):
    super().setUp()
    router.clear()

  def tearDown(self):
    super().tearDown()
    router.clear()

  def test_class_name_match_propagates_import_error(self):
    router.register_lazy(
        r"^missing-model",
        target="langextract_nonexistent_pkg.mod:MissingDepProvider",
    )

    with self.assertRaises(ModuleNotFoundError):
      router.resolve_provider("MissingDepProvider")

  def test_class_name_match_propagates_attribute_error(self):
    router.register_lazy(
        r"^missing-attr-model",
        target="langextract.providers.router:MissingProviderClass",
    )

    with self.assertRaises(AttributeError):
      router.resolve_provider("MissingProviderClass")

  def test_class_name_match_skips_loading_unrelated_lazy_providers(self):
    router.register_lazy(
        r"^broken-model",
        target="langextract_nonexistent_pkg.mod:BrokenLazyProvider",
    )
    router.register(r"^ok-model")(FakeProvider)

    with mock.patch.object(
        importlib, "import_module", autospec=True
    ) as mock_import:
      self.assertIs(router.resolve_provider("FakeProvider"), FakeProvider)

    mock_import.assert_not_called()

  def test_exact_and_case_insensitive_pattern_matching(self):
    router.register(r"^My-Alias$", r"^My\.Dotted$")(FakeProvider)

    self.assertIs(router.resolve_provider("My-Alias"), FakeProvider)
    self.assertIs(router.resolve_provider("my-alias"), FakeProvider)
    self.assertIs(router.resolve_provider("MY-ALIAS"), FakeProvider)
    self.assertIs(router.resolve_provider("my.dotted"), FakeProvider)

  def test_invalid_regex_and_empty_name_raise_config_error(self):
    router.register(r"^ok-model")(FakeProvider)

    with self.assertRaises(exceptions.InferenceConfigError):
      router.resolve_provider("[invalid")
    with self.assertRaises(exceptions.InferenceConfigError):
      router.resolve_provider("")

  def test_higher_priority_wins_for_exact_pattern(self):
    router.register(r"^custom$", priority=0)(FakeProvider)
    router.register(r"^custom$", priority=20)(AnotherFakeProvider)

    self.assertIs(router.resolve_provider("custom"), AnotherFakeProvider)

  def test_higher_priority_wins_for_class_name_match(self):
    router.register(r"^model-a", priority=0)(FakeProvider)
    router.register(r"^model-b", priority=20)(AnotherFakeProvider)

    self.assertIs(router.resolve_provider("fake"), AnotherFakeProvider)

  def test_higher_priority_wins_for_case_insensitive_pattern(self):
    router.register(r"^My-Alias$", priority=0)(FakeProvider)
    router.register(r"^MY-ALIAS$", priority=20)(AnotherFakeProvider)

    self.assertIs(router.resolve_provider("my-alias"), AnotherFakeProvider)

  def test_precedence_tiers_beat_higher_priority_in_lower_tier(self):
    router.register(r"^another$", priority=0)(FakeProvider)
    router.register(r"^unrelated", priority=100)(AnotherFakeProvider)
    self.assertIs(router.resolve_provider("another"), FakeProvider)

    router.clear()
    router.register(r"^unrelated", priority=0)(AnotherFakeProvider)
    router.register(r"^ANOTHER$", priority=100)(FakeProvider)
    self.assertIs(router.resolve_provider("another"), AnotherFakeProvider)

  def test_equal_priority_preserves_registration_order(self):
    router.register(r"^shared$", priority=10)(FakeProvider)
    router.register(r"^shared$", priority=10)(AnotherFakeProvider)

    self.assertIs(router.resolve_provider("shared"), FakeProvider)


if __name__ == "__main__":
  absltest.main()
