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

"""Tests for centralized format handler."""

import textwrap
import warnings

from absl.testing import absltest
from absl.testing import parameterized

from langextract import prompting
from langextract import resolver
from langextract.core import data
from langextract.core import exceptions
from langextract.core import format_handler


class FormatHandlerTest(parameterized.TestCase):
  """Tests for FormatHandler."""

  @parameterized.named_parameters(
      dict(
          testcase_name="json_with_wrapper_and_fences",
          format_type=data.FormatType.JSON,
          use_wrapper=True,
          wrapper_key="extractions",
          use_fences=True,
          extraction_class="person",
          extraction_text="Alice",
          attributes={"role": "engineer"},
          expected_fence="```json",
          expected_wrapper='"extractions":',
          expected_extraction='"person": "Alice"',
          model_output=textwrap.dedent("""
              Here is the result:
              ```json
              {
                "extractions": [
                  {"person": "Bob", "person_attributes": {"role": "manager"}}
                ]
              }
              ```
          """).strip(),
          parsed_class="person",
          parsed_text="Bob",
      ),
      dict(
          testcase_name="json_no_wrapper_no_fences",
          format_type=data.FormatType.JSON,
          use_wrapper=False,
          wrapper_key=None,
          use_fences=False,
          extraction_class="item",
          extraction_text="book",
          attributes=None,
          expected_fence=None,
          expected_wrapper=None,
          expected_extraction='"item": "book"',
          model_output='[{"item": "pen", "item_attributes": {}}]',
          parsed_class="item",
          parsed_text="pen",
      ),
      dict(
          testcase_name="yaml_with_wrapper_and_fences",
          format_type=data.FormatType.YAML,
          use_wrapper=True,
          wrapper_key="extractions",
          use_fences=True,
          extraction_class="city",
          extraction_text="Paris",
          attributes=None,
          expected_fence="```yaml",
          expected_wrapper="extractions:",
          expected_extraction="city: Paris",
          model_output=textwrap.dedent("""
              ```yaml
              extractions:
                - city: London
                  city_attributes: {}
              ```
          """).strip(),
          parsed_class="city",
          parsed_text="London",
      ),
  )
  def test_format_and_parse(  # pylint: disable=too-many-arguments
      self,
      format_type,
      use_wrapper,
      wrapper_key,
      use_fences,
      extraction_class,
      extraction_text,
      attributes,
      expected_fence,
      expected_wrapper,
      expected_extraction,
      model_output,
      parsed_class,
      parsed_text,
  ):
    """Test formatting and parsing with various configurations."""
    handler = format_handler.FormatHandler(
        format_type=format_type,
        use_wrapper=use_wrapper,
        wrapper_key=wrapper_key,
        use_fences=use_fences,
    )

    extractions = [
        data.Extraction(
            extraction_class=extraction_class,
            extraction_text=extraction_text,
            attributes=attributes,
        )
    ]

    formatted = handler.format_extraction_example(extractions)

    if expected_fence:
      self.assertIn(expected_fence, formatted)
    else:
      self.assertNotIn("```", formatted)

    if expected_wrapper:
      self.assertIn(expected_wrapper, formatted)
    else:
      if wrapper_key:
        self.assertNotIn(wrapper_key, formatted)

    self.assertIn(expected_extraction, formatted)

    parsed = handler.parse_output(model_output)
    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0][parsed_class], parsed_text)

  def test_end_to_end_integration_with_prompt_and_resolver(self):
    """Test that FormatHandler unifies prompt generation and parsing."""
    handler = format_handler.FormatHandler(
        format_type=data.FormatType.JSON,
        use_wrapper=True,
        wrapper_key="extractions",
        use_fences=True,
    )

    template = prompting.PromptTemplateStructured(
        description="Extract entities from text.",
        examples=[
            data.ExampleData(
                text="Alice is an engineer",
                extractions=[
                    data.Extraction(
                        extraction_class="person",
                        extraction_text="Alice",
                        attributes={"role": "engineer"},
                    )
                ],
            )
        ],
    )

    prompt_gen = prompting.QAPromptGenerator(
        template=template,
        format_handler=handler,
    )

    prompt = prompt_gen.render("Bob is a manager")
    self.assertIn("```json", prompt, "Prompt should contain JSON fence")
    self.assertIn('"extractions":', prompt, "Prompt should contain wrapper key")

    test_resolver = resolver.Resolver(
        format_handler=handler,
        extraction_index_suffix=None,
    )

    model_output = textwrap.dedent("""
        ```json
        {
          "extractions": [
            {
              "person": "Bob",
              "person_attributes": {"role": "manager"}
            }
          ]
        }
        ```
    """).strip()

    extractions = test_resolver.resolve(model_output)
    self.assertLen(extractions, 1, "Should extract exactly one entity")
    self.assertEqual(
        extractions[0].extraction_class,
        "person",
        "Extraction class should be 'person'",
    )
    self.assertEqual(
        extractions[0].extraction_text, "Bob", "Extraction text should be 'Bob'"
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="yaml_no_wrapper_no_fences",
          format_type=data.FormatType.YAML,
          use_wrapper=False,
          use_fences=False,
      ),
      dict(
          testcase_name="json_with_wrapper_and_fences",
          format_type=data.FormatType.JSON,
          use_wrapper=True,
          wrapper_key="extractions",
          use_fences=True,
      ),
      dict(
          testcase_name="yaml_with_wrapper_no_fences",
          format_type=data.FormatType.YAML,
          use_wrapper=True,
          wrapper_key="extractions",
          use_fences=False,
      ),
  )
  def test_format_parse_roundtrip(
      self, format_type, use_wrapper, use_fences, wrapper_key=None
  ):
    """Test that what we format can be parsed back identically."""
    handler = format_handler.FormatHandler(
        format_type=format_type,
        use_wrapper=use_wrapper,
        wrapper_key=wrapper_key,
        use_fences=use_fences,
    )

    extractions = [
        data.Extraction(
            extraction_class="test",
            extraction_text="value",
            attributes={"key": "data"},
        )
    ]
    formatted = handler.format_extraction_example(extractions)

    parsed = handler.parse_output(formatted)
    self.assertEqual(parsed[0]["test"], "value")
    self.assertEqual(parsed[0]["test_attributes"]["key"], "data")


class NonGeminiModelParsingTest(parameterized.TestCase):
  """Regression tests for non-Gemini model parsing edge cases."""

  def test_think_tags_stripped_before_parsing(self):
    # Reasoning models output <think> tags before JSON
    handler = format_handler.FormatHandler(
        format_type=data.FormatType.JSON,
        use_wrapper=True,
        wrapper_key="extractions",
        use_fences=False,
    )
    input_with_think = (
        "<think>Let me analyze this text...</think>"
        '{"extractions": [{"person": "Alice"}]}'
    )
    parsed = handler.parse_output(input_with_think)
    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0]["person"], "Alice")

  def test_top_level_list_accepted_as_fallback(self):
    # Some models return [...] instead of {"extractions": [...]}
    handler = format_handler.FormatHandler(
        format_type=data.FormatType.JSON,
        use_wrapper=True,
        wrapper_key="extractions",
        use_fences=False,
    )
    input_list = '[{"person": "Bob"}, {"person": "Carol"}]'
    parsed = handler.parse_output(input_list)
    self.assertLen(parsed, 2)
    self.assertEqual(parsed[0]["person"], "Bob")
    self.assertEqual(parsed[1]["person"], "Carol")

  def test_deepseek_r1_real_output(self):
    # Real output captured from DeepSeek-R1:1.5b model
    handler = format_handler.FormatHandler(
        format_type=data.FormatType.JSON,
        use_wrapper=True,
        wrapper_key="extractions",
        use_fences=False,
    )
    deepseek_output = textwrap.dedent("""\
        <think>
        Alright, so I need to extract people from the given text.
        I see John Smith is mentioned as an engineer.
        </think>
        {"extractions": [{"person": "John Smith"}]}""")
    parsed = handler.parse_output(deepseek_output)
    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0]["person"], "John Smith")

  @parameterized.named_parameters(
      dict(
          testcase_name="yaml_string",
          format_input="yaml",
          expected_format=data.FormatType.YAML,
          sample_output="```yaml\nextractions:\n  - person: Alice\n```",
      ),
      dict(
          testcase_name="yaml_uppercase_string",
          format_input="YAML",
          expected_format=data.FormatType.YAML,
          sample_output="```yaml\nextractions:\n  - person: Alice\n```",
      ),
      dict(
          testcase_name="json_string",
          format_input="json",
          expected_format=data.FormatType.JSON,
          sample_output='```json\n{"extractions": [{"person": "Alice"}]}\n```',
      ),
      dict(
          testcase_name="yaml_enum",
          format_input=data.FormatType.YAML,
          expected_format=data.FormatType.YAML,
          sample_output="```yaml\nextractions:\n  - person: Alice\n```",
      ),
      dict(
          testcase_name="json_enum",
          format_input=data.FormatType.JSON,
          expected_format=data.FormatType.JSON,
          sample_output='```json\n{"extractions": [{"person": "Alice"}]}\n```',
      ),
  )
  def test_format_type_normalization_in_init_and_resolver_params(
      self, format_input, expected_format, sample_output
  ):
    """Ensure string and enum format_type values normalize to FormatType."""
    direct_handler = format_handler.FormatHandler(format_type=format_input)
    self.assertEqual(direct_handler.format_type, expected_format)

    handler, remaining = format_handler.FormatHandler.from_resolver_params(
        resolver_params={"format_type": format_input},
        base_format_type=data.FormatType.JSON,
        base_use_fences=True,
        warn_on_legacy=False,
    )
    self.assertEmpty(remaining)
    self.assertEqual(handler.format_type, expected_format)

    formatted = handler.format_extraction_example(
        [data.Extraction(extraction_class="person", extraction_text="Alice")]
    )
    self.assertIn(f"```{expected_format.value}", formatted)

    parsed = handler.parse_output(sample_output)
    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0]["person"], "Alice")

  def test_invalid_format_type_raises(self):
    """Unknown format strings raise ValueError and non-strings raise TypeError."""
    with self.assertRaises(ValueError):
      format_handler.FormatHandler(format_type="xml")
    with self.assertRaises(TypeError):
      format_handler.FormatHandler(format_type=123)  # type: ignore[arg-type]


class LenientJsonParsingTest(parameterized.TestCase):
  """Best-effort JSON repairs for slightly malformed model output (#222)."""

  def _handler(self, **kwargs) -> format_handler.FormatHandler:
    defaults = dict(
        format_type=data.FormatType.JSON,
        use_wrapper=True,
        wrapper_key="extractions",
        use_fences=False,
    )
    defaults.update(kwargs)
    return format_handler.FormatHandler(**defaults)

  def test_trailing_comma_is_repaired(self):
    parsed = self._handler().parse_output(
        '{"extractions":[{"person":"Alice",}]}'
    )
    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0]["person"], "Alice")

  def test_repeated_trailing_commas_are_repaired(self):
    parsed = self._handler().parse_output(
        '{"extractions":[{"person":"Alice",},{"note":"x",},]}'
    )
    self.assertLen(parsed, 2)
    self.assertEqual(parsed[0]["person"], "Alice")
    self.assertEqual(parsed[1]["note"], "x")

  def test_unescaped_quotes_inside_values_are_repaired(self):
    parsed = self._handler().parse_output(
        '{"extractions":[{"person":"He said "hello" loudly"}]}'
    )
    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0]["person"], 'He said "hello" loudly')

  def test_prose_around_payload_is_stripped(self):
    parsed = self._handler().parse_output(
        "Here is the result:\n"
        '{"extractions":[{"person":"Bob"}]}\n'
        "Hope that helps!"
    )
    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0]["person"], "Bob")

  def test_control_characters_inside_strings_are_tolerated(self):
    parsed = self._handler().parse_output(
        '{"extractions":[{"person":"Alice\nSmith"}]}'
    )
    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0]["person"], "Alice\nSmith")

  def test_comma_inside_string_value_survives_trailing_comma_repair(self):
    parsed = self._handler().parse_output(
        '{"extractions":[{"person":"Smith, John",}]}'
    )
    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0]["person"], "Smith, John")

  def test_valid_escapes_are_preserved(self):
    parsed = self._handler().parse_output(
        '{"extractions":[{"person":"He \\"said\\" \\"hi\\"",'
        ' "note":"back\\\\slash"}]}'
    )
    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0]["person"], 'He "said" "hi"')
    self.assertEqual(parsed[0]["note"], "back\\slash")

  def test_well_formed_payload_is_unaffected(self):
    payload = '{"extractions":[{"person":"Alice","age":30}]}'
    parsed = self._handler().parse_output(payload)
    self.assertEqual(parsed[0]["person"], "Alice")
    self.assertEqual(parsed[0]["age"], 30)

  def test_prose_and_trailing_combined(self):
    parsed = self._handler().parse_output(
        "Here you go:\n"
        '{"extractions":[{"person":"Alice",}]}\n'
        "Let me know if you need more."
    )
    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0]["person"], "Alice")

  def test_strict_mode_still_rejects_malformed_json(self):
    with self.assertRaises(exceptions.FormatParseError):
      self._handler().parse_output(
          '{"extractions":[{"person":"Alice",}]}', strict=True
      )

  def test_unrepairable_json_raises_format_error(self):
    with self.assertRaises(exceptions.FormatParseError):
      self._handler().parse_output('{"extractions":[{"person": }]}')

  def test_yaml_format_is_not_json_repaired(self):
    handler = self._handler(format_type=data.FormatType.YAML)
    with self.assertRaises(exceptions.FormatParseError):
      handler.parse_output("[1, 2")


class FromResolverParamsNoneHandlingTest(parameterized.TestCase):

  def test_none_format_handler_is_stripped_and_preserves_base_defaults(self):
    handler, remaining = format_handler.FormatHandler.from_resolver_params(
        resolver_params={
            "format_handler": None,
            "fuzzy_alignment_threshold": 0.8,
        },
        base_format_type=data.FormatType.YAML,
        base_use_fences=False,
        warn_on_legacy=False,
    )

    self.assertEqual(handler.format_type, data.FormatType.YAML)
    self.assertIs(handler.use_fences, False)
    self.assertEqual(remaining, {"fuzzy_alignment_threshold": 0.8})

  @parameterized.named_parameters(
      dict(
          testcase_name="fence_output",
          key="fence_output",
          attr="use_fences",
          expected=False,
      ),
      dict(
          testcase_name="format_type",
          key="format_type",
          attr="format_type",
          expected=data.FormatType.YAML,
      ),
      dict(
          testcase_name="strict_fences",
          key="strict_fences",
          attr="strict_fences",
          expected=False,
      ),
      dict(
          testcase_name="require_extractions_key",
          key="require_extractions_key",
          attr="use_wrapper",
          expected=True,
      ),
      dict(
          testcase_name="extraction_attributes_suffix",
          key="extraction_attributes_suffix",
          attr="attribute_suffix",
          expected="_props",
      ),
      dict(
          testcase_name="attribute_suffix",
          key="attribute_suffix",
          attr="attribute_suffix",
          expected="_props",
      ),
  )
  def test_none_legacy_key_is_stripped_without_overriding_defaults(
      self, key, attr, expected
  ):
    with warnings.catch_warnings():
      warnings.simplefilter("error", DeprecationWarning)
      handler, remaining = format_handler.FormatHandler.from_resolver_params(
          resolver_params={key: None, "fuzzy_alignment_threshold": 0.9},
          base_format_type=data.FormatType.YAML,
          base_use_fences=False,
          base_attribute_suffix="_props",
          base_use_wrapper=True,
          warn_on_legacy=True,
      )

    actual = getattr(handler, attr)
    if isinstance(expected, bool):
      self.assertIs(actual, expected)
    else:
      self.assertEqual(actual, expected)
    self.assertEqual(remaining, {"fuzzy_alignment_threshold": 0.9})


if __name__ == "__main__":
  absltest.main()
