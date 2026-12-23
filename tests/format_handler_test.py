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

  @parameterized.named_parameters(
      dict(testcase_name="json", format_type=data.FormatType.JSON),
      dict(testcase_name="yaml", format_type=data.FormatType.YAML),
  )
  def test_roundtrip_embedded_code_fences(self, format_type):
    handler = format_handler.FormatHandler(
        format_type=format_type,
        use_wrapper=True,
        use_fences=True,
    )
    code_snippet = "```python\nprint(1)\n```"
    extractions = [
        data.Extraction(extraction_class="code", extraction_text=code_snippet)
    ]

    formatted = handler.format_extraction_example(extractions)
    parsed = handler.parse_output(formatted)

    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0]["code"], code_snippet)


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

  @parameterized.named_parameters(
      dict(
          testcase_name="four_backtick_outer_fence",
          format_type=data.FormatType.JSON,
          raw_output=(
              "````json\n"
              '{"extractions": [{"code": "```python\\nprint(1)\\n```"}]}\n'
              "````"
          ),
          expected_code="```python\nprint(1)\n```",
      ),
      dict(
          testcase_name="yaml_indented_block_scalar",
          format_type=data.FormatType.YAML,
          raw_output=(
              "```yaml\n"
              "extractions:\n"
              "  - code: |\n"
              "      ```python\n"
              "      print(1)\n"
              "      ```\n"
              "```"
          ),
          expected_code="```python\nprint(1)\n```",
      ),
      dict(
          testcase_name="unfenced_json_with_embedded_backticks",
          format_type=data.FormatType.JSON,
          raw_output=(
              '{"extractions": [{"code": "```python\\nprint(1)\\n```"}]}'
          ),
          expected_code="```python\nprint(1)\n```",
      ),
      dict(
          testcase_name="single_line_fenced_json",
          format_type=data.FormatType.JSON,
          raw_output='```json {"extractions": [{"code": "x"}]}```',
          expected_code="x",
      ),
      dict(
          testcase_name="same_line_closing_fence",
          format_type=data.FormatType.JSON,
          raw_output='```json\n{"extractions": [{"code": "x"}]}```',
          expected_code="x",
      ),
      dict(
          testcase_name="same_line_closing_fence_with_trailing_newline",
          format_type=data.FormatType.JSON,
          raw_output='```json\n{"extractions": [{"code": "x"}]}```\n\n',
          expected_code="x",
      ),
      dict(
          testcase_name="longer_closing_fence_than_opening",
          format_type=data.FormatType.JSON,
          raw_output='```json\n{"extractions": [{"code": "x"}]}\n````',
          expected_code="x",
      ),
  )
  def test_parse_nested_and_compact_code_fences(
      self, format_type, raw_output, expected_code
  ):
    handler = format_handler.FormatHandler(
        format_type=format_type,
        use_wrapper=True,
        use_fences=True,
    )

    parsed = handler.parse_output(raw_output)

    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0]["code"], expected_code)

  @parameterized.named_parameters(
      dict(
          testcase_name="unclosed_repeated_backticks",
          malformed_input="`" * 20_000 + "x",
      ),
      dict(
          testcase_name="unclosed_single_line_tag",
          malformed_input="```" + "a" * 50_000,
      ),
      dict(
          testcase_name="repeated_unclosed_fence_lines",
          malformed_input="```json\n" * 5_000,
      ),
      dict(
          testcase_name="unclosed_outer_fence_ending_with_indented_inner_fence",
          malformed_input=(
              "```yaml\nextractions:\n  - code: |\n      ```python\n"
              "      print(1)\n      ```"
          ),
          format_type=data.FormatType.YAML,
      ),
  )
  def test_malformed_unclosed_fences_remain_linear_time(
      self, malformed_input, format_type=data.FormatType.JSON
  ):
    handler = format_handler.FormatHandler(
        format_type=format_type,
        use_wrapper=True,
        use_fences=True,
        strict_fences=True,
    )

    with self.assertRaises(exceptions.FormatParseError):
      handler.parse_output(malformed_input)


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


class YamlAliasRejectionTest(parameterized.TestCase):
  """Regression tests ensuring YAML aliases and alias ladders are rejected."""

  def test_shared_attributes_round_trip_without_aliases(self):
    handler = format_handler.FormatHandler(
        format_type=data.FormatType.YAML, use_fences=False
    )
    shared_list = ["red", "blue"]
    shared_dict = {"team": shared_list}
    extractions = [
        data.Extraction("person", "Alice", attributes=shared_dict),
        data.Extraction("person", "Bob", attributes=shared_dict),
        data.Extraction("person", "Carol", attributes={"team": shared_list}),
    ]

    formatted = handler.format_extraction_example(extractions)

    self.assertNotIn("&", formatted)
    self.assertNotIn("*", formatted)
    self.assertEqual(
        handler.parse_output(formatted),
        [
            {"person": "Alice", "person_attributes": {"team": ["red", "blue"]}},
            {"person": "Bob", "person_attributes": {"team": ["red", "blue"]}},
            {"person": "Carol", "person_attributes": {"team": ["red", "blue"]}},
        ],
    )

  def test_circular_dict_attributes_raise_value_error(self):
    handler = format_handler.FormatHandler(
        format_type=data.FormatType.YAML, use_fences=False
    )
    attributes = {}
    attributes["self"] = attributes
    extraction = data.Extraction("person", "Alice", attributes=attributes)

    with self.assertRaisesRegex(
        ValueError,
        r"^Circular reference detected while formatting YAML example\.$",
    ):
      handler.format_extraction_example([extraction])

  def test_circular_list_attributes_raise_value_error(self):
    handler = format_handler.FormatHandler(
        format_type=data.FormatType.YAML, use_fences=False
    )
    nested = []
    nested.append(nested)
    extraction = data.Extraction(
        "person", "Alice", attributes={"cycle": nested}
    )

    with self.assertRaisesRegex(
        ValueError,
        r"^Circular reference detected while formatting YAML example\.$",
    ):
      handler.format_extraction_example([extraction])

  def test_resolver_respects_parse_error_suppression_for_aliases(self):
    handler = format_handler.FormatHandler(
        format_type=data.FormatType.YAML, use_fences=False
    )
    instance = resolver.Resolver(format_handler=handler)
    output = "extractions:\n  - &a {person: Alice}\n  - *a"

    with self.assertRaisesRegex(
        resolver.ResolverParsingError, "YAML aliases are not allowed"
    ):
      instance.resolve(output, suppress_parse_errors=False)
    self.assertEqual(instance.resolve(output, suppress_parse_errors=True), [])

  @parameterized.named_parameters(
      dict(
          testcase_name="direct_alias",
          yaml_output=textwrap.dedent("""\
              ```yaml
              a: &a
                person: Alice
              extractions:
                - *a
              ```"""),
      ),
      dict(
          testcase_name="merge_key_alias_ladder",
          yaml_output=textwrap.dedent("""\
              ```yaml
              a: &a {person: Alice}
              b: &b {<<: [*a, *a]}
              extractions:
                - <<: [*b, *b]
              ```"""),
      ),
      dict(
          testcase_name="think_tag_fallback_with_alias",
          yaml_output=textwrap.dedent("""\
              <think>Let me think...</think>
              a: &a {person: Alice}
              extractions:
                - <<: [*a, *a]"""),
      ),
      dict(
          testcase_name="alias_in_mapping_key",
          yaml_output=textwrap.dedent("""\
              ```yaml
              k: &k person
              extractions:
                - *k: Alice
              ```"""),
      ),
  )
  def test_yaml_rejects_aliases_and_merge_key_amplification(self, yaml_output):
    handler = format_handler.FormatHandler(
        format_type=data.FormatType.YAML,
        use_wrapper=True,
        wrapper_key="extractions",
        use_fences=True,
    )
    with self.assertRaisesRegex(
        exceptions.FormatParseError, "YAML aliases are not allowed"
    ):
      handler.parse_output(yaml_output)

  def test_yaml_with_think_tags_parses_without_aliases(self):
    handler = format_handler.FormatHandler(
        format_type=data.FormatType.YAML,
        use_wrapper=True,
        wrapper_key="extractions",
        use_fences=False,
    )
    yaml_output = textwrap.dedent("""\
        <think>Analyzing text...</think>
        extractions:
          - person: Alice""")
    parsed = handler.parse_output(yaml_output)
    self.assertLen(parsed, 1)
    self.assertEqual(parsed[0]["person"], "Alice")

  @parameterized.named_parameters(
      dict(
          testcase_name="unreferenced_anchor",
          yaml_output=textwrap.dedent("""\
              extractions:
                - &a
                  person: Alice"""),
          expected=[{"person": "Alice"}],
      ),
      dict(
          testcase_name="inline_non_alias_merge_mapping",
          yaml_output=textwrap.dedent("""\
              extractions:
                - <<: {person: Alice}"""),
          expected=[{"person": "Alice"}],
      ),
      dict(
          testcase_name="alias_like_literal_scalars",
          yaml_output=textwrap.dedent("""\
              extractions:
                - person: "*example"
                  person_attributes:
                    note: "A & B"
              """),
          expected=[
              {"person": "*example", "person_attributes": {"note": "A & B"}}
          ],
      ),
  )
  def test_yaml_allows_non_alias_constructs(self, yaml_output, expected):
    handler = format_handler.FormatHandler(
        format_type=data.FormatType.YAML,
        use_wrapper=True,
        wrapper_key="extractions",
        use_fences=False,
    )
    self.assertEqual(handler.parse_output(yaml_output), expected)


if __name__ == "__main__":
  absltest.main()
