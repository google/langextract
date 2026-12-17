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

"""Tests for CJK equivalent-ideograph normalization."""

from absl.testing import absltest
from absl.testing import parameterized

from langextract.core import unicode_utils


class NormalizeEquivalentIdeographsTest(parameterized.TestCase):
  """Tests for normalize_equivalent_ideographs."""

  @parameterized.named_parameters(
      dict(
          testcase_name="cjk_radical_supplement_qi",
          # ⻬ (CJK RADICAL SIMPLIFIED QI) -> 齐 (U+9F50)
          raw="\u2eec",
          expected="\u9f50",
      ),
      dict(
          testcase_name="cjk_radical_supplement_min",
          # ⺠ (CJK RADICAL CIVILIAN) -> 民 (U+6C11)
          raw="\u2ea0",
          expected="\u6c11",
      ),
      dict(
          testcase_name="kangxi_radical_ten",
          # ⼗ (KANGXI RADICAL TEN) -> 十 (U+5341)
          raw="\u2f17",
          expected="\u5341",
      ),
      dict(
          testcase_name="kangxi_radical_person",
          # ⼈ (KANGXI RADICAL PERSON) -> 人 (U+4EBA)
          raw="\u2f08",
          expected="\u4eba",
      ),
      dict(
          testcase_name="cjk_stroke",
          # ㇐ (CJK STROKE H) -> 一 (U+4E00)
          raw="\u31d0",
          expected="\u4e00",
      ),
  )
  def test_maps_radicals_to_equivalent_ideographs(self, raw, expected):
    self.assertEqual(
        unicode_utils.normalize_equivalent_ideographs(raw), expected
    )

  def test_maps_radicals_inside_larger_text(self):
    self.assertEqual(
        unicode_utils.normalize_equivalent_ideographs("他住在\u2eec城。"),
        "他住在\u9f50城。",
    )

  def test_text_without_radicals_is_unchanged(self):
    for text in (
        "Alice",
        "齐城",
        "",
        "123.45",
        " mixed  ascii/中文 \u4e2d\u6587 ",
    ):
      with self.subTest(text=text):
        self.assertEqual(
            unicode_utils.normalize_equivalent_ideographs(text), text
        )

  def test_normalization_is_length_preserving(self):
    # Every substitution is 1:1 so character offsets stay valid.
    raw = "\u2eec\u2ea0\u2f17 ABC"
    normalized = unicode_utils.normalize_equivalent_ideographs(raw)
    self.assertEqual(len(normalized), len(raw))

  def test_normalization_is_idempotent(self):
    raw = "\u2eec\u57ce"
    once = unicode_utils.normalize_equivalent_ideographs(raw)
    twice = unicode_utils.normalize_equivalent_ideographs(once)
    self.assertEqual(once, twice)

  def test_does_not_apply_broader_nfkc_forms(self):
    # The mapping covers CJK radicals and strokes only; compatibility
    # forms such as ligatures and fullwidth letters are left untouched.
    for text in ("\ufb01", "\uff21\uff22", "\uff8a", "\u00bd", "\u216b"):
      with self.subTest(text=text):
        self.assertEqual(
            unicode_utils.normalize_equivalent_ideographs(text), text
        )


class NormalizeEquivalentIdeographsInDataTest(parameterized.TestCase):
  """Tests for normalize_equivalent_ideographs_in_data."""

  def test_recursively_normalizes_strings_in_nested_structures(self):
    value = {
        "city": "\u2eec",
        "details": ["\u2ea0", {"note": "\u2f17"}],
        "count": 3,
        "flag": None,
    }
    normalized = unicode_utils.normalize_equivalent_ideographs_in_data(value)
    self.assertEqual(
        normalized,
        {
            "city": "\u9f50",
            "details": ["\u6c11", {"note": "\u5341"}],
            "count": 3,
            "flag": None,
        },
    )

  def test_dict_keys_are_left_unchanged(self):
    value = {"\u2eec": "\u2ea0"}
    normalized = unicode_utils.normalize_equivalent_ideographs_in_data(value)
    self.assertEqual(normalized, {"\u2eec": "\u6c11"})

  def test_tuples_are_normalized(self):
    normalized = unicode_utils.normalize_equivalent_ideographs_in_data((
        "\u2eec",
    ))
    self.assertEqual(normalized, ("\u9f50",))

  def test_non_string_scalars_pass_through(self):
    for value in (3, 3.5, None, True):
      with self.subTest(value=value):
        self.assertEqual(
            unicode_utils.normalize_equivalent_ideographs_in_data(value),
            value,
        )


if __name__ == "__main__":
  absltest.main()
