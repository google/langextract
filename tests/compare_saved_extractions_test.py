# Copyright 2026 Google LLC.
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

"""Tests for comparing saved LangExtract extractions."""

import runpy
import unittest
from pathlib import Path

from langextract.core import data


_COMPARE_MODULE = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "examples"
        / "compare_saved_extractions.py"
    )
)


class CompareDocumentsTest(unittest.TestCase):

  def test_changed_extractions_match_by_class_before_order(self):
    interval = data.CharInterval(start_pos=8, end_pos=11)
    before = data.AnnotatedDocument(
        document_id="doc",
        text="Ana met Ana.",
        extractions=[
            data.Extraction(
                "person",
                "Ana",
                char_interval=interval,
                attributes={"source": "before"},
            ),
            data.Extraction(
                "speaker",
                "Ana",
                char_interval=interval,
                attributes={"source": "before"},
            ),
        ],
    )
    after = data.AnnotatedDocument(
        document_id="doc",
        text="Ana met Ana.",
        extractions=[
            data.Extraction(
                "speaker",
                "Ana",
                char_interval=interval,
                attributes={"source": "after"},
            ),
            data.Extraction(
                "person",
                "Ana",
                char_interval=interval,
                attributes={"source": "after"},
            ),
        ],
    )

    changes = _COMPARE_MODULE["compare_documents"](before, after)

    self.assertEqual(len(changes), 2)
    self.assertEqual(
        [
            (
                change["before"]["extraction_class"],
                change["after"]["extraction_class"],
            )
            for change in changes
        ],
        [("person", "person"), ("speaker", "speaker")],
    )
    self.assertTrue(all(change["status"] == "changed" for change in changes))


if __name__ == "__main__":
  unittest.main()
