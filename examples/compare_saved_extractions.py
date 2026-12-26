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

"""Compare two saved LangExtract JSONL results without running a model.

Usage:
    python examples/compare_saved_extractions.py before.jsonl after.jsonl

The files must contain the same documents with unchanged source text. Grounded
extractions are matched by their half-open character intervals. Extractions
without character intervals are skipped because they cannot be compared by
source position.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import langextract as lx
from langextract.core import data


def _signature(extraction: data.Extraction) -> str:
  """Return a stable signature used to match unchanged extractions."""
  return json.dumps(
      {
          "extraction_class": extraction.extraction_class,
          "extraction_text": extraction.extraction_text,
          "attributes": extraction.attributes or {},
      },
      ensure_ascii=False,
      sort_keys=True,
  )


def _describe(extraction: data.Extraction) -> dict[str, Any]:
  """Return the fields useful when reviewing an extraction change."""
  interval = extraction.char_interval
  return {
      "start": interval.start_pos,
      "end": interval.end_pos,
      "extraction_class": extraction.extraction_class,
      "extraction_text": extraction.extraction_text,
      "attributes": extraction.attributes or {},
  }


def _group_by_interval(
    document: data.AnnotatedDocument,
) -> dict[tuple[int, int], list[data.Extraction]]:
  """Group grounded extractions by their source character interval."""
  grouped: dict[tuple[int, int], list[data.Extraction]] = defaultdict(list)
  for extraction in document.extractions or []:
    interval = extraction.char_interval
    if (
        interval is None
        or interval.start_pos is None
        or interval.end_pos is None
    ):
      continue
    grouped[(interval.start_pos, interval.end_pos)].append(extraction)
  return grouped


def compare_documents(
    before: data.AnnotatedDocument,
    after: data.AnnotatedDocument,
) -> list[dict[str, Any]]:
  """Compare two annotations for the same unchanged source document."""
  if before.text != after.text:
    raise ValueError(
        f"Source text changed for document {before.document_id!r}; "
        "character offsets are only comparable when the source is identical."
    )

  old_by_interval = _group_by_interval(before)
  new_by_interval = _group_by_interval(after)
  changes: list[dict[str, Any]] = []

  for interval in sorted(set(old_by_interval) | set(new_by_interval)):
    old_items = old_by_interval.get(interval, [])
    new_items = new_by_interval.get(interval, [])

    # Match identical extractions first so duplicate spans do not create
    # false changes merely because their list order differs.
    new_by_signature: dict[str, list[data.Extraction]] = defaultdict(list)
    for item in new_items:
      new_by_signature[_signature(item)].append(item)

    unmatched_old: list[data.Extraction] = []
    for old_item in old_items:
      matches = new_by_signature[_signature(old_item)]
      if matches:
        matches.pop()
      else:
        unmatched_old.append(old_item)

    unmatched_new = [
        item
        for signature in sorted(new_by_signature)
        for item in new_by_signature[signature]
    ]

    # Prefer pairing changes with the same extraction class. Multiple
    # extractions can share a span, and list order may differ between files.
    new_by_class: dict[str | None, list[data.Extraction]] = defaultdict(list)
    for item in unmatched_new:
      new_by_class[item.extraction_class].append(item)

    same_class_pairs: list[tuple[data.Extraction, data.Extraction]] = []
    remaining_old: list[data.Extraction] = []
    for old_item in unmatched_old:
      candidates = new_by_class[old_item.extraction_class]
      if candidates:
        same_class_pairs.append((old_item, candidates.pop(0)))
      else:
        remaining_old.append(old_item)

    remaining_new = [
        item for candidates in new_by_class.values() for item in candidates
    ]

    for old_item, new_item in same_class_pairs:
      changes.append({
          "status": "changed",
          "before": _describe(old_item),
          "after": _describe(new_item),
      })

    # Pair any remaining values as changes; unpaired values are additions
    # or removals.
    paired_count = min(len(remaining_old), len(remaining_new))
    for index in range(paired_count):
      changes.append({
          "status": "changed",
          "before": _describe(remaining_old[index]),
          "after": _describe(remaining_new[index]),
      })

    for item in remaining_old[paired_count:]:
      changes.append({"status": "removed", "before": _describe(item)})

    for item in remaining_new[paired_count:]:
      changes.append({"status": "added", "after": _describe(item)})

  return changes


def compare_files(before_path: Path, after_path: Path) -> dict[str, Any]:
  """Load two JSONL files and compare matching documents."""
  before_documents = {
      document.document_id: document
      for document in lx.io.load_annotated_documents_jsonl(
          before_path, show_progress=False
      )
  }
  after_documents = {
      document.document_id: document
      for document in lx.io.load_annotated_documents_jsonl(
          after_path, show_progress=False
      )
  }

  if before_documents.keys() != after_documents.keys():
    raise ValueError(
        "The JSONL files must contain the same document IDs. Only before:"
        f" {sorted(before_documents.keys() - after_documents.keys())}; only"
        f" after: {sorted(after_documents.keys() - before_documents.keys())}"
    )

  report = []
  for document_id in sorted(before_documents):
    changes = compare_documents(
        before_documents[document_id], after_documents[document_id]
    )
    if changes:
      report.append({"document_id": document_id, "changes": changes})

  return {
      "summary": {
          "documents_compared": len(before_documents),
          "documents_with_changes": len(report),
          "added": sum(
              change["status"] == "added"
              for document in report
              for change in document["changes"]
          ),
          "removed": sum(
              change["status"] == "removed"
              for document in report
              for change in document["changes"]
          ),
          "changed": sum(
              change["status"] == "changed"
              for document in report
              for change in document["changes"]
          ),
      },
      "documents": report,
  }


def main() -> None:
  parser = argparse.ArgumentParser(
      description=(
          "Compare two saved LangExtract JSONL results by source offsets."
      )
  )
  parser.add_argument("before", type=Path, help="Earlier JSONL result")
  parser.add_argument("after", type=Path, help="Later JSONL result")
  args = parser.parse_args()

  result = compare_files(args.before, args.after)
  print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
