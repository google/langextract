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

"""Centralized format handler for prompts and parsing."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence
import warnings

import yaml

from langextract.core import data
from langextract.core import exceptions

ExtractionValueType = str | int | float | dict | list | None

_JSON_FORMAT = "json"
_YAML_FORMAT = "yaml"
_YML_FORMAT = "yml"

_FENCE_START = r"```"
_LANGUAGE_TAG = r"(?P<lang>[A-Za-z0-9_+-]+)?"
_FENCE_NEWLINE = r"(?:\s*\n)?"
_FENCE_BODY = r"(?P<body>[\s\S]*?)"
_FENCE_END = r"```"

_FENCE_RE = re.compile(
    _FENCE_START + _LANGUAGE_TAG + _FENCE_NEWLINE + _FENCE_BODY + _FENCE_END,
    re.MULTILINE,
)

_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>\s*", re.IGNORECASE)

_JSON_WHITESPACE = " \t\r\n"


def _slice_json_region(text: str) -> str:
  """Returns the substring spanning the first JSON object or array.

  Models sometimes wrap the JSON payload in explanatory prose. This trims
  such prose by scanning from the first opening bracket to its matching
  close, tracking strings so brackets inside values are ignored. When no
  opening bracket exists or brackets never balance (malformed output), the
  full text from the first bracket (or the input unchanged) is returned.
  """
  start = -1
  for i, ch in enumerate(text):
    if ch in "{[":
      start = i
      break
  if start < 0:
    return text

  depth = 0
  in_string = False
  i = start
  n = len(text)
  while i < n:
    ch = text[i]
    if in_string:
      if ch == "\\":
        i += 2
        continue
      if ch == '"':
        in_string = False
    elif ch == '"':
      in_string = True
    elif ch in "{[":
      depth += 1
    elif ch in "}]":
      depth -= 1
      if depth == 0:
        return text[start : i + 1]
    i += 1
  return text[start:]


def _escape_unescaped_quotes(text: str) -> str:
  """Escapes double quotes that appear inside JSON string values.

  A quote encountered inside a string is treated as the string's closing
  quote only when the next non-whitespace character is a structural JSON
  delimiter (or the input ends); otherwise it is escaped. This repairs the
  common "unescaped quote inside a value" malformation.
  """
  out: list[str] = []
  in_string = False
  i = 0
  n = len(text)
  while i < n:
    ch = text[i]
    if not in_string:
      if ch == '"':
        in_string = True
      out.append(ch)
      i += 1
      continue

    if ch == "\\" and i + 1 < n:
      out.append(ch)
      out.append(text[i + 1])
      i += 2
      continue

    if ch == '"':
      j = i + 1
      while j < n and text[j] in _JSON_WHITESPACE:
        j += 1
      if j >= n or text[j] in ",:}]":
        in_string = False
        out.append(ch)
      else:
        out.append('\\"')
      i += 1
      continue

    out.append(ch)
    i += 1
  return "".join(out)


def _remove_trailing_commas(text: str) -> str:
  """Removes commas that directly precede a closing brace or bracket.

  The scan is string-aware, so commas inside string values are preserved.
  A comma is dropped when the next non-whitespace, non-comma character is
  a closing brace or bracket, which also handles repeated empty elements.
  """
  out: list[str] = []
  in_string = False
  i = 0
  n = len(text)
  while i < n:
    ch = text[i]
    if in_string:
      if ch == "\\" and i + 1 < n:
        out.append(ch)
        out.append(text[i + 1])
        i += 2
        continue
      if ch == '"':
        in_string = False
      out.append(ch)
      i += 1
      continue

    if ch == '"':
      in_string = True
      out.append(ch)
      i += 1
      continue

    if ch == ",":
      j = i + 1
      while j < n and (text[j] in _JSON_WHITESPACE or text[j] == ","):
        j += 1
      if j < n and text[j] in "}]":
        i += 1
        continue

    out.append(ch)
    i += 1
  return "".join(out)


def _normalize_format_type(
    format_type: data.FormatType | str | None,
) -> data.FormatType:
  """Normalize a FormatType enum, string, or None into a FormatType enum."""
  if format_type is None:
    return data.FormatType.JSON
  if isinstance(format_type, data.FormatType):
    return format_type
  if isinstance(format_type, str):
    return data.FormatType(format_type.strip().lower())
  if hasattr(format_type, "value") and isinstance(format_type.value, str):
    return data.FormatType(format_type.value.strip().lower())
  raise TypeError(
      "format_type must be a FormatType enum or string ('json', 'yaml'), "
      f"got {type(format_type).__name__}"
  )


class FormatHandler:
  """Handles all format-specific logic for prompts and parsing.

  This class centralizes format handling for JSON and YAML outputs,
  including fence detection, wrapper management, and parsing.

  Attributes:
    format_type: The output format ('json' or 'yaml').
    use_wrapper: Whether to wrap extractions in a container dictionary.
    wrapper_key: The key name for the container dictionary (e.g., creates
      {"extractions": [...]} instead of just [...]).
    use_fences: Whether to use code fences in formatted output.
    attribute_suffix: Suffix for attribute fields in extractions.
    strict_fences: Whether to enforce strict fence validation.
    allow_top_level_list: Whether to allow top-level lists in parsing.
  """

  def __init__(
      self,
      format_type: data.FormatType | str | None = data.FormatType.JSON,
      use_wrapper: bool = True,
      wrapper_key: str | None = None,
      use_fences: bool = True,
      attribute_suffix: str = data.ATTRIBUTE_SUFFIX,
      strict_fences: bool = False,
      allow_top_level_list: bool = True,
  ) -> None:
    """Initialize format handler.

    Args:
      format_type: Output format type enum or string ('json', 'yaml').
      use_wrapper: Whether to wrap extractions in a container dictionary.
        True: {"extractions": [...]}, False: [...]
      wrapper_key: Key name for the container dictionary. When use_wrapper=True:
        - If None: defaults to EXTRACTIONS_KEY ("extractions")
        - If provided: uses the specified key as container
        When use_wrapper=False, this parameter is ignored.
      use_fences: Whether to use ```json or ```yaml fences.
      attribute_suffix: Suffix for attribute fields.
      strict_fences: If True, require exact fence format. If False, be lenient
        with model output variations.
      allow_top_level_list: Allow top-level list when not strict and
        wrapper not required.
    """
    self.format_type = _normalize_format_type(format_type)
    self.use_wrapper = use_wrapper
    if use_wrapper:
      self.wrapper_key = (
          wrapper_key if wrapper_key is not None else data.EXTRACTIONS_KEY
      )
    else:
      self.wrapper_key = None
    self.use_fences = use_fences
    self.attribute_suffix = attribute_suffix
    self.strict_fences = strict_fences
    self.allow_top_level_list = allow_top_level_list

  def __repr__(self) -> str:
    return (
        "FormatHandler("
        f"format_type={self.format_type!r}, use_wrapper={self.use_wrapper}, "
        f"wrapper_key={self.wrapper_key!r}, use_fences={self.use_fences}, "
        f"attribute_suffix={self.attribute_suffix!r}, "
        f"strict_fences={self.strict_fences}, "
        f"allow_top_level_list={self.allow_top_level_list})"
    )

  def format_extraction_example(
      self, extractions: list[data.Extraction]
  ) -> str:
    """Format extractions for a prompt example.

    Args:
      extractions: List of extractions to format

    Returns:
      Formatted string for the prompt
    """
    items = [
        {
            ext.extraction_class: ext.extraction_text,
            f"{ext.extraction_class}{self.attribute_suffix}": (
                ext.attributes or {}
            ),
        }
        for ext in extractions
    ]

    if self.use_wrapper and self.wrapper_key:
      payload = {self.wrapper_key: items}
    else:
      payload = items

    if self.format_type == data.FormatType.YAML:
      formatted = yaml.safe_dump(
          payload, default_flow_style=False, sort_keys=False
      )
    else:
      formatted = json.dumps(payload, indent=2, ensure_ascii=False)

    return self._add_fences(formatted) if self.use_fences else formatted

  def parse_output(
      self, text: str, *, strict: bool | None = None
  ) -> Sequence[Mapping[str, ExtractionValueType]]:
    """Parse model output to extract data.

    Args:
      text: Raw model output.
      strict: If True, enforce strict schema validation. When strict is
        True, always require wrapper object if wrapper_key is configured,
        reject top-level lists even if allow_top_level_list is True, and
        enforce exact format compliance.

    Returns:
      List of extraction dictionaries.

    Note:
      In non-strict mode, slightly malformed JSON is repaired on a
      best-effort basis (control characters inside strings, prose wrapped
      around the payload, unescaped quotes inside string values, and
      trailing commas) before raising a parse error.

    Raises:
      FormatError: Various subclasses for specific parsing failures.
    """
    if not text:
      raise exceptions.FormatParseError("Empty or invalid input string.")

    content = self._extract_content(text)

    try:
      parsed = self._parse_with_fallback(content, strict)
    except (yaml.YAMLError, json.JSONDecodeError) as e:
      msg = (
          f"Failed to parse {self.format_type.value.upper()} content:"
          f" {str(e)[:200]}"
      )
      raise exceptions.FormatParseError(msg) from e

    if parsed is None:
      if self.use_wrapper:
        raise exceptions.FormatParseError(
            f"Content must be a mapping with an '{self.wrapper_key}' key."
        )
      else:
        raise exceptions.FormatParseError(
            "Content must be a list of extractions or a dict."
        )

    require_wrapper = self.wrapper_key is not None and (
        self.use_wrapper or bool(strict)
    )

    if isinstance(parsed, dict):
      if require_wrapper:
        if self.wrapper_key not in parsed:
          raise exceptions.FormatParseError(
              f"Content must contain an '{self.wrapper_key}' key."
          )
        items = parsed[self.wrapper_key]
      else:
        if data.EXTRACTIONS_KEY in parsed:
          items = parsed[data.EXTRACTIONS_KEY]
        elif self.wrapper_key and self.wrapper_key in parsed:
          items = parsed[self.wrapper_key]
        else:
          items = [parsed]
    elif isinstance(parsed, list):
      if require_wrapper and (strict or not self.allow_top_level_list):
        raise exceptions.FormatParseError(
            f"Content must be a mapping with an '{self.wrapper_key}' key."
        )
      if strict and self.use_wrapper:
        raise exceptions.FormatParseError(
            "Strict mode requires a wrapper object."
        )
      if not self.allow_top_level_list:
        raise exceptions.FormatParseError("Top-level list is not allowed.")
      # Some models return [...] instead of {"extractions": [...]}.
      items = parsed
    else:
      raise exceptions.FormatParseError(
          f"Expected list or dict, got {type(parsed)}"
      )

    if not isinstance(items, list):
      raise exceptions.FormatParseError(
          "The extractions must be a sequence (list) of mappings."
      )

    for item in items:
      if not isinstance(item, dict):
        raise exceptions.FormatParseError(
            "Each item in the sequence must be a mapping."
        )
      for k in item.keys():
        if not isinstance(k, str):
          raise exceptions.FormatParseError(
              "All extraction keys must be strings (got a non-string key)."
          )

    return items

  def _add_fences(self, content: str) -> str:
    """Add code fences around content."""
    fence_type = self.format_type.value
    return f"```{fence_type}\n{content.strip()}\n```"

  def _is_valid_language_tag(
      self, lang: str | None, valid_tags: dict[data.FormatType, set[str]]
  ) -> bool:
    """Check if language tag is valid for the format type."""
    if lang is None:
      return True
    tag = lang.strip().lower()
    return tag in valid_tags.get(self.format_type, set())

  def _parse_with_fallback(self, content: str, strict: bool):
    """Parse content, retrying without <think> tags and with repairs."""
    try:
      if self.format_type == data.FormatType.YAML:
        return yaml.safe_load(content)
      return json.loads(content)
    except (yaml.YAMLError, json.JSONDecodeError):
      if strict:
        raise
      # Reasoning models (DeepSeek-R1, QwQ) emit <think> tags before JSON.
      if _THINK_TAG_RE.search(content):
        content = _THINK_TAG_RE.sub("", content).strip()
        if self.format_type == data.FormatType.YAML:
          return yaml.safe_load(content)
      if self.format_type == data.FormatType.YAML:
        raise
      return self._parse_json_lenient(content)

  def _parse_json_lenient(self, content: str) -> Any:
    """Parses JSON with best-effort repairs for common LLM mistakes.

    Applied only in non-strict mode. Repairs are tried in order of
    increasing aggressiveness and the first successful parse wins:

    1. Control characters inside strings (``json.loads`` strict=False).
    2. Explanatory prose wrapped around the JSON payload.
    3. Unescaped double quotes inside string values.
    4. Trailing commas before closing braces or brackets.

    Raises:
      json.JSONDecodeError: If the content cannot be parsed even with the
        repairs above.
    """
    # Repair 1: allow control characters inside strings.
    try:
      return json.loads(content, strict=False)
    except json.JSONDecodeError:
      pass

    # Repair 2: trim any prose wrapped around the JSON payload.
    region = _slice_json_region(content)

    # Repairs 3 and 4 (and their combination), least destructive first.
    quote_fixed = _escape_unescaped_quotes(region)
    comma_fixed = _remove_trailing_commas(region)
    for candidate in (
        quote_fixed,
        comma_fixed,
        _remove_trailing_commas(quote_fixed),
    ):
      if candidate == region:
        continue
      try:
        return json.loads(candidate, strict=False)
      except json.JSONDecodeError:
        continue

    # All repairs failed; raise a JSONDecodeError for the caller to wrap.
    return json.loads(region, strict=False)

  def _extract_content(self, text: str) -> str:
    """Extract content from text, handling fences if configured.

    Args:
      text: Input text that may contain fenced blocks

    Returns:
      Extracted content

    Raises:
      FormatParseError: When fences required but not found or multiple
        blocks found.
    """
    if not self.use_fences:
      return text.strip()

    matches = list(_FENCE_RE.finditer(text))

    valid_tags = {
        data.FormatType.YAML: {_YAML_FORMAT, _YML_FORMAT},
        data.FormatType.JSON: {_JSON_FORMAT},
    }

    candidates = [
        m
        for m in matches
        if self._is_valid_language_tag(m.group("lang"), valid_tags)
    ]

    if self.strict_fences:
      if len(candidates) != 1:
        if len(candidates) == 0:
          raise exceptions.FormatParseError(
              "Input string does not contain valid fence markers."
          )
        else:
          raise exceptions.FormatParseError(
              "Multiple fenced blocks found. Expected exactly one."
          )
      return candidates[0].group("body").strip()

    if len(candidates) == 1:
      return candidates[0].group("body").strip()
    elif len(candidates) > 1:
      raise exceptions.FormatParseError(
          "Multiple fenced blocks found. Expected exactly one."
      )

    if matches:
      if not self.strict_fences and len(matches) == 1:
        return matches[0].group("body").strip()
      raise exceptions.FormatParseError(
          f"No {self.format_type.value} code block found."
      )

    return text.strip()

  # ---- Backward compatibility methods (to be removed in v2.0.0) ----

  _LEGACY_FORMAT_KEYS = frozenset({
      "fence_output",
      "format_type",
      "strict_fences",
      "require_extractions_key",
      "extraction_attributes_suffix",
      "attribute_suffix",
      "format_handler",
  })

  @classmethod
  def from_resolver_params(
      cls,
      *,
      resolver_params: dict | None,
      base_format_type: data.FormatType,
      base_use_fences: bool,
      base_attribute_suffix: str = data.ATTRIBUTE_SUFFIX,
      base_use_wrapper: bool = True,
      base_wrapper_key: str | None = data.EXTRACTIONS_KEY,
      warn_on_legacy: bool = True,
  ) -> tuple[FormatHandler, dict]:
    """Create FormatHandler from resolver_params with legacy support.

    This method handles backward compatibility for legacy resolver parameters
    and will be removed in v2.0.0.

    Args:
      resolver_params: May contain legacy keys or a 'format_handler'.
      base_format_type: Default format when not overridden.
      base_use_fences: Default fence usage from the model.
      base_attribute_suffix: Default attribute suffix.
      base_use_wrapper: Default wrapper behavior.
      base_wrapper_key: Default wrapper key.
      warn_on_legacy: If True, emit DeprecationWarnings.

    Returns:
      (format_handler, remaining_resolver_params)
    """
    rp = dict(resolver_params or {})

    handler = rp.pop("format_handler", None)
    if handler is not None:
      for k in cls._LEGACY_FORMAT_KEYS:
        rp.pop(k, None)
      return handler, rp

    kwargs = {
        "format_type": base_format_type,
        "use_fences": base_use_fences,
        "attribute_suffix": base_attribute_suffix,
        "use_wrapper": base_use_wrapper,
        "wrapper_key": base_wrapper_key if base_use_wrapper else None,
    }

    mapping = {
        "fence_output": "use_fences",
        "format_type": "format_type",
        "strict_fences": "strict_fences",
        "require_extractions_key": "use_wrapper",
        "extraction_attributes_suffix": "attribute_suffix",
        "attribute_suffix": "attribute_suffix",
    }

    used_legacy = []
    for legacy_key, fh_key in mapping.items():
      val = rp.pop(legacy_key, None)
      if val is None:
        continue
      if fh_key == "format_type":
        val = _normalize_format_type(val)
      kwargs[fh_key] = val
      used_legacy.append(legacy_key)

    if warn_on_legacy and used_legacy:
      warnings.warn(
          "Resolver legacy params are deprecated and will be removed in"
          f" v2.0.0: {used_legacy}. Pass a FormatHandler explicitly via"
          " `resolver_params={'format_handler': FormatHandler(...)}` or rely"
          " on defaults configured by the model.",
          DeprecationWarning,
          stacklevel=3,
      )

    handler = cls(**kwargs)
    return handler, rp

  @classmethod
  def from_kwargs(cls, **kwargs) -> FormatHandler:
    """Create FormatHandler from legacy resolver keyword arguments.

    This method will be removed in v2.0.0.

    Args:
      **kwargs: Legacy parameters like fence_output, format_type, etc.

    Returns:
      FormatHandler configured with legacy parameters.
    """
    legacy_params = {
        "fence_output",
        "format_type",
        "strict_fences",
        "require_extractions_key",
    }
    used_legacy = legacy_params.intersection(kwargs.keys())

    if used_legacy:
      warnings.warn(
          f"Using legacy Resolver parameters {used_legacy} is deprecated. "
          "Please use FormatHandler directly. "
          "This compatibility layer will be removed in v2.0.0.",
          DeprecationWarning,
          stacklevel=3,
      )

    fence_output = kwargs.pop("fence_output", True)
    format_type = kwargs.pop("format_type", None)
    strict_fences = kwargs.pop("strict_fences", False)
    require_extractions_key = kwargs.pop("require_extractions_key", True)
    attribute_suffix = kwargs.pop("attribute_suffix", data.ATTRIBUTE_SUFFIX)

    if format_type is None:
      format_type = data.FormatType.JSON
    elif hasattr(format_type, "value"):
      pass
    else:
      format_type = (
          data.FormatType.JSON
          if str(format_type).lower() == "json"
          else data.FormatType.YAML
      )

    return cls(
        format_type=format_type,
        use_wrapper=require_extractions_key,
        wrapper_key=data.EXTRACTIONS_KEY if require_extractions_key else None,
        use_fences=fence_output,
        strict_fences=strict_fences,
        attribute_suffix=attribute_suffix,
    )
