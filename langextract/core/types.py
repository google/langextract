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

"""Core data types for LangExtract."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import enum
import textwrap
from typing import TypeAlias

__all__ = [
    'ScoredOutput',
    'TokenUsage',
    'FormatType',
    'ConstraintType',
    'Constraint',
    'JsonSchema',
    'JsonValue',
]

JsonValue: TypeAlias = (
    str
    | int
    | float
    | bool
    | None
    | Mapping[str, 'JsonValue']
    | Sequence['JsonValue']
)
JsonSchema: TypeAlias = Mapping[str, JsonValue]


class FormatType(enum.Enum):
  """Enumeration of prompt output formats."""

  YAML = 'yaml'
  JSON = 'json'


class ConstraintType(enum.Enum):
  """Enumeration of constraint types."""

  NONE = 'none'


@dataclasses.dataclass
class Constraint:
  """Represents a constraint for model output decoding.

  Attributes:
    constraint_type: The type of constraint applied.
  """

  constraint_type: ConstraintType = ConstraintType.NONE


@dataclasses.dataclass(frozen=True)
class TokenUsage:
  """Token usage statistics returned by a language model provider."""

  input_tokens: int = 0
  output_tokens: int = 0
  total_tokens: int = 0
  cached_tokens: int = 0
  api_calls: int = 0

  def __add__(self, other: TokenUsage) -> TokenUsage:
    if not isinstance(other, TokenUsage):
      return NotImplemented
    return TokenUsage(
        input_tokens=self.input_tokens + other.input_tokens,
        output_tokens=self.output_tokens + other.output_tokens,
        total_tokens=self.total_tokens + other.total_tokens,
        cached_tokens=self.cached_tokens + other.cached_tokens,
        api_calls=self.api_calls + other.api_calls,
    )


@dataclasses.dataclass(frozen=True)
class ScoredOutput:
  """Scored output from language model inference."""

  score: float | None = None
  output: str | None = None
  usage: TokenUsage | None = dataclasses.field(default=None, compare=False)

  def __str__(self) -> str:
    score_str = '-' if self.score is None else f'{self.score:.2f}'
    if self.output is None:
      return f'Score: {score_str}\nOutput: None'
    formatted_lines = textwrap.indent(self.output, prefix='  ')
    return f'Score: {score_str}\nOutput:\n{formatted_lines}'
