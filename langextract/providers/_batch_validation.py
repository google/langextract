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

"""Shared numeric validation helpers for batch provider configs."""

from __future__ import annotations

import math
import numbers
from typing import Any


def is_valid_batch_int(value: Any, *, min_value: int = 1) -> bool:
  """Return True for non-bool integral values >= min_value."""
  return (
      isinstance(value, numbers.Integral)
      and not isinstance(value, bool)
      and value >= min_value
  )


def is_valid_batch_real(value: Any) -> bool:
  """Return True for finite, non-bool real values > 0."""
  return (
      isinstance(value, numbers.Real)
      and not isinstance(value, bool)
      and math.isfinite(value)
      and value > 0
  )
