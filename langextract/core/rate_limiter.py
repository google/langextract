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

"""Quality-of-Service rate limiting for LangExtract language models."""
from __future__ import annotations

import collections
from collections.abc import Callable, Iterator, Mapping, Sequence
import concurrent.futures
import math
import threading
import time
from typing import Any

from absl import logging

from langextract.core import base_model
from langextract.core import exceptions
from langextract.core import schema
from langextract.core import types

__all__ = [
    'TokenRateLimiter',
    'RateLimitedLanguageModel',
    'estimate_tokens',
]

_CHARS_PER_TOKEN = 4


def _validate_int(name: str, value: Any, *, min_value: int) -> int:
  """Validate that `value` is a non-boolean integer >= `min_value`."""
  if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
    kind = 'positive' if min_value == 1 else 'non-negative'
    raise exceptions.InferenceConfigError(
        f'{name} must be a {kind} integer, got {value!r}.'
    )
  return value


def _validate_optional_int(
    name: str, value: Any, *, min_value: int
) -> int | None:
  """Validate an optional integer parameter."""
  if value is None:
    return None
  return _validate_int(name, value, min_value=min_value)


def _validate_positive_float(name: str, value: Any) -> float:
  """Validate that `value` is a finite positive number."""
  if (
      isinstance(value, bool)
      or not isinstance(value, (int, float))
      or not math.isfinite(value)
      or value <= 0
  ):
    raise exceptions.InferenceConfigError(
        f'{name} must be a finite positive number, got {value!r}.'
    )
  return float(value)


def estimate_tokens(text: str, output_token_reserve: int = 0) -> int:
  """Estimate token count for `text` using a lightweight character heuristic.

  Args:
    text: Input or output text to estimate.
    output_token_reserve: Optional fixed output token budget to add.

  Returns:
    Estimated token count (at least 1 for non-empty text).
  """
  reserve = _validate_int(
      'output_token_reserve', output_token_reserve, min_value=0
  )
  if not text:
    return reserve
  return max(1, math.ceil(len(text) / _CHARS_PER_TOKEN)) + reserve


class TokenRateLimiter:
  """Thread-safe sliding-window rate limiter for TPM and RPM quotas."""

  def __init__(
      self,
      *,
      tokens_per_minute: int | None = None,
      requests_per_minute: int | None = None,
      window_seconds: float = 60.0,
      clock: Callable[[], float] = time.monotonic,
      sleep_fn: Callable[[float], None] | None = None,
  ) -> None:
    """Initialize a sliding-window quota limiter.

    Args:
      tokens_per_minute: Maximum tokens permitted per rolling window, or None.
      requests_per_minute: Maximum requests permitted per rolling window, or
        None.
      window_seconds: Rolling window length in seconds. Defaults to 60.0.
      clock: Monotonic clock callable returning seconds.
      sleep_fn: Optional sleep callable used instead of Condition.wait.

    Raises:
      InferenceConfigError: If no limits are configured or a parameter is
        invalid.
    """
    if tokens_per_minute is None and requests_per_minute is None:
      raise exceptions.InferenceConfigError(
          'At least one of tokens_per_minute or requests_per_minute must be '
          'specified.'
      )

    self._tokens_per_minute = _validate_optional_int(
        'tokens_per_minute', tokens_per_minute, min_value=1
    )
    self._requests_per_minute = _validate_optional_int(
        'requests_per_minute', requests_per_minute, min_value=1
    )
    self._window_seconds = _validate_positive_float(
        'window_seconds', window_seconds
    )
    self._clock = clock
    self._sleep_fn = sleep_fn

    self._entries: collections.deque[list[Any]] = collections.deque()
    self._used_tokens = 0
    self._used_requests = 0
    self._lock = threading.Lock()
    self._cond = threading.Condition(self._lock)

  @property
  def tokens_per_minute(self) -> int | None:
    """Configured tokens-per-minute limit, or None."""
    return self._tokens_per_minute

  @property
  def requests_per_minute(self) -> int | None:
    """Configured requests-per-minute limit, or None."""
    return self._requests_per_minute

  @property
  def window_seconds(self) -> float:
    """Configured rolling window duration in seconds."""
    return self._window_seconds

  def _prune_locked(self, now: float) -> None:
    """Drop entries older than the rolling window under `_lock`."""
    while self._entries and self._entries[0][0] + self._window_seconds <= now:
      entry = self._entries.popleft()
      self._used_tokens -= entry[1]
      self._used_requests -= entry[2]
      entry[3] = False

  def _compute_wait_locked(self, tokens: int, now: float) -> float:
    """Return seconds to wait before a request of `tokens` can proceed."""
    if self._tokens_per_minute is not None and tokens > self._tokens_per_minute:
      if self._entries:
        return max(0.0, self._entries[-1][0] + self._window_seconds - now)
      return 0.0

    expire_idx = -1
    constraints = (
        (2, self._requests_per_minute, self._used_requests, 1),
        (1, self._tokens_per_minute, self._used_tokens, tokens),
    )
    for field_idx, limit, used, needed in constraints:
      if limit is None or used + needed <= limit:
        continue
      freed = 0
      for idx, entry in enumerate(self._entries):
        freed += entry[field_idx]
        if used - freed + needed <= limit:
          expire_idx = max(expire_idx, idx)
          break

    if expire_idx < 0:
      return 0.0
    return max(0.0, self._entries[expire_idx][0] + self._window_seconds - now)

  def current_usage(self) -> tuple[int, int]:
    """Return `(used_tokens, used_requests)` currently inside the window."""
    with self._lock:
      self._prune_locked(self._clock())
      return self._used_tokens, self._used_requests

  def acquire(self, tokens: int = 1) -> float:
    """Wait until quota is available for one request, then reserve `tokens`.

    Args:
      tokens: Estimated token cost for the upcoming request.

    Returns:
      Total time waited in seconds before acquiring quota.
    """
    waited, _ = self.acquire_reservation(tokens)
    return waited

  def acquire_reservation(self, tokens: int = 1) -> tuple[float, list[Any]]:
    """Acquire quota and return `(waited_seconds, reservation)`."""
    cost = _validate_int('tokens', tokens, min_value=0)
    total_waited = 0.0
    oversized = (
        self._tokens_per_minute is not None and cost > self._tokens_per_minute
    )
    warned_oversized = False

    while True:
      with self._lock:
        now = self._clock()
        self._prune_locked(now)
        wait_for = self._compute_wait_locked(cost, now)
        if oversized and not warned_oversized:
          logging.warning(
              'Estimated request tokens (%d) exceed tpm_limit (%d); %s.',
              cost,
              self._tokens_per_minute,
              f'waiting {wait_for:.2f}s to drain window'
              if wait_for > 0.0
              else 'dispatching after empty window',
          )
          warned_oversized = True
        if wait_for <= 0.0:
          entry: list[Any] = [now, cost, 1, True]
          self._entries.append(entry)
          self._used_tokens += cost
          self._used_requests += 1
          return total_waited, entry
        if self._sleep_fn is None:
          self._cond.wait(timeout=wait_for)
          total_waited += max(0.0, self._clock() - now)
          continue

      self._sleep_fn(wait_for)
      total_waited += wait_for

  def reconcile(
      self, reservation: list[Any], reserved_extra: int, actual_extra: int
  ) -> None:
    """Adjust `reservation` from `reserved_extra` to `actual_extra` tokens."""
    delta = _validate_int(
        'actual_extra', actual_extra, min_value=0
    ) - _validate_int('reserved_extra', reserved_extra, min_value=0)
    if delta == 0:
      return
    with self._lock:
      self._prune_locked(self._clock())
      if not reservation[3]:
        return
      updated = max(0, reservation[1] + delta)
      applied = updated - reservation[1]
      reservation[1] = updated
      self._used_tokens += applied
      if applied < 0:
        self._cond.notify_all()

  def record_tokens(self, tokens: int) -> None:
    """Record additional consumed tokens (e.g. output tokens) in the window.

    Args:
      tokens: Non-negative token count to attribute to the current window.
    """
    extra = _validate_int('tokens', tokens, min_value=0)
    if extra == 0:
      return
    with self._lock:
      now = self._clock()
      self._prune_locked(now)
      self._entries.append([now, extra, 0, True])
      self._used_tokens += extra


class RateLimitedLanguageModel(base_model.BaseLanguageModel):
  """Wraps a BaseLanguageModel to enforce TPM/RPM QoS across inference."""

  def __init__(
      self,
      model: base_model.BaseLanguageModel,
      rate_limiter: TokenRateLimiter,
      *,
      token_estimator: Callable[[str], int] | None = None,
      output_token_reserve: int | None = None,
      account_for_output: bool = True,
      max_workers: int | None = None,
  ) -> None:
    """Initialize a rate-limited language model wrapper.

    Args:
      model: Underlying language model instance to wrap.
      rate_limiter: Thread-safe quota limiter shared across inference calls.
      token_estimator: Optional callable mapping text to token count.
      output_token_reserve: Pre-request output reserve, or None to auto-size.
      account_for_output: Whether to track/reconcile output tokens.
      max_workers: Optional worker cap overriding the wrapped model's setting.

    Raises:
      InferenceConfigError: If `model`, `rate_limiter`, or `max_workers` is
        invalid.
    """
    if model is None or not hasattr(model, 'infer'):
      raise exceptions.InferenceConfigError(
          'model must implement infer() to be wrapped by '
          'RateLimitedLanguageModel.'
      )
    if not isinstance(rate_limiter, TokenRateLimiter):
      raise exceptions.InferenceConfigError(
          'rate_limiter must be a TokenRateLimiter instance.'
      )
    self._max_workers_override = _validate_optional_int(
        'max_workers', max_workers, min_value=1
    )
    reserve = _validate_optional_int(
        'output_token_reserve', output_token_reserve, min_value=0
    )

    super().__init__()
    self._model = model
    self._rate_limiter = rate_limiter
    self._token_estimator = token_estimator
    self._output_token_reserve = reserve
    self._account_for_output = account_for_output

  @property
  def wrapped_model(self) -> base_model.BaseLanguageModel:
    """Return the underlying wrapped language model."""
    return self._model

  @property
  def rate_limiter(self) -> TokenRateLimiter:
    """Return the underlying rate limiter."""
    return self._rate_limiter

  @property
  def schema(self) -> schema.BaseSchema | None:
    """Delegate schema inspection to the wrapped model."""
    return self._model.schema

  @property
  def requires_fence_output(self) -> bool:
    """Delegate fence-output preference to the wrapped model."""
    return self._model.requires_fence_output

  def apply_schema(self, schema_instance: schema.BaseSchema | None) -> None:
    """Delegate schema application to the wrapped model."""
    self._model.apply_schema(schema_instance)

  def apply_output_schema(self, output_schema: types.JsonSchema) -> None:
    """Delegate output_schema application to the wrapped model."""
    self._model.apply_output_schema(output_schema)

  def set_fence_output(self, fence_output: bool | None) -> None:
    """Delegate explicit fence override to the wrapped model."""
    self._model.set_fence_output(fence_output)

  def merge_kwargs(
      self, runtime_kwargs: Mapping[str, Any] | None = None
  ) -> dict[str, Any]:
    """Delegate kwargs merging to the wrapped model."""
    return self._model.merge_kwargs(runtime_kwargs)

  def __getattr__(self, name: str) -> Any:
    return getattr(self._model, name)

  def _count_tokens(self, text: str) -> int:
    """Estimate token count for `text`."""
    if self._token_estimator is not None:
      return _validate_int(
          'token_estimator result',
          int(self._token_estimator(text)),
          min_value=0,
      )
    return estimate_tokens(text)

  def _output_reserve(self, prompt_tokens: int) -> int:
    """Return pre-flight output token reserve for a prompt."""
    if self._output_token_reserve is not None:
      return self._output_token_reserve
    if not self._account_for_output:
      return 0
    auto = max(1, prompt_tokens // 4)
    tpm = self._rate_limiter.tokens_per_minute
    if tpm is not None and prompt_tokens <= tpm:
      return min(auto, tpm - prompt_tokens)
    return auto

  def _is_batch_mode_active(self, num_prompts: int) -> bool:
    """Return True if the wrapped model will dispatch via Batch API."""
    batch_cfg = getattr(self._model, '_batch_cfg', None)
    enabled = getattr(batch_cfg, 'enabled', False)
    threshold = getattr(batch_cfg, 'threshold', None)
    return (
        isinstance(enabled, bool)
        and enabled
        and isinstance(threshold, int)
        and not isinstance(threshold, bool)
        and num_prompts >= threshold
    )

  def _effective_max_workers(self, num_prompts: int) -> int:
    """Determine concurrency while preserving sequential-only providers."""
    if num_prompts <= 1:
      return 1
    workers = self._max_workers_override
    if workers is None:
      workers = getattr(self._model, 'max_workers', None)
    if (
        isinstance(workers, int)
        and not isinstance(workers, bool)
        and workers > 1
    ):
      return min(workers, num_prompts)
    return 1

  def _infer_single(
      self, prompt: str, kwargs: dict[str, Any]
  ) -> list[types.ScoredOutput]:
    """Acquire quota, infer a single prompt, and reconcile output tokens."""
    prompt_tokens = self._count_tokens(prompt)
    reserved_output = self._output_reserve(prompt_tokens)
    _, reservation = self._rate_limiter.acquire_reservation(
        prompt_tokens + reserved_output
    )
    actual_output = 0
    try:
      outputs = list(self._model.infer([prompt], **kwargs))
      if not outputs:
        raise exceptions.InferenceOutputError(
            'No scored outputs from wrapped language model.'
        )
      scored = list(outputs[0])
      if self._account_for_output and scored and scored[0].output:
        actual_output = self._count_tokens(scored[0].output)
      return scored
    finally:
      if self._account_for_output:
        self._rate_limiter.reconcile(
            reservation, reserved_output, actual_output
        )

  def infer(
      self, batch_prompts: Sequence[str], **kwargs
  ) -> Iterator[Sequence[types.ScoredOutput]]:
    """Run QoS-paced inference across `batch_prompts`.

    Args:
      batch_prompts: Sequence of prompt strings.
      **kwargs: Additional inference keyword arguments forwarded to the wrapped
        model.

    Yields:
      Sequences of `ScoredOutput` matching `batch_prompts` in order.
    """
    if not batch_prompts:
      return

    if self._is_batch_mode_active(len(batch_prompts)):
      prompt_counts = [self._count_tokens(p) for p in batch_prompts]
      reserved_outputs = [self._output_reserve(c) for c in prompt_counts]
      total_reserved = sum(reserved_outputs)
      _, reservation = self._rate_limiter.acquire_reservation(
          sum(prompt_counts) + total_reserved
      )
      actual_total = 0
      try:
        for item in self._model.infer(batch_prompts, **kwargs):
          scored = list(item)
          if self._account_for_output and scored and scored[0].output:
            actual_total += self._count_tokens(scored[0].output)
          yield scored
      finally:
        if self._account_for_output:
          self._rate_limiter.reconcile(
              reservation, total_reserved, actual_total
          )
      return

    workers = self._effective_max_workers(len(batch_prompts))
    if workers <= 1:
      for prompt in batch_prompts:
        yield self._infer_single(prompt, dict(kwargs))
      return

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
      future_to_index = {
          executor.submit(self._infer_single, prompt, dict(kwargs)): index
          for index, prompt in enumerate(batch_prompts)
      }
      results: list[list[types.ScoredOutput] | None] = [None] * len(
          batch_prompts
      )
      try:
        for future in concurrent.futures.as_completed(future_to_index):
          index = future_to_index[future]
          results[index] = future.result()
      except BaseException:
        for pending in future_to_index:
          pending.cancel()
        raise

      for result in results:
        if result is None:
          raise exceptions.InferenceOutputError(
              'Failed to process one or more prompts.'
          )
        yield result

  def infer_batch(
      self, prompts: Sequence[str], batch_size: int = 32
  ) -> list[list[types.ScoredOutput]]:
    """Run batch inference while respecting quota limits.

    Args:
      prompts: Sequence of prompt strings.
      batch_size: Batch size passed to Batch API providers when active.

    Returns:
      Materialized list of scored output lists.
    """
    if self._is_batch_mode_active(len(prompts)):
      return [list(item) for item in self.infer(prompts, batch_size=batch_size)]
    return [list(item) for item in self.infer(prompts)]
