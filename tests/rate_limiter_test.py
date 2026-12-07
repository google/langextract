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

"""Tests for TPM/RPM QoS rate limiting."""

from collections.abc import Iterator, Sequence
import json
import threading
import time
import types as py_types
from unittest import mock

from absl.testing import absltest

from langextract import progress
import langextract as lx
from langextract.core import base_model
from langextract.core import data
from langextract.core import exceptions
from langextract.core import rate_limiter
from langextract.core import schema
from langextract.core import types


class _FakeClock:
  """Deterministic clock and sleep hook for rate-limiter tests."""

  def __init__(self, start: float = 100.0) -> None:
    self.now = start
    self.sleeps: list[float] = []

  def clock(self) -> float:
    return self.now

  def sleep(self, seconds: float) -> None:
    self.sleeps.append(seconds)
    self.now += seconds


class _RecordingModel(base_model.BaseLanguageModel):
  """Fake language model recording timestamps and thread concurrency."""

  def __init__(
      self,
      *,
      max_workers: int | None = 4,
      output_text: str | None = None,
      delay_by_prompt: dict[str, float] | None = None,
      raise_on: str | None = None,
      batch_cfg: object | None = None,
  ) -> None:
    super().__init__()
    if max_workers is not None:
      self.max_workers = max_workers
    self._batch_cfg = batch_cfg
    self._cfg = py_types.SimpleNamespace(
        output_text=output_text,
        delay_by_prompt=delay_by_prompt or {},
        raise_on=raise_on,
    )
    self._state = py_types.SimpleNamespace(
        lock=threading.Lock(),
        active=0,
        max_active=0,
    )
    self.calls: list[tuple[float, list[str], dict[str, object]]] = []
    self.batch_calls: list[tuple[list[str], dict[str, object]]] = []

  @property
  def max_active(self) -> int:
    return self._state.max_active

  def infer(
      self, batch_prompts: Sequence[str], **kwargs
  ) -> Iterator[Sequence[types.ScoredOutput]]:
    with self._state.lock:
      self.batch_calls.append((list(batch_prompts), dict(kwargs)))
    for prompt in batch_prompts:
      with self._state.lock:
        self._state.active += 1
        self._state.max_active = max(self._state.max_active, self._state.active)
        self.calls.append((time.monotonic(), [prompt], dict(kwargs)))
      try:
        if self._cfg.raise_on and self._cfg.raise_on in prompt:
          raise exceptions.InferenceRuntimeError('boom')
        for key, delay in self._cfg.delay_by_prompt.items():
          if key in prompt:
            time.sleep(delay)
            break
        text = self._cfg.output_text or json.dumps(
            {'extractions': [{'entity': prompt.strip()}]}
        )
        yield [types.ScoredOutput(score=1.0, output=text)]
      finally:
        with self._state.lock:
          self._state.active -= 1


class EstimateTokensTest(absltest.TestCase):

  def test_empty_and_non_empty(self):
    for text, reserve, expected in (
        ('', 0, 0),
        ('', 10, 10),
        ('a', 0, 1),
        ('abcd', 0, 1),
        ('abcde', 0, 2),
        ('abcd', 5, 6),
    ):
      self.assertEqual(rate_limiter.estimate_tokens(text, reserve), expected)

  def test_invalid_reserve_raises(self):
    for bad in (-1, True):
      with self.assertRaises(exceptions.InferenceConfigError):
        rate_limiter.estimate_tokens('hello', output_token_reserve=bad)


class TokenRateLimiterTest(absltest.TestCase):

  def test_invalid_config_raises(self):
    bad_configs = [
        {},
        {'tokens_per_minute': 0},
        {'tokens_per_minute': -10},
        {'tokens_per_minute': True},
        {'tokens_per_minute': 10.5},
        {'requests_per_minute': 0},
        {'requests_per_minute': False},
        {'tokens_per_minute': 100, 'window_seconds': 0},
        {'tokens_per_minute': 100, 'window_seconds': float('nan')},
    ]
    for kwargs in bad_configs:
      with self.subTest(kwargs=kwargs):
        with self.assertRaises(exceptions.InferenceConfigError):
          rate_limiter.TokenRateLimiter(**kwargs)

  def _make_fake_limiter(self, fake: _FakeClock, tpm: int = 1000):
    return rate_limiter.TokenRateLimiter(
        tokens_per_minute=tpm,
        window_seconds=60.0,
        clock=fake.clock,
        sleep_fn=fake.sleep,
    )

  def test_sliding_window_waits_exact_expiration(self):
    fake = _FakeClock(start=0.0)
    limiter = self._make_fake_limiter(fake, tpm=1000)

    self.assertEqual(limiter.acquire(400), 0.0)
    fake.now = 5.0
    self.assertEqual(limiter.acquire(400), 0.0)
    fake.now = 10.0
    self.assertEqual(limiter.acquire(100), 0.0)

    # 900 used; needing 600 requires t=0 (400) AND t=5 (400) to expire -> t=65.
    waited = limiter.acquire(600)
    self.assertAlmostEqual(waited, 55.0)
    self.assertAlmostEqual(fake.now, 65.0)
    self.assertEqual(fake.sleeps, [55.0])
    self.assertEqual(limiter.current_usage(), (700, 2))

  def test_sliding_window_blocks_double_burst(self):
    fake = _FakeClock(start=0.0)
    limiter = self._make_fake_limiter(fake, tpm=1000)

    self.assertEqual(limiter.acquire(1000), 0.0)
    fake.now = 30.0
    waited = limiter.acquire(100)
    self.assertAlmostEqual(waited, 30.0)
    self.assertAlmostEqual(fake.now, 60.0)

  def test_record_tokens_counts_tpm_without_rpm(self):
    fake = _FakeClock(start=0.0)
    limiter = rate_limiter.TokenRateLimiter(
        tokens_per_minute=1000,
        requests_per_minute=2,
        window_seconds=60.0,
        clock=fake.clock,
        sleep_fn=fake.sleep,
    )

    limiter.acquire(400)
    limiter.record_tokens(500)
    self.assertEqual(limiter.current_usage(), (900, 1))
    self.assertEqual(limiter.acquire(100), 0.0)
    self.assertEqual(limiter.current_usage(), (1000, 2))
    self.assertAlmostEqual(limiter.acquire(50), 60.0)

  def test_reconcile_refunds_and_adjusts_window(self):
    fake = _FakeClock(start=0.0)
    limiter = self._make_fake_limiter(fake, tpm=100)
    _, entry = limiter.acquire_reservation(90)
    self.assertEqual(limiter.current_usage(), (90, 1))
    limiter.reconcile(entry, 50, 10)  # Refund 40 unused tokens
    self.assertEqual(limiter.current_usage(), (50, 1))
    self.assertEqual(limiter.acquire(50), 0.0)

  def test_oversized_request_drains_window_no_deadlock(self):
    fake = _FakeClock(start=0.0)
    limiter = self._make_fake_limiter(fake, tpm=500)

    self.assertEqual(limiter.acquire(200), 0.0)
    fake.now = 10.0
    self.assertEqual(limiter.acquire(200), 0.0)

    # Oversized 800-token request waits for last entry (t=10) to expire at 70.
    waited = limiter.acquire(800)
    self.assertAlmostEqual(waited, 60.0)
    self.assertAlmostEqual(fake.now, 70.0)
    self.assertEqual(limiter.current_usage(), (800, 1))

    # Next small request waits a full window after t=70 -> t=130.
    self.assertAlmostEqual(limiter.acquire(50), 60.0)
    self.assertAlmostEqual(fake.now, 130.0)

  def test_multithreaded_enforcement_stays_within_tpm(self):
    window = 0.15
    tpm = 300
    cost = 100
    limiter = rate_limiter.TokenRateLimiter(
        tokens_per_minute=tpm,
        window_seconds=window,
    )
    admitted: list[float] = []
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    def _worker():
      barrier.wait()
      for _ in range(2):
        limiter.acquire(cost)
        with lock:
          admitted.append(time.monotonic())

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join(timeout=10.0)
      self.assertFalse(thread.is_alive())

    admitted.sort()
    self.assertLen(admitted, 12)
    strict_span = window * 0.85
    for idx, ts in enumerate(admitted):
      in_window = [t for t in admitted if ts <= t < ts + strict_span]
      self.assertLessEqual(len(in_window) * cost, tpm, msg=f'idx {idx}')


class RateLimitedLanguageModelTest(absltest.TestCase):

  def _make_limiter(self, fake: _FakeClock, tpm: int = 1000):
    return rate_limiter.TokenRateLimiter(
        tokens_per_minute=tpm,
        window_seconds=60.0,
        clock=fake.clock,
        sleep_fn=fake.sleep,
    )

  def test_invalid_wrapper_args_raise(self):
    fake = _FakeClock()
    limiter = self._make_limiter(fake)
    for args in (
        (None, limiter, {}),
        (_RecordingModel(), 'bad', {}),
        (_RecordingModel(), limiter, {'max_workers': 0}),
    ):
      with self.assertRaises(exceptions.InferenceConfigError):
        rate_limiter.RateLimitedLanguageModel(args[0], args[1], **args[2])  # type: ignore[arg-type]

  def test_delegates_properties_and_schema_methods(self):
    inner = mock.MagicMock(spec=base_model.BaseLanguageModel)
    inner.model_id = 'gemini-test'
    inner.requires_fence_output = False
    schema_obj = mock.MagicMock(spec=schema.BaseSchema)
    inner.schema = schema_obj
    inner.merge_kwargs.return_value = {'temperature': 0.2}
    wrapped = rate_limiter.RateLimitedLanguageModel(
        inner, self._make_limiter(_FakeClock())
    )
    self.assertIsInstance(wrapped, base_model.BaseLanguageModel)
    self.assertIs(wrapped.wrapped_model, inner)
    self.assertIs(wrapped.schema, schema_obj)
    self.assertFalse(wrapped.requires_fence_output)
    self.assertEqual(progress.get_model_info(wrapped), 'gemini-test')
    self.assertEqual(wrapped.merge_kwargs({'a': 1}), {'temperature': 0.2})
    wrapped.apply_schema(schema_obj)
    inner.apply_schema.assert_called_once_with(schema_obj)
    wrapped.apply_output_schema({'type': 'object'})
    inner.apply_output_schema.assert_called_once_with({'type': 'object'})
    wrapped.set_fence_output(True)
    inner.set_fence_output.assert_called_once_with(True)

  def test_preserves_order_and_paces_parallel_batch(self):
    window = 0.15
    limiter = rate_limiter.TokenRateLimiter(
        tokens_per_minute=20, window_seconds=window
    )
    inner = _RecordingModel(
        max_workers=4, delay_by_prompt={'p0': 0.02, 'p1': 0.0}
    )
    wrapped = rate_limiter.RateLimitedLanguageModel(
        inner, limiter, account_for_output=False
    )

    prompts = [f'p{i}_' + ('x' * 37) for i in range(4)]  # 40 chars -> 10 tok
    outputs = list(wrapped.infer(prompts))

    self.assertLen(outputs, 4)
    for i, item in enumerate(outputs):
      parsed = json.loads(item[0].output)
      self.assertEqual(parsed['extractions'][0]['entity'], prompts[i])
    timestamps = sorted(call[0] for call in inner.calls)
    self.assertGreaterEqual(timestamps[-1] - timestamps[0], window * 0.85)

  def test_sequential_model_paces_with_fake_clock(self):
    fake = _FakeClock(start=0.0)
    limiter = self._make_limiter(fake, tpm=20)
    inner = _RecordingModel(max_workers=None)
    wrapped = rate_limiter.RateLimitedLanguageModel(
        inner, limiter, account_for_output=False
    )

    prompts = [f'p{i}_' + ('x' * 37) for i in range(3)]  # 10 tokens each
    outputs = list(wrapped.infer(prompts))

    self.assertLen(outputs, 3)
    self.assertEqual(inner.max_active, 1)
    self.assertEqual(fake.sleeps, [60.0])

  def test_preserves_batch_api_mode_when_enabled(self):
    fake = _FakeClock(start=0.0)
    limiter = self._make_limiter(fake, tpm=1000)
    inner = _RecordingModel(
        max_workers=4,
        batch_cfg=py_types.SimpleNamespace(enabled=True, threshold=2),
    )
    wrapped = rate_limiter.RateLimitedLanguageModel(
        inner, limiter, account_for_output=False
    )

    outputs = wrapped.infer_batch(['alpha', 'beta'], batch_size=16)

    self.assertLen(outputs, 2)
    self.assertEqual(
        inner.batch_calls, [(['alpha', 'beta'], {'batch_size': 16})]
    )

  def test_accounts_for_output_tokens(self):
    fake = _FakeClock(start=0.0)
    limiter = self._make_limiter(fake, tpm=50)
    inner = _RecordingModel(max_workers=1, output_text='y' * 160)  # 40 tokens
    wrapped = rate_limiter.RateLimitedLanguageModel(
        inner, limiter, account_for_output=True
    )

    list(wrapped.infer(['x' * 16]))  # 4 input + 40 output = 44 tokens
    self.assertEqual(limiter.current_usage(), (44, 1))

    list(wrapped.infer(['x' * 40]))  # 10 + 2 reserve -> 44+12 > 50 -> waits
    self.assertEqual(fake.sleeps, [60.0])

  def test_refunds_output_reserve_on_error(self):
    fake = _FakeClock(start=0.0)
    limiter = self._make_limiter(fake, tpm=100)
    inner = _RecordingModel(max_workers=1, raise_on='bad')
    wrapped = rate_limiter.RateLimitedLanguageModel(
        inner, limiter, output_token_reserve=40
    )

    with self.assertRaises(exceptions.InferenceRuntimeError):
      list(wrapped.infer(['bad_' + ('x' * 36)]))  # 10 input + 40 reserve
    # Reserve of 40 refunded on failure; only 10 input tokens remain used.
    self.assertEqual(limiter.current_usage(), (10, 1))

  def test_propagates_inner_exception(self):
    fake = _FakeClock(start=0.0)
    limiter = self._make_limiter(fake, tpm=1000)
    inner = _RecordingModel(max_workers=2, raise_on='bad')
    wrapped = rate_limiter.RateLimitedLanguageModel(inner, limiter)

    with self.assertRaises(exceptions.InferenceRuntimeError):
      list(wrapped.infer(['good', 'bad']))


class ExtractWithQoSTest(absltest.TestCase):

  def test_extract_rejects_invalid_tpm_or_rpm(self):
    model = _RecordingModel()
    ex = data.ExampleData(
        text='Patient takes Aspirin.',
        extractions=[data.Extraction('med', 'Aspirin')],
    )
    for bad in ({'tpm_limit': 0}, {'rpm_limit': False}):
      with self.assertRaises(exceptions.InferenceConfigError):
        lx.extract(
            'Patient takes Aspirin.',
            prompt_description='Extract meds.',
            examples=[ex],
            model=model,
            use_schema_constraints=False,
            show_progress=False,
            **bad,
        )
    self.assertEmpty(model.calls)

  def test_extract_applies_tpm_without_leaking_kwargs(self):
    output = json.dumps({'extractions': [{'med': 'Aspirin'}]})
    model = _RecordingModel(max_workers=2, output_text=output)
    ex = data.ExampleData(
        text='Patient takes Aspirin.',
        extractions=[data.Extraction('med', 'Aspirin')],
    )
    result = lx.extract(
        'Patient takes Aspirin. Patient takes Aspirin.',
        prompt_description='Extract meds.',
        examples=[ex],
        model=model,
        use_schema_constraints=False,
        max_char_buffer=25,
        batch_length=2,
        max_workers=2,
        extraction_passes=2,
        tpm_limit=50000,
        rpm_limit=100,
        show_progress=False,
    )
    self.assertGreaterEqual(len(result.extractions), 1)
    self.assertGreaterEqual(len(model.calls), 2)
    for _, _, call_kwargs in model.calls:
      self.assertNotIn('tpm_limit', call_kwargs)
      self.assertNotIn('rpm_limit', call_kwargs)


if __name__ == '__main__':
  absltest.main()
