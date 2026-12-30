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

"""Tests for OpenAI Batch API helper."""

# pylint: disable=too-few-public-methods

from __future__ import annotations

import json
import types as py_types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from langextract.core import exceptions
from langextract.providers import openai_batch


class _FakeFiles:

  def __init__(self):
    self.created = []
    self.deleted = []
    self._content_by_id = {}

  def create(self, *, file, purpose):
    self.created.append({'file': file, 'purpose': purpose})
    return py_types.SimpleNamespace(id=f'file-{len(self.created)}')

  def content(self, file_id):
    return py_types.SimpleNamespace(text=self._content_by_id[file_id])

  def delete(self, file_id):
    self.deleted.append(file_id)

  def set_content(self, file_id: str, text: str) -> None:
    self._content_by_id[file_id] = text


class _FakeBatches:

  def __init__(self):
    self.created = []
    self.cancelled = []
    self._retrieve_queue = []

  def create(self, **kwargs):
    self.created.append(kwargs)
    return py_types.SimpleNamespace(id=f'batch-{len(self.created)}')

  def retrieve(self, _batch_id):
    if not self._retrieve_queue:
      raise RuntimeError('retrieve queue empty')
    return self._retrieve_queue.pop(0)

  def cancel(self, batch_id):
    self.cancelled.append(batch_id)

  def push_retrieve(self, obj):
    self._retrieve_queue.append(obj)


class _FakeClient:

  def __init__(self):
    self.files = _FakeFiles()
    self.batches = _FakeBatches()


class _StatusError(Exception):

  def __init__(self, status_code: int):
    super().__init__(f'Error code: {status_code}')
    self.status_code = status_code


def _make_output_line(custom_id: str, content: str) -> str:
  obj = {
      'custom_id': custom_id,
      'response': {
          'status_code': 200,
          'body': {
              'choices': [
                  {'message': {'content': content}},
              ]
          },
      },
      'error': None,
  }
  return json.dumps(obj)


def _make_error_line(
    custom_id: str, message: str, status_code: int = 400
) -> str:
  obj = {
      'custom_id': custom_id,
      'response': {
          'status_code': status_code,
          'body': {'error': {'message': message}},
      },
      'error': {'message': message},
  }
  return json.dumps(obj)


def _make_refusal_line(custom_id: str, refusal: str) -> str:
  obj = {
      'custom_id': custom_id,
      'response': {
          'status_code': 200,
          'body': {
              'choices': [
                  {'message': {'content': None, 'refusal': refusal}},
              ]
          },
      },
      'error': None,
  }
  return json.dumps(obj)


class OpenAIBatchConfigTest(absltest.TestCase):

  def test_default_timeout_covers_completion_window(self):
    cfg = openai_batch.BatchConfig(enabled=True)

    self.assertGreater(cfg.timeout, 24 * 60 * 60)

  def test_from_dict_accepts_batch_config(self):
    cfg = openai_batch.BatchConfig(enabled=True, threshold=1)

    self.assertIs(openai_batch.BatchConfig.from_dict(cfg), cfg)

  def test_from_dict_accepts_boolean_shorthand(self):
    enabled = openai_batch.BatchConfig.from_dict(True)
    disabled = openai_batch.BatchConfig.from_dict(False)

    self.assertTrue(enabled.enabled)
    self.assertFalse(disabled.enabled)

  def test_from_dict_rejects_invalid_type(self):
    with self.assertRaisesRegex(TypeError, 'batch must be a mapping'):
      openai_batch.BatchConfig.from_dict([])

  def test_infer_batch_rejects_invalid_batch_size(self):
    cfg = openai_batch.BatchConfig(enabled=True, threshold=1)

    with self.assertRaisesRegex(
        exceptions.InferenceConfigError, 'batch_size must be > 0'
    ):
      openai_batch.infer_batch(
          client=_FakeClient(),
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
          batch_size=0,
      )


class OpenAIBatchHelperTest(parameterized.TestCase):

  @mock.patch(
      'langextract.providers.openai_batch.time.sleep',
      return_value=None,
      autospec=True,
  )
  def test_orders_results_by_custom_id(self, _mock_sleep):
    client = _FakeClient()

    client.batches.push_retrieve(py_types.SimpleNamespace(status='in_progress'))
    client.batches.push_retrieve(
        py_types.SimpleNamespace(status='completed', output_file_id='out-1')
    )

    out = '\n'.join([
        _make_output_line('idx-000001', 'B'),
        _make_output_line('idx-000000', 'A'),
    ])
    client.files.set_content('out-1', out)

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    res = openai_batch.infer_batch(
        client=client,
        model_id='gpt-test',
        prompts=['p0', 'p1'],
        cfg=cfg,
        request_builder=lambda p: {
            'model': 'gpt-test',
            'messages': [{'role': 'user', 'content': p}],
        },
    )

    self.assertEqual(res, ['A', 'B'])

  @mock.patch(
      'langextract.providers.openai_batch.time.sleep',
      return_value=None,
      autospec=True,
  )
  def test_splits_jobs_by_batch_size(self, _mock_sleep):
    client = _FakeClient()

    for job_idx in range(3):
      client.batches.push_retrieve(
          py_types.SimpleNamespace(status='in_progress')
      )
      client.batches.push_retrieve(
          py_types.SimpleNamespace(
              status='completed', output_file_id=f'out-{job_idx}'
          )
      )

    client.files.set_content(
        'out-0',
        '\n'.join([
            _make_output_line('idx-000000', '0'),
            _make_output_line('idx-000001', '1'),
        ]),
    )
    client.files.set_content(
        'out-1',
        '\n'.join([
            _make_output_line('idx-000002', '2'),
            _make_output_line('idx-000003', '3'),
        ]),
    )
    client.files.set_content(
        'out-2',
        _make_output_line('idx-000004', '4'),
    )

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
        max_requests_per_job=100,
    )

    prompts = ['p0', 'p1', 'p2', 'p3', 'p4']
    res = openai_batch.infer_batch(
        client=client,
        model_id='gpt-test',
        prompts=prompts,
        cfg=cfg,
        request_builder=lambda p: {
            'model': 'gpt-test',
            'messages': [{'role': 'user', 'content': p}],
        },
        batch_size=2,
    )

    self.assertEqual(res, ['0', '1', '2', '3', '4'])
    self.assertLen(client.batches.created, 3)
    self.assertLen(client.files.created, 3)

  def test_metadata_and_job_create_hook_are_used(self):
    client = _FakeClient()
    created_jobs = []

    client.batches.push_retrieve(
        py_types.SimpleNamespace(status='completed', output_file_id='out-1')
    )
    client.files.set_content('out-1', _make_output_line('idx-000000', 'ok'))

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
        metadata={'purpose': 'test'},
        on_job_create=created_jobs.append,
    )

    res = openai_batch.infer_batch(
        client=client,
        model_id='gpt-test',
        prompts=['p0'],
        cfg=cfg,
        request_builder=lambda p: {
            'model': 'gpt-test',
            'messages': [{'role': 'user', 'content': p}],
        },
    )

    self.assertEqual(res, ['ok'])
    self.assertEqual(client.batches.created[0]['metadata'], {'purpose': 'test'})
    self.assertLen(created_jobs, 1)
    self.assertEqual(created_jobs[0].id, 'batch-1')

  def test_item_error_raises(self):
    client = _FakeClient()

    client.batches.push_retrieve(
        py_types.SimpleNamespace(status='completed', output_file_id='out-1')
    )

    obj = {
        'custom_id': 'idx-000000',
        'error': {'message': 'boom'},
        'response': None,
    }
    client.files.set_content('out-1', json.dumps(obj))

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError, 'per-item errors'
    ):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

  def test_job_create_failure_deletes_uploaded_input_file(self):
    client = _FakeClient()
    client.batches.create = mock.Mock(side_effect=RuntimeError('boom'))

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError, 'job create failed'
    ):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

    self.assertEqual(client.files.deleted, ['file-1'])

  def test_failed_job_reports_errors_field(self):
    client = _FakeClient()

    client.batches.push_retrieve(
        py_types.SimpleNamespace(
            status='failed',
            errors={'data': [{'message': 'invalid request'}]},
        )
    )

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError, 'invalid request'
    ):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

  @parameterized.named_parameters(
      dict(testcase_name='failed', status='failed'),
      dict(testcase_name='expired', status='expired'),
      dict(testcase_name='cancelled', status='cancelled'),
  )
  def test_terminal_job_status_reports_status(self, status):
    client = _FakeClient()

    client.batches.push_retrieve(py_types.SimpleNamespace(status=status))

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError, f'status={status}'
    ):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

  def test_completed_job_missing_output_reports_custom_id(self):
    client = _FakeClient()

    client.batches.push_retrieve(
        py_types.SimpleNamespace(status='completed', output_file_id='out-1')
    )
    client.files.set_content('out-1', _make_output_line('idx-000000', 'ok'))

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError, 'custom_id=idx-000001'
    ):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0', 'p1'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

  def test_completed_job_without_output_or_error_file_raises(self):
    client = _FakeClient()

    client.batches.push_retrieve(py_types.SimpleNamespace(status='completed'))

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError, 'no output_file_id or error_file_id'
    ):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

  def test_unexpected_custom_id_logs_warning(self):
    client = _FakeClient()

    client.batches.push_retrieve(
        py_types.SimpleNamespace(status='completed', output_file_id='out-1')
    )
    client.files.set_content('out-1', _make_output_line('bad-id', 'ok'))

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    with self.assertLogs(level='WARNING') as logs:
      with self.assertRaisesRegex(
          exceptions.InferenceRuntimeError, 'custom_id=idx-000000'
      ):
        openai_batch.infer_batch(
            client=client,
            model_id='gpt-test',
            prompts=['p0'],
            cfg=cfg,
            request_builder=lambda p: {
                'model': 'gpt-test',
                'messages': [{'role': 'user', 'content': p}],
            },
        )

    self.assertIn('unexpected custom_id', '\n'.join(logs.output))

  @mock.patch(
      'langextract.providers.openai_batch.time.sleep',
      return_value=None,
      autospec=True,
  )
  def test_output_download_retries_transient_forbidden(self, mock_sleep):
    client = _FakeClient()

    client.batches.push_retrieve(
        py_types.SimpleNamespace(status='completed', output_file_id='out-1')
    )
    client.files.content = mock.Mock(
        side_effect=[
            _StatusError(403),
            py_types.SimpleNamespace(
                text=_make_output_line('idx-000000', 'ok')
            ),
        ]
    )

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    res = openai_batch.infer_batch(
        client=client,
        model_id='gpt-test',
        prompts=['p0'],
        cfg=cfg,
        request_builder=lambda p: {
            'model': 'gpt-test',
            'messages': [{'role': 'user', 'content': p}],
        },
    )

    self.assertEqual(res, ['ok'])
    self.assertEqual(client.files.content.call_count, 2)
    mock_sleep.assert_called_once_with(1)

  @mock.patch(
      'langextract.providers.openai_batch.time.sleep',
      return_value=None,
      autospec=True,
  )
  def test_output_download_forbidden_mentions_files_permission(
      self, mock_sleep
  ):
    client = _FakeClient()

    client.batches.push_retrieve(
        py_types.SimpleNamespace(status='completed', output_file_id='out-1')
    )
    client.files.content = mock.Mock(side_effect=_StatusError(403))

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError, 'Files Read permission'
    ):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )
    self.assertEqual(client.files.content.call_count, 3)
    self.assertEqual(mock_sleep.call_count, 2)

  def test_completed_job_reads_error_file(self):
    client = _FakeClient()

    client.batches.push_retrieve(
        py_types.SimpleNamespace(
            status='completed',
            output_file_id='out-1',
            error_file_id='err-1',
        )
    )
    client.files.set_content('out-1', _make_output_line('idx-000000', 'ok'))
    client.files.set_content(
        'err-1', _make_error_line('idx-000001', 'rate limited', 429)
    )

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError, 'rate limited'
    ):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0', 'p1'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

  def test_non_2xx_response_raises_item_error(self):
    client = _FakeClient()

    client.batches.push_retrieve(
        py_types.SimpleNamespace(status='completed', output_file_id='out-1')
    )
    client.files.set_content(
        'out-1', _make_error_line('idx-000000', 'rate limited', 429)
    )

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError, 'status_code=429'
    ):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

  def test_refusal_message_is_reported(self):
    client = _FakeClient()

    client.batches.push_retrieve(
        py_types.SimpleNamespace(status='completed', output_file_id='out-1')
    )
    client.files.set_content(
        'out-1', _make_refusal_line('idx-000000', 'cannot comply')
    )

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError, 'cannot comply'
    ):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

  @mock.patch('langextract.providers.openai_batch.time.time', autospec=True)
  def test_timeout_cancels_job(self, mock_time):
    # The second clock read crosses the timeout immediately, without sleeping.
    mock_time.side_effect = [0, 10]
    client = _FakeClient()

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    with self.assertRaisesRegex(exceptions.InferenceRuntimeError, 'timed out'):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

    self.assertEqual(client.batches.cancelled, ['batch-1'])

  @mock.patch(
      'langextract.providers.openai_batch.time.sleep',
      return_value=None,
      autospec=True,
  )
  def test_default_completion_window_is_sent(self, _mock_sleep):
    client = _FakeClient()

    client.batches.push_retrieve(
        py_types.SimpleNamespace(status='completed', output_file_id='out-1')
    )
    client.files.set_content('out-1', _make_output_line('idx-000000', 'ok'))

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        poll_interval=1,
        timeout=5,
    )

    res = openai_batch.infer_batch(
        client=client,
        model_id='gpt-test',
        prompts=['p0'],
        cfg=cfg,
        request_builder=lambda p: {
            'model': 'gpt-test',
            'messages': [{'role': 'user', 'content': p}],
        },
    )

    self.assertEqual(res, ['ok'])
    self.assertLen(client.batches.created, 1)
    self.assertEqual(client.batches.created[0]['completion_window'], '24h')

  def test_unsupported_completion_window_raises(self):
    with self.assertRaisesRegex(ValueError, 'completion_window'):
      openai_batch.BatchConfig(enabled=True, completion_window='1h')


class OpenAIBatchLifecycleTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='http_503', err=_StatusError(503)),
      dict(testcase_name='http_429', err=_StatusError(429)),
      dict(testcase_name='http_502', err=_StatusError(502)),
      dict(testcase_name='connection_error', err=ConnectionError('reset')),
      dict(testcase_name='timeout_error', err=TimeoutError('timed out')),
  )
  @mock.patch(
      'langextract.providers.openai_batch.time.sleep',
      return_value=None,
      autospec=True,
  )
  def test_poll_retries_transient_errors_until_completed(self, mock_sleep, err):
    client = _FakeClient()
    completed = py_types.SimpleNamespace(
        status='completed', output_file_id='out-1'
    )
    client.batches.retrieve = mock.Mock(side_effect=[err, completed])
    client.files.set_content('out-1', _make_output_line('idx-000000', 'ok'))

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=2,
        timeout=30,
    )

    with self.assertLogs(level='WARNING') as logs:
      res = openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

    self.assertEqual(res, ['ok'])
    self.assertEqual(client.batches.retrieve.call_count, 2)
    mock_sleep.assert_called_once_with(2)
    self.assertIn('Transient error polling', '\n'.join(logs.output))

  @parameterized.named_parameters(
      dict(testcase_name='http_404', err=_StatusError(404)),
      dict(testcase_name='http_401', err=_StatusError(401)),
      dict(testcase_name='runtime_error', err=RuntimeError('bad request')),
  )
  @mock.patch(
      'langextract.providers.openai_batch.time.sleep',
      return_value=None,
      autospec=True,
  )
  def test_poll_does_not_retry_non_transient_errors(self, mock_sleep, err):
    client = _FakeClient()
    client.batches.retrieve = mock.Mock(side_effect=err)

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=2,
        timeout=30,
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError, 'job retrieve failed'
    ):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

    self.assertEqual(client.batches.retrieve.call_count, 1)
    mock_sleep.assert_not_called()

  @mock.patch('langextract.providers.openai_batch.time.sleep', autospec=True)
  @mock.patch('langextract.providers.openai_batch.time.time', autospec=True)
  def test_poll_transient_errors_respect_timeout(self, mock_time, mock_sleep):
    now = [0.0]
    mock_time.side_effect = lambda: now[0]

    def advance_clock(seconds):
      now[0] += seconds

    mock_sleep.side_effect = advance_clock
    client = _FakeClient()
    client.batches.retrieve = mock.Mock(side_effect=_StatusError(503))

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=3,
        timeout=5,
    )

    with self.assertRaisesRegex(exceptions.InferenceRuntimeError, 'timed out'):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

    self.assertEqual(client.batches.retrieve.call_count, 2)
    self.assertEqual(mock_sleep.call_count, 2)
    mock_sleep.assert_called_with(3)
    self.assertEqual(client.batches.cancelled, ['batch-1'])

  def test_on_job_create_error_does_not_delete_live_input_file(self):
    client = _FakeClient()

    def failing_hook(_job):
      raise ValueError('hook failed')

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
        on_job_create=failing_hook,
    )

    with self.assertRaisesRegex(ValueError, 'hook failed'):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

    self.assertEmpty(client.files.deleted)

  def test_missing_batch_id_deletes_uploaded_input_file(self):
    client = _FakeClient()
    client.batches.create = mock.Mock(return_value=py_types.SimpleNamespace())

    cfg = openai_batch.BatchConfig(
        enabled=True,
        threshold=1,
        completion_window='24h',
        poll_interval=1,
        timeout=5,
    )

    with self.assertRaisesRegex(
        exceptions.InferenceRuntimeError, 'returned no batch id'
    ):
      openai_batch.infer_batch(
          client=client,
          model_id='gpt-test',
          prompts=['p0'],
          cfg=cfg,
          request_builder=lambda p: {
              'model': 'gpt-test',
              'messages': [{'role': 'user', 'content': p}],
          },
      )

    self.assertEqual(client.files.deleted, ['file-1'])


class CollectOutputsFromJsonlTest(parameterized.TestCase):

  def test_truncated_batch_item_is_kept_and_logged(self):
    truncated_json = '{"extractions": [{"a'
    line = json.dumps({
        'custom_id': 'idx-000003',
        'response': {
            'status_code': 200,
            'body': {
                'choices': [{
                    'finish_reason': 'length',
                    'message': {'content': truncated_json},
                }]
            },
        },
        'error': None,
    })
    outputs: dict[int, str] = {}
    errors: list[str] = []

    with self.assertLogs(level='WARNING') as logs:
      openai_batch._collect_outputs_from_jsonl(line, outputs, errors)

    self.assertDictEqual(outputs, {3: truncated_json})
    self.assertEmpty(errors)
    self.assertLen(logs.output, 1)
    self.assertIn('idx-000003', logs.output[0])
    self.assertIn('finish_reason=length', logs.output[0])

  def test_complete_batch_item_is_not_logged(self):
    complete_json = '{"extractions": []}'
    line = json.dumps({
        'custom_id': 'idx-000003',
        'response': {
            'status_code': 200,
            'body': {
                'choices': [{
                    'finish_reason': 'stop',
                    'message': {'content': complete_json},
                }]
            },
        },
        'error': None,
    })
    outputs: dict[int, str] = {}
    errors: list[str] = []

    with self.assertNoLogs(level='WARNING'):
      openai_batch._collect_outputs_from_jsonl(line, outputs, errors)

    self.assertDictEqual(outputs, {3: complete_json})
    self.assertEmpty(errors)

  def test_refusal_with_content_is_an_item_error(self):
    line = json.dumps({
        'custom_id': 'idx-000002',
        'response': {
            'status_code': 200,
            'body': {
                'choices': [{
                    'finish_reason': 'stop',
                    'message': {
                        'content': '{"extractions": []}',
                        'refusal': 'cannot comply',
                    },
                }]
            },
        },
        'error': None,
    })
    outputs: dict[int, str] = {}
    errors: list[str] = []

    openai_batch._collect_outputs_from_jsonl(line, outputs, errors)

    self.assertEmpty(outputs)
    self.assertLen(errors, 1)
    self.assertIn('idx-000002', errors[0])
    self.assertIn('cannot comply', errors[0])

  @parameterized.named_parameters(
      dict(testcase_name='length', finish_reason='length', content=''),
      dict(
          testcase_name='content_filter',
          finish_reason='content_filter',
          content='',
      ),
      dict(testcase_name='length_null', finish_reason='length', content=None),
  )
  def test_empty_content_cut_short_is_an_item_error(
      self, finish_reason, content
  ):
    line = json.dumps({
        'custom_id': 'idx-000004',
        'response': {
            'status_code': 200,
            'body': {
                'choices': [{
                    'finish_reason': finish_reason,
                    'message': {'content': content},
                }]
            },
        },
        'error': None,
    })
    outputs: dict[int, str] = {}
    errors: list[str] = []

    openai_batch._collect_outputs_from_jsonl(line, outputs, errors)

    self.assertEmpty(outputs)
    self.assertLen(errors, 1)
    self.assertIn('idx-000004', errors[0])
    self.assertIn(f'finish_reason={finish_reason}', errors[0])

  def test_empty_content_at_token_limit_mentions_max_output_tokens(self):
    line = json.dumps({
        'custom_id': 'idx-000004',
        'response': {
            'status_code': 200,
            'body': {
                'choices': [{
                    'finish_reason': 'length',
                    'message': {'content': ''},
                }]
            },
        },
        'error': None,
    })
    outputs: dict[int, str] = {}
    errors: list[str] = []

    openai_batch._collect_outputs_from_jsonl(line, outputs, errors)

    self.assertLen(errors, 1)
    self.assertIn('max_output_tokens', errors[0])

  def test_empty_content_with_stop_is_kept(self):
    line = json.dumps({
        'custom_id': 'idx-000005',
        'response': {
            'status_code': 200,
            'body': {
                'choices': [{
                    'finish_reason': 'stop',
                    'message': {'content': ''},
                }]
            },
        },
        'error': None,
    })
    outputs: dict[int, str] = {}
    errors: list[str] = []

    openai_batch._collect_outputs_from_jsonl(line, outputs, errors)

    self.assertDictEqual(outputs, {5: ''})
    self.assertEmpty(errors)


if __name__ == '__main__':
  absltest.main()
