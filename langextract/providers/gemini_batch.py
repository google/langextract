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

"""Gemini Batch API helper module for LangExtract.

This module provides batch inference support using the google-genai SDK.
It handles:
- File-based batch submission for all batch sizes
- Job polling and result extraction
- Schema-based structured output
- Order preservation across batch processing
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import concurrent.futures
import dataclasses
import enum
import hashlib
import json
import logging as std_logging
import os
import re
import tempfile
import time
from typing import Any, Callable, Literal, Protocol
import uuid

from absl import logging
from google import genai
from google.api_core import exceptions as google_exceptions
from google.cloud import storage
import pydantic

from langextract.core import exceptions

_MIME_TYPE_JSON = "application/json"
_DEFAULT_LOCATION = "us-central1"
# GCS rejects "global" as a bucket location, so global Vertex AI batch jobs
# store inputs, outputs, and cache objects in a regional bucket instead.
_GLOBAL_BATCH_BUCKET_LOCATION = "us-central1"
_EXT_JSON = ".json"
_EXT_JSONL = ".jsonl"
_KEY_IDX = "idx-"
_CACHE_PREFIX = "cache"


class _Unset(enum.Enum):
  """Falsy sentinel distinguishing omitted BatchConfig fields from None."""

  UNSET = 0

  def __bool__(self) -> Literal[False]:
    return False

  def __repr__(self) -> str:
    return "_UNSET"


_UNSET = _Unset.UNSET

# google-genai <3.0 uses httpx/httpcore; >=3.0 uses httpx2/httpcore2.
_HTTPX_LOGGER_NAMES = ("httpx", "httpx2")
_HTTP_TRANSPORT_LOGGER_NAMES = (
    *_HTTPX_LOGGER_NAMES,
    "httpcore",
    "httpcore2",
)

# Vertex JSON can encode protobuf enums by name or number.
_UNSPECIFIED_REASONS = (
    0,
    "",
    "FINISH_REASON_UNSPECIFIED",
    "BLOCKED_REASON_UNSPECIFIED",
    "BLOCK_REASON_UNSPECIFIED",
)
_STOP_REASONS = (1, "STOP")
_MAX_TOKENS_REASONS = (2, "MAX_TOKENS")

# Vertex AI batch imports its JSONL input with a loader that cannot store
# empty JSON objects, so a default tool such as {"googleSearch": {}} fails the
# whole job. An empty domain exclusion list means the same thing and imports.
_GOOGLE_SEARCH_EMPTY_FIELDS = {
    "googleSearch": "excludeDomains",
    "google_search": "exclude_domains",
}


def _json_default(obj: Any) -> Any:
  """Serialize non-JSON-native objects used in provider configurations."""
  if isinstance(obj, pydantic.BaseModel):
    return obj.model_dump(mode="json", by_alias=True, exclude_none=True)
  if dataclasses.is_dataclass(obj):
    return dataclasses.asdict(obj)
  if isinstance(obj, enum.Enum):
    return obj.value
  raise TypeError(
      f"Object of type {type(obj).__name__} is not JSON serializable"
  )


@dataclasses.dataclass(slots=True, frozen=True)
class BatchConfig:
  """Define and validate Gemini Batch API configuration.

  Attributes:
    enabled: Whether batch mode is enabled.
    threshold: Minimum prompts to trigger batch processing.
    poll_interval: Seconds between job status checks.
    timeout: Maximum seconds to wait for job completion.
    max_prompts_per_job: Max prompts allowed in one batch job.
    ignore_item_errors: If True, continue on per-item errors.
    enable_caching: If True, cache inference results in GCS. Strict runs
      recheck empty entries, which may represent previously ignored failures.
    retention_days: Days to keep GCS data (default 30). None for permanent.
  """

  enabled: bool = False
  threshold: int = 50
  poll_interval: int = 30
  timeout: int = 3600
  max_prompts_per_job: int = 20000
  ignore_item_errors: bool = False
  enable_caching: bool | None = _UNSET  # type: ignore
  retention_days: int | None = _UNSET  # type: ignore
  on_job_create: Callable[[Any], None] | None = None

  def __post_init__(self):
    """Validate numeric knobs early."""

    validations = [
        (self.threshold >= 1, "batch.threshold must be >= 1"),
        (self.poll_interval > 0, "batch.poll_interval must be > 0"),
        (self.timeout > 0, "batch.timeout must be > 0"),
        (self.max_prompts_per_job > 0, "batch.max_prompts_per_job must be > 0"),
    ]
    for is_valid, error_msg in validations:
      if not is_valid:
        raise ValueError(error_msg)

    if self.enabled:
      if self.enable_caching is _UNSET:
        raise ValueError(
            "batch.enable_caching must be explicitly set when batch is enabled"
        )
      if self.retention_days is _UNSET:
        raise ValueError(
            "batch.retention_days must be explicitly set when batch is enabled"
            " (use None for permanent)"
        )
      if self.retention_days is not None and self.retention_days <= 0:
        raise ValueError(
            "batch.retention_days must be > 0 or None (for permanent). "
            "0 (immediate delete) is not allowed."
        )

  @classmethod
  def from_dict(cls, d: dict | None) -> BatchConfig:
    """Create BatchConfig from dictionary, using defaults for missing keys."""
    if d is None:
      return cls()
    valid_keys = {f.name for f in dataclasses.fields(cls)}
    filtered_dict = {k: v for k, v in d.items() if k in valid_keys}

    unknown = sorted(set(d.keys()) - valid_keys)
    if unknown:
      logging.warning(
          "Ignoring unknown batch config keys: %s", ", ".join(unknown)
      )
    cfg = cls(**filtered_dict)
    if cfg.on_job_create is None:
      object.__setattr__(cfg, "on_job_create", _default_job_create_callback)
    return cfg


_TERMINAL_FAIL = frozenset({
    genai.types.JobState.JOB_STATE_FAILED,
    genai.types.JobState.JOB_STATE_CANCELLED,
    genai.types.JobState.JOB_STATE_EXPIRED,
})
_TERMINAL_OK = frozenset({
    genai.types.JobState.JOB_STATE_SUCCEEDED,
    genai.types.JobState.JOB_STATE_PAUSED,
})


def _default_job_create_callback(job: Any) -> None:
  """Default callback to log batch job details."""
  logging.info("Batch job created successfully: %s", job.name)
  logging.info("Job State: %s", job.state)
  # Extract project and job ID for console URL
  try:
    # job.name format: projects/{project}/locations/{location}/batchPredictionJobs/{job_id}
    parts = job.name.split("/")
    if len(parts) >= 6:
      job_id = parts[-1]
      location = parts[3]
      project = parts[1]
      logging.info(
          "Job Console URL:"
          " https://console.cloud.google.com/vertex-ai/locations/%s/batch-predictions/%s?project=%s",
          location,
          job_id,
          project,
      )
  except Exception:
    pass


def _snake_to_camel(key: str) -> str:
  """Convert snake_case to camelCase for REST API compatibility."""
  parts = key.split("_")
  return parts[0] + "".join(p.title() for p in parts[1:])


def _is_vertexai_client(client) -> bool:
  """Check if client is configured for Vertex AI with explicit identity check.

  Args:
    client: The genai.Client instance to check.

  Returns:
    True if client.vertexai is explicitly True, False otherwise.
  """
  return getattr(client, "vertexai", False) is True


def _get_project_location(
    client: genai.Client,
    project: str | None = None,
    location: str | None = None,
) -> tuple[str | None, str]:
  """Extract project and location from client or arguments."""
  if project:
    proj = project
  else:
    # Try to get from client (if available in future versions) or env.
    proj = getattr(client, "project", None) or os.getenv("GOOGLE_CLOUD_PROJECT")

  if location:
    loc = location
  else:
    loc = getattr(client, "location", None) or _DEFAULT_LOCATION

  return proj, loc


def _resolve_bucket_location(location: str) -> str:
  """Map a Vertex AI location to a valid GCS bucket location."""
  if location.lower() == "global":
    return _GLOBAL_BATCH_BUCKET_LOCATION
  return location


def _get_bucket_name(project: str | None, location: str) -> str:
  """Generate consistent GCS bucket name for batch operations.

  Raises:
    InferenceConfigError: If project is missing or blank.
  """
  if not project or not project.strip():
    raise exceptions.InferenceConfigError(
        "A Google Cloud project is required for Vertex AI Batch API. Pass"
        " project=... or set GOOGLE_CLOUD_PROJECT."
    )
  base = f"langextract-{project}-{location}-batch".lower()
  return re.sub(r"[^a-z0-9._-]", "-", base)


def _ensure_bucket_lifecycle(
    bucket: storage.Bucket, retention_days: int | _Unset | None
) -> None:
  """Ensure bucket has a lifecycle rule to delete objects after retention_days.

  This is a best-effort optimization to reduce storage costs. It checks if
  a rule with the exact age exists, and if not, adds it. It does NOT remove
  existing rules.

  Args:
    bucket: The GCS bucket to configure.
    retention_days: Number of days to keep objects. If None, unset, or <= 0, no
      rule is added.
  """
  if (
      retention_days is None
      or isinstance(retention_days, _Unset)
      or retention_days <= 0
  ):
    return

  # Check if rule already exists
  for rule in bucket.lifecycle_rules:
    if (
        rule.get("action", {}).get("type") == "Delete"
        and rule.get("condition", {}).get("age") == retention_days
    ):
      return

  # Add new rule
  bucket.add_lifecycle_delete_rule(age=retention_days)
  try:
    bucket.patch()
    logging.info(
        "Added lifecycle rule to bucket %s: delete after %d days",
        bucket.name,
        retention_days,
    )
  except Exception as e:
    logging.warning(
        "Failed to update lifecycle rule for bucket %s: %s", bucket.name, e
    )


def _encode_batch_tools(tools: Sequence[Any]) -> list[Any]:
  """Encode tools in a form that Vertex AI batch can import.

  Vertex AI batch rejects input files that contain empty JSON objects. A
  default google_search tool is therefore sent with an empty domain exclusion
  list, which has the same meaning. Other tools with an empty configuration
  have no equivalent form, so they are rejected before anything is uploaded.

  Args:
    tools: Tools as dictionaries or google.genai types.

  Returns:
    JSON-compatible tool dictionaries. The input is not modified.

  Raises:
    InferenceConfigError: If a tool configuration is empty and has no
      equivalent form that Vertex AI batch can import.
  """
  encoded = json.loads(json.dumps(list(tools), default=_json_default))
  for index, tool in enumerate(encoded):
    if not isinstance(tool, dict):
      continue
    for key, value in list(tool.items()):
      if value != {}:
        continue
      if key in _GOOGLE_SEARCH_EMPTY_FIELDS:
        tool[key] = {_GOOGLE_SEARCH_EMPTY_FIELDS[key]: []}
      else:
        raise exceptions.InferenceConfigError(
            f"Tool configuration tools[{index}].{key} is empty, and Vertex AI"
            " batch cannot import empty objects. Set an option on this tool"
            " if it has one, or disable batch mode to use it."
        )
  return encoded


def _normalize_thinking_config(value: Any) -> dict[str, Any] | None:
  """Validate and serialize thinking_config into Vertex AI REST JSON form.

  Returns:
    A non-empty camelCase dictionary, or None when no options are set.

  Raises:
    InferenceConfigError: If value is not a valid ThinkingConfig.
  """
  if value is None:
    return None
  try:
    validated = genai.types.ThinkingConfig.model_validate(value)
  except pydantic.ValidationError as e:
    raise exceptions.InferenceConfigError(
        f"Invalid thinking_config for Gemini Batch API: {e}"
    ) from e
  dumped = validated.model_dump(mode="json", by_alias=True, exclude_none=True)
  return dumped or None


def _normalize_gen_config(
    gen_config: dict[str, Any] | None,
) -> dict[str, Any]:
  """Return a copy of gen_config with thinking_config normalized."""
  if not gen_config:
    return {}
  result = dict(gen_config)
  has_snake = "thinking_config" in result
  has_camel = "thinkingConfig" in result
  if has_snake and has_camel:
    raise exceptions.InferenceConfigError(
        "Specify only one of thinking_config or thinkingConfig."
    )
  if has_snake or has_camel:
    raw = result.pop("thinking_config" if has_snake else "thinkingConfig")
    normalized = _normalize_thinking_config(raw)
    if normalized is not None:
      result["thinking_config"] = normalized
  return result


def _build_request(
    prompt: str,
    schema_config: dict | None,
    gen_config: dict | None,
    system_instruction: str | None = None,
    safety_settings: Sequence[Any] | None = None,
    tools: Sequence[Any] | None = None,
) -> dict:
  """Build a batch request in REST format for file-based submission.

  Constructs a properly formatted request dictionary for batch processing.
  Per the Gemini Batch API documentation, each request in the JSONL file
  can include its own generationConfig with schema and generation parameters,
  as well as top-level systemInstruction, safetySettings, and tools.

  Args:
    prompt: The text prompt to send to the model.
    schema_config: Optional provider schema config for structured output, as
        produced by GeminiSchema.to_provider_config(). Supports
        response_json_schema (JSON Schema) and response_schema
        (OpenAPI-style) sources.
    gen_config: Optional generation configuration parameters.
    system_instruction: Optional system instruction text.
    safety_settings: Optional safety settings sequence.
    tools: Optional tools sequence (e.g., google_search). Tools are encoded
        so that Vertex AI batch can import them; see _encode_batch_tools.

  Returns:
    A dictionary formatted for REST API file-based submission, containing:
      * contents: The prompt content.
      * systemInstruction: Optional system instructions.
      * safetySettings: Optional safety settings.
      * tools: Optional tools.
      * generationConfig: Optional generation configuration and schema.

  Raises:
    InferenceConfigError: If a tool or thinking_config cannot be sent through
        Vertex AI batch.
  """
  request: dict[str, Any] = {
      "contents": [{"role": "user", "parts": [{"text": prompt}]}]
  }

  effective_gen_config = _normalize_gen_config(gen_config)
  gen_config_tools = effective_gen_config.pop("tools", None)
  effective_tools = tools if tools is not None else gen_config_tools

  if system_instruction:
    request["systemInstruction"] = {"parts": [{"text": system_instruction}]}

  if safety_settings:
    request["safetySettings"] = safety_settings

  if effective_tools:
    request["tools"] = _encode_batch_tools(effective_tools)

  if schema_config or effective_gen_config:
    generation_config = {}
    if schema_config:
      json_schema = schema_config.get("response_json_schema")
      response_schema = schema_config.get("response_schema")
      if json_schema is not None:
        generation_config["responseJsonSchema"] = json_schema
      elif response_schema is not None:
        generation_config["responseSchema"] = response_schema
      generation_config["responseMimeType"] = schema_config.get(
          "response_mime_type", _MIME_TYPE_JSON
      )
    if effective_gen_config:
      for k, v in effective_gen_config.items():
        generation_config[_snake_to_camel(k)] = v
    if generation_config:
      request["generationConfig"] = generation_config

  return request


def _submit_file(
    client: genai.Client,
    model_id: str,
    requests: Sequence[dict],
    display: str,
    retention_days: int | None,
    project: str | None = None,
    location: str | None = None,
) -> genai.types.BatchJob:
  """Submit a file-based batch job to Vertex AI using GCS storage.

  Batch processing is only supported with Vertex AI because it requires
  GCS for file upload. Creates JSONL file, uploads to auto-created bucket,
  and submits job for async processing.

  Args:
    client: google.genai.Client instance configured for Vertex AI
        (must have client.vertexai=True).
    model_id: Model identifier (e.g., "gemini-3.5-flash").
    requests: List of request dictionaries with embedded configuration.
        Each request contains contents and optional generationConfig
        (including schema and generation parameters).
    display: Display name for the batch job, used for identification and
        as part of the GCS blob name.
    retention_days: Days to keep GCS data. If set, applies lifecycle rule.
    project: Optional GCP project ID. If not provided, will attempt to
        determine from client or environment.
    location: Optional GCP region/location. If not provided, will attempt to
        determine from client or use default.

  Returns:
    BatchJob object that can be polled for completion status.

  Raises:
    ValueError: If client is not configured for Vertex AI.
  """
  path = None
  try:
    with tempfile.NamedTemporaryFile(
        "w", suffix=_EXT_JSONL, delete=False, encoding="utf-8"
    ) as f:
      path = f.name
      for idx, req in enumerate(requests):
        # We use a simple "idx-{N}" key format to track the original order
        # of prompts, as batch processing may return results out of order.
        line = {"key": f"{_KEY_IDX}{idx}", "request": req}
        f.write(
            json.dumps(line, ensure_ascii=False, default=_json_default) + "\n"
        )

    project, location = _get_project_location(client, project, location)
    bucket_location = _resolve_bucket_location(location)
    bucket_name = _get_bucket_name(project, bucket_location)
    blob_name = f"batch-input/{display}-{uuid.uuid4().hex}.jsonl"

    storage_client = storage.Client(project=project)
    try:
      bucket = storage_client.create_bucket(
          bucket_name, location=bucket_location
      )
      logging.info("Created GCS bucket: %s", bucket_name)
    except google_exceptions.Conflict:
      bucket = storage_client.bucket(bucket_name)
      logging.info("Using existing GCS bucket: %s", bucket_name)

    if retention_days:
      _ensure_bucket_lifecycle(bucket, retention_days)

    blob = bucket.blob(blob_name)
    blob.upload_from_filename(path)

    gcs_uri = f"gs://{bucket.name}/{blob.name}"

    # Create batch job (config and schema are in per-request generationConfig)
    job = client.batches.create(
        model=model_id, src=gcs_uri, config={"display_name": display}
    )
    return job
  finally:
    if path:
      try:
        os.unlink(path)
      except OSError:
        pass


class GCSBatchCache:
  """GCS-based cache for batch inference results."""

  def __init__(self, bucket_name: str, project: str | None = None):
    self.bucket_name = bucket_name
    self.project = project
    self._client = storage.Client(project=project)
    self._bucket = self._client.bucket(bucket_name)

  def _compute_hash(self, key_data: dict) -> str:
    """Compute SHA256 hash of the canonicalized request data."""
    canonical_json = json.dumps(
        key_data,
        sort_keys=True,
        ensure_ascii=False,
        default=_json_default,
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

  def _get_single(self, key_hash: str) -> str | None:
    """Fetch single item from GCS."""
    blob = self._bucket.blob(f"{_CACHE_PREFIX}/{key_hash}{_EXT_JSON}")
    try:
      data = json.loads(blob.download_as_text())
      return data.get("text")
    except google_exceptions.NotFound:
      return None
    except Exception as e:
      logging.warning("Cache read error for %s: %s", key_hash, e)
    return None

  def get_multi(self, key_data_list: Sequence[dict]) -> dict[int, str]:
    """Fetch multiple items from GCS in parallel.

    Returns:
      Dict mapping index in key_data_list to cached text.
    """
    results = {}
    # Limit max_workers to 10 to match default HTTP connection pool size.
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
      future_to_idx = {}
      for idx, key_data in enumerate(key_data_list):
        key_hash = self._compute_hash(key_data)
        future = executor.submit(self._get_single, key_hash)
        future_to_idx[future] = idx

      for future in concurrent.futures.as_completed(future_to_idx):
        idx = future_to_idx[future]
        text = future.result()
        if text is not None:
          results[idx] = text
    return results

  def set_multi(self, items: Sequence[tuple[dict, str]]) -> None:
    """Upload multiple items to GCS in parallel.

    Args:
      items: List of (key_data, result_text) tuples.
    """

    def _upload(text: str, key_data: dict):
      key_hash = self._compute_hash(key_data)
      blob = self._bucket.blob(f"{_CACHE_PREFIX}/{key_hash}{_EXT_JSON}")
      try:
        blob.upload_from_string(
            json.dumps({"text": text}, ensure_ascii=False),
            content_type=_MIME_TYPE_JSON,
        )
      except Exception as e:
        logging.warning(
            "Cache write error for %s: %s", key_hash, e, exc_info=True
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
      for key_data, text in items:
        # If text is not a string, try to serialize it
        if not isinstance(text, str):
          try:
            text = json.dumps(text, default=_json_default, ensure_ascii=False)
          except Exception as e:
            logging.warning("Serialization error: %s", e)
            continue

        executor.submit(_upload, text, key_data)

  def iter_items(self) -> Iterator[tuple[str, str]]:
    """Iterate over all items in the cache.

    Yields:
      Tuple of (key_hash, text_content).
    """
    blobs = self._bucket.list_blobs(prefix=f"{_CACHE_PREFIX}/")
    for blob in blobs:
      if not blob.name.endswith(_EXT_JSON):
        continue
      try:
        key_hash = blob.name.split("/")[-1].replace(_EXT_JSON, "")
        data = json.loads(blob.download_as_text())
        text = data.get("text")
        if text is not None:
          yield key_hash, text
      except (json.JSONDecodeError, Exception) as e:
        logging.warning("Failed to read cache item %s: %s", blob.name, e)


class _TextResponse(Protocol):
  """Protocol for inline response objects with text attribute."""

  text: str


def _safe_get_nested(data: dict, *keys) -> Any:
  """Safely traverse nested dictionaries/lists.

  Args:
    data: The dict to traverse.
    *keys: Keys/indices to access. Use integers for list indices.

  Returns:
    The value at the path, or None if any key doesn't exist.
  """
  current = data
  for key in keys:
    if current is None:
      return None
    if isinstance(key, int):
      if not isinstance(current, list) or len(current) <= key:
        return None
      current = current[key]
    else:
      if not isinstance(current, dict):
        return None
      current = current.get(key)
  return current


def _extract_text(resp: _TextResponse | dict[str, Any] | None) -> str | None:
  """Extract text from Vertex AI batch API response.

  Args:
    resp: Response object (inline) or dict (file) containing text.

  Returns:
    Extracted text string, or None if not found or invalid.
  """
  if resp is None:
    return None

  if hasattr(resp, "text"):
    text = getattr(resp, "text", None)
    return text if isinstance(text, str) else None

  if not isinstance(resp, dict):
    return None

  # Vertex AI format: {"candidates": [{"content": {"parts": [{"text": "..."}]}}]}
  text = _safe_get_nested(resp, "candidates", 0, "content", "parts", 0, "text")
  return text if isinstance(text, str) else None


def _no_text_block_diagnostic(resp: Any) -> str | None:
  """Describe a block or abnormal finish in a textless batch response."""
  prompt_feedback = _safe_get_nested(
      resp, "promptFeedback"
  ) or _safe_get_nested(resp, "prompt_feedback")
  block_reason = _safe_get_nested(
      prompt_feedback, "blockReason"
  ) or _safe_get_nested(prompt_feedback, "block_reason")
  # Exact type checks reject bools: True == 1 would otherwise read as a
  # SAFETY block or a STOP finish.
  if (
      type(block_reason) in (str, int)
      and block_reason not in _UNSPECIFIED_REASONS
  ):
    message = _safe_get_nested(
        prompt_feedback, "blockReasonMessage"
    ) or _safe_get_nested(prompt_feedback, "block_reason_message")
    detail = f": {message}" if isinstance(message, str) and message else ""
    return f"block_reason={block_reason}{detail}"

  candidate = _safe_get_nested(resp, "candidates", 0)
  finish_reason = _safe_get_nested(
      candidate, "finishReason"
  ) or _safe_get_nested(candidate, "finish_reason")
  if (
      type(finish_reason) in (str, int)
      and finish_reason not in _UNSPECIFIED_REASONS
      and finish_reason not in _STOP_REASONS
  ):
    return f"finish_reason={finish_reason}"
  return None


def _poll_completion(
    client: genai.Client, job: genai.types.BatchJob, cfg: BatchConfig
) -> genai.types.BatchJob:
  """Poll batch job until completion or timeout.

  Args:
    client: google.genai.Client instance for polling job status.
    job: Batch job object returned from client.batches.create().
    cfg: Batch configuration including timeout and poll_interval.

  Returns:
    Completed batch job object.

  Raises:
    RuntimeError: If the job enters a failed terminal state.
    TimeoutError: If the job does not complete within cfg.timeout.
  """
  start = time.time()
  name = job.name

  while True:
    job = client.batches.get(name=name)
    state = job.state

    if state in _TERMINAL_OK:
      return job

    if state in _TERMINAL_FAIL:
      error_details = job.error or "(no error details)"
      raise exceptions.InferenceRuntimeError(
          f"Batch job failed: state={state.name}, name={name}, "
          f"error={error_details}"
      )

    if time.time() - start > cfg.timeout:
      try:
        client.batches.cancel(name=name)
      except Exception as e:
        logging.warning("Failed to cancel timed-out batch job %s: %s", name, e)
      raise exceptions.InferenceRuntimeError(
          f"Batch job timed out after {cfg.timeout}s: {name}"
      )

    time.sleep(cfg.poll_interval)
    logging.info("Batch job is running... (State: %s)", state.name)


def _item_failure(obj: dict[str, Any], resp: Any, text: str) -> str | None:
  """Return why a batch output line failed, or None if it is usable."""
  status = obj.get("status")
  if isinstance(status, str) and status:
    return f"Batch item error: {status}"

  error = obj.get("error")
  if error:
    code = error.get("code") if isinstance(error, dict) else None
    if code not in (None, 0):
      return f"Batch item error: {error}"

  if not text:
    diagnostic = _no_text_block_diagnostic(resp)
    if diagnostic:
      return f"Batch item returned no text: {diagnostic}"
  return None


def _is_max_tokens_finish(resp: Any) -> bool:
  """Whether the first candidate stopped at the output token limit."""
  candidate = _safe_get_nested(resp, "candidates", 0)
  finish_reason = _safe_get_nested(
      candidate, "finishReason"
  ) or _safe_get_nested(candidate, "finish_reason")
  return (
      isinstance(finish_reason, (str, int))
      and not isinstance(finish_reason, bool)
      and finish_reason in _MAX_TOKENS_REASONS
  )


def _reject_unusable_line(
    problem: str,
    cfg: BatchConfig,
    original: Exception | None = None,
) -> None:
  """Raise for an unusable output line, or log a warning if ignored.

  Omits the raw line text from messages because it may contain document text.

  Raises:
    InferenceRuntimeError: If errors are not ignored.
  """
  message = f"Batch output line is {problem}"
  if cfg.ignore_item_errors:
    logging.warning("Batch API: Ignoring output line: %s", message)
    return
  error = exceptions.InferenceRuntimeError(
      message, original=original, provider="Gemini"
  )
  if original is not None:
    raise error from original
  raise error


def _parse_batch_line(
    line: str, outputs: dict[int, str], cfg: BatchConfig
) -> None:
  """Parse a single line from batch output JSONL.

  Raises:
    InferenceRuntimeError: If the item failed or the line is not a JSON
      object, and errors are not ignored.
  """
  try:
    obj = json.loads(line)
  except json.JSONDecodeError as e:
    _reject_unusable_line(f"not valid JSON: {e}", cfg, original=e)
    return
  if not isinstance(obj, dict):
    _reject_unusable_line(
        f"valid JSON but not an object (got {type(obj).__name__})", cfg
    )
    return

  key = obj.get("key", "")
  resp = obj.get("response", {})
  text = _extract_text(resp) or ""
  failure = _item_failure(obj, resp, text)
  if failure and not cfg.ignore_item_errors:
    raise exceptions.InferenceRuntimeError(failure, provider="Gemini")
  if failure:
    logging.warning("Batch API: Ignoring failed item %r: %s", key, failure)
  if text and _is_max_tokens_finish(resp):
    logging.warning(
        "Batch API: Item %r stopped at the output token limit"
        " (finish_reason=MAX_TOKENS), so its response is likely incomplete and"
        " may fail to parse. Consider raising max_output_tokens or lowering"
        " max_char_buffer.",
        key,
    )

  try:
    # Extract the original index from the key (e.g., "idx-5" -> 5)
    idx = int(str(key).rsplit(_KEY_IDX, maxsplit=1)[-1])
  except (ValueError, IndexError):
    idx = max(outputs.keys(), default=-1) + 1
  outputs[idx] = text


def _extract_from_file(
    client: genai.Client,
    job: genai.types.BatchJob,
    cfg: BatchConfig,
    expected_count: int,
    project: str | None = None,
) -> list[str]:
  """Extract text outputs from file-based batch results, preserving order.

  Reads results from GCS output directory.

  Args:
    client: google.genai.Client instance for downloading result file.
    job: Completed batch job object with result location.
    cfg: Batch configuration including error handling settings.
    expected_count: Number of prompts submitted (for order preservation).
    project: Optional GCP project ID for GCS result downloads. Falls back to
        client or GOOGLE_CLOUD_PROJECT if omitted.

  Returns:
    List of text outputs corresponding 1:1 to input prompts. Missing results
    are padded with empty strings.

  Raises:
    RuntimeError: If job is missing result location or item has error.
  """
  if not _is_vertexai_client(client):
    raise ValueError("Batch API is only supported with Vertex AI.")

  outputs_by_idx: dict[int, str] = {}

  if not job.dest:
    raise exceptions.InferenceRuntimeError("Vertex AI batch job missing dest")
  gcs_uri = getattr(job.dest, "gcs_uri", None) or getattr(
      job.dest, "gcs_output_directory", None
  )
  if not gcs_uri:
    raise exceptions.InferenceRuntimeError(
        "Vertex AI batch job missing output GCS URI"
    )

  if not gcs_uri.startswith("gs://"):
    raise exceptions.InferenceRuntimeError(f"Invalid GCS URI format: {gcs_uri}")

  bucket_name, _, prefix = gcs_uri[5:].partition("/")

  project = (
      project
      or getattr(client, "project", None)
      or os.getenv("GOOGLE_CLOUD_PROJECT")
  )
  storage_client = storage.Client(project=project)
  bucket = storage_client.bucket(bucket_name)

  # Vertex AI may write multiple output files.
  blobs = list(bucket.list_blobs(prefix=prefix))
  if not blobs:
    raise exceptions.InferenceRuntimeError(
        f"No output files found in {gcs_uri}"
    )

  logging.info("Batch API: Downloading results from %s", gcs_uri)
  logging.info("Batch API: Found %d output files", len(blobs))

  for blob in blobs:
    if not blob.name.endswith(_EXT_JSONL):
      continue

    # Stream file line by line to avoid loading entire file into memory.
    with blob.open("r", encoding="utf-8") as f:
      for line in f:
        if not line.strip():
          continue
        _parse_batch_line(line, outputs_by_idx, cfg)

  logging.info("Batch API: Parsed %d results", len(outputs_by_idx))
  return [outputs_by_idx.get(i, "") for i in range(expected_count)]


def infer_batch(
    client: genai.Client,
    model_id: str,
    prompts: Sequence[str],
    schema_config: dict | None,
    gen_config: dict | None,
    cfg: BatchConfig,
    system_instruction: str | None = None,
    safety_settings: Sequence[Any] | None = None,
    project: str | None = None,
    location: str | None = None,
    tools: Sequence[Any] | None = None,
) -> list[str]:
  """Execute batch inference on multiple prompts using the Vertex AI Batch API.

  This function provides file-based batch processing via Vertex AI. It:
  - Uploads prompts to GCS (Google Cloud Storage)
  - Submits batch job to Vertex AI
  - Polls for job completion
  - Extracts and returns results

  Args:
    client: google.genai.Client instance configured for Vertex AI
        (must have client.vertexai=True).
    model_id: Model identifier (e.g., "gemini-3.5-flash").
    prompts: Sequence of prompts to process in batch.
    schema_config: Optional provider schema config for structured output, as
        produced by GeminiSchema.to_provider_config(). When provided,
        enables JSON mode with the specified schema constraints.
    gen_config: Generation configuration parameters (temperature, top_p, etc.).
    cfg: Batch configuration including thresholds, timeouts, and error handling.
    system_instruction: Optional system instruction text.
    safety_settings: Optional safety settings sequence.
    project: Google Cloud project ID (optional, overrides client/env).
    location: Vertex AI location (optional, overrides client/env).
    tools: Optional tools sequence (e.g., google_search).

  Returns:
    List of text outputs corresponding 1:1 to input prompts. Missing results
    are padded with empty strings.

  Raises:
    RuntimeError: If batch job fails or individual items have errors
        (when cfg.ignore_item_errors is False).
    TimeoutError: If batch job doesn't complete within cfg.timeout seconds.
    InferenceConfigError: If a tool or thinking_config cannot be sent through
        Vertex AI batch, or if no Google Cloud project can be determined.
  """
  if not prompts:
    return []

  if not _is_vertexai_client(client):
    raise ValueError(
        "Batch API is only supported with Vertex AI. To use batch mode, create"
        " your client with: genai.Client(vertexai=True, project='YOUR_PROJECT',"
        " location='us-central1'). For Google AI API keys, batch mode is not"
        " currently supported."
    )

  normalized_gen_config = (
      _normalize_gen_config(gen_config) if gen_config is not None else None
  )

  # Suppress verbose HTTP logs from underlying libraries
  std_logging.getLogger("google.auth.transport.requests").setLevel(
      std_logging.WARNING
  )
  std_logging.getLogger("urllib3.connectionpool").setLevel(std_logging.WARNING)
  for logger_name in _HTTP_TRANSPORT_LOGGER_NAMES:
    std_logging.getLogger(logger_name).setLevel(std_logging.WARNING)
  # Force disable httpx/httpx2 propagation or handlers if level setting fails
  for logger_name in _HTTPX_LOGGER_NAMES:
    std_logging.getLogger(logger_name).disabled = True

  logging.info("Batch API: Processing %d prompts", len(prompts))

  display_base = f"langextract-batch-{int(time.time())}"

  project, location = _get_project_location(client, project, location)
  bucket_location = _resolve_bucket_location(location)
  bucket_name = _get_bucket_name(project, bucket_location)

  cache = GCSBatchCache(bucket_name, project) if cfg.enable_caching else None
  if cache:
    logging.info(
        "Batch API: Using GCS bucket:"
        " https://console.cloud.google.com/storage/browser/%s",
        bucket_name,
    )

  prompts_to_process: list[tuple[int, str]] = []
  cached_results: dict[int, str] = {}

  if cache:

    key_data_list = []
    for prompt in prompts:
      key_data_list.append({
          "model_id": model_id,
          "prompt": prompt,
          "system_instruction": system_instruction,
          "gen_config": normalized_gen_config,
          "safety_settings": safety_settings,
          "tools": tools,
          "schema": schema_config,
      })

    cached_results = cache.get_multi(key_data_list)
    if not cfg.ignore_item_errors:
      # Empty cache entries may be ignored failures saved by an earlier run.
      cached_results = {i: text for i, text in cached_results.items() if text}

    for idx, prompt in enumerate(prompts):
      if idx not in cached_results:
        prompts_to_process.append((idx, prompt))
  else:
    prompts_to_process = list(enumerate(prompts))

  if not prompts_to_process:
    logging.info("Batch API: All %d prompts found in cache", len(prompts))
    return [cached_results[i] for i in range(len(prompts))]

  logging.info(
      "Batch API: %d cached, %d to submit",
      len(cached_results),
      len(prompts_to_process),
  )

  def _process_batch(
      batch_items: Sequence[tuple[int, str]], display: str
  ) -> dict[int, str]:
    """Submit batch job, poll completion, and extract results.

    Returns:
      Dict mapping original index to result text.
    """
    batch_prompts = [p for _, p in batch_items]
    requests = [
        _build_request(
            p,
            schema_config,
            normalized_gen_config,
            system_instruction,
            safety_settings,
            tools,
        )
        for p in batch_prompts
    ]
    job = _submit_file(
        client,
        model_id,
        requests,
        display,
        cfg.retention_days,
        project,
        location,
    )
    if cfg.on_job_create:
      try:
        cfg.on_job_create(job)
      except Exception as e:
        logging.warning("Batch job creation callback failed: %s", e)
    job = _poll_completion(client, job, cfg)
    logging.info("Batch job completed successfully.")
    results = _extract_from_file(
        client, job, cfg, expected_count=len(batch_prompts), project=project
    )

    # Map results back to original indices
    mapped_results = {}
    for (orig_idx, _), result in zip(batch_items, results):
      mapped_results[orig_idx] = result

    return mapped_results

  new_results: dict[int, str] = {}

  if (
      cfg.max_prompts_per_job
      and len(prompts_to_process) > cfg.max_prompts_per_job
  ):
    chunk_size = cfg.max_prompts_per_job
    for chunk_num, i in enumerate(
        range(0, len(prompts_to_process), chunk_size)
    ):
      chunk_items = prompts_to_process[i : i + chunk_size]
      chunk_results = _process_batch(
          chunk_items, f"{display_base}-part-{chunk_num}"
      )
      new_results.update(chunk_results)
  else:
    new_results = _process_batch(prompts_to_process, display_base)

  if cache:
    upload_list = []
    for idx, text in new_results.items():
      prompt = prompts[idx]
      key_data = {
          "model_id": model_id,
          "prompt": prompt,
          "system_instruction": system_instruction,
          "gen_config": normalized_gen_config,
          "safety_settings": safety_settings,
          "tools": tools,
          "schema": schema_config,
      }
      upload_list.append((key_data, text))

    cache.set_multi(upload_list)

  final_outputs = []
  for i in range(len(prompts)):
    if i in cached_results:
      final_outputs.append(cached_results[i])
    else:
      final_outputs.append(new_results.get(i, ""))

  return final_outputs
