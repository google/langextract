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

"""Supports Input and Output Operations for Data Annotations."""
from __future__ import annotations

import abc
import dataclasses
import ipaddress
import json
import os
import pathlib
import secrets
import stat
from typing import Any, Iterator
from urllib import parse as urlparse

import pandas as pd
import requests

from langextract import data_lib
from langextract import progress
from langextract.core import data
from langextract.core import exceptions

DEFAULT_TIMEOUT_SECONDS = 30


class InvalidDatasetError(exceptions.LangExtractError):
  """Error raised when Dataset is empty or invalid."""


@dataclasses.dataclass(frozen=True)
class Dataset(abc.ABC):
  """A dataset for inputs to LLM Labeler."""

  input_path: pathlib.Path
  id_key: str
  text_key: str

  def load(self, delimiter: str = ',') -> Iterator[data.Document]:
    """Loads the dataset from a CSV file.

    Args:
      delimiter: The delimiter to use when reading the CSV file.

    Yields:
      A Document for each row in the dataset. Rows with an empty ID get a
      generated document ID.

    Raises:
      IOError: If the file does not exist.
      InvalidDatasetError: If the dataset is empty or invalid.
      NotImplementedError: If the file type is not supported.
    """
    if not os.path.exists(self.input_path):
      raise IOError(f'File does not exist: {self.input_path}')

    if str(self.input_path).endswith('.csv'):
      try:
        csv_data = _read_csv(
            self.input_path,
            column_names=[self.text_key, self.id_key],
            delimiter=delimiter,
        )
      except InvalidDatasetError as e:
        raise InvalidDatasetError(f'Empty dataset: {self.input_path}') from e
      for row in csv_data:
        yield data.Document(
            text=row[self.text_key],
            # An empty ID would be skipped on save and collide across rows.
            document_id=row[self.id_key] or None,
        )
    else:
      raise NotImplementedError(f'Unsupported file type: {self.input_path}')


def save_annotated_documents(
    annotated_documents: Iterator[data.AnnotatedDocument],
    output_dir: pathlib.Path | str | None = None,
    output_name: str = 'data.jsonl',
    show_progress: bool = True,
) -> None:
  """Saves annotated documents to a JSON Lines file.

  Args:
    annotated_documents: Iterator over AnnotatedDocument objects to save.
    output_dir: The directory to which the JSONL file should be written.
      Can be a Path object or a string. Defaults to 'test_output/' if None.
    output_name: File name for the JSONL file. Not sanitized; callers
      passing untrusted input (e.g. in a hosted service) should validate
      it first (reject `..`, absolute paths, etc.) to avoid writing
      outside `output_dir`.
    show_progress: Whether to show a progress bar during saving.

  Raises:
    IOError: If the output directory cannot be created.
    InvalidDatasetError: If no documents are produced.
  """
  if output_dir is None:
    output_dir = pathlib.Path('test_output')
  else:
    output_dir = pathlib.Path(output_dir)

  # Resolve the destination before consuming the iterator: a relative
  # path must not drift if the working directory changes mid-save, and a
  # symlinked destination must resolve to its target so the staged
  # replacement writes through the link instead of replacing it.
  output_file = (output_dir / output_name).resolve()
  output_file.parent.mkdir(parents=True, exist_ok=True)

  # The staged replacement for an existing destination takes the
  # destination's group and mode, so the new contents are never staged
  # under looser permissions than the file being replaced.
  destination_stat = _existing_file_stat(output_file)

  has_data = False
  doc_count = 0

  # Create progress bar
  progress_bar = progress.create_save_progress_bar(
      output_path=str(output_file), disable=not show_progress
  )

  # Stream to a temp file in the destination directory and replace the
  # destination only once the whole save succeeds, so a failed save
  # (empty iterator or an error mid-stream) leaves an existing export
  # untouched instead of truncating or partially overwriting it.
  temp_file = None
  try:
    temp_fd, temp_file = _create_staged_file(
        output_file.parent,
        mode=(
            stat.S_IMODE(destination_stat.st_mode) & ~0o070
            if destination_stat is not None
            else 0o666
        ),
    )
    with os.fdopen(temp_fd, mode='w', encoding='utf-8') as f:
      if destination_stat is not None:
        _match_existing_group_and_mode(destination_stat, temp_file)
      for adoc in annotated_documents:
        if not adoc.document_id:
          continue

        doc_dict = data_lib.annotated_document_to_dict(adoc)
        f.write(json.dumps(doc_dict, ensure_ascii=False) + '\n')
        has_data = True
        doc_count += 1
        progress_bar.update(1)
  except BaseException:
    # A progress-bar cleanup failure must not mask the original failure.
    try:
      progress_bar.close()
    except BaseException:
      pass
    raise
  else:
    # Close before committing, so a progress-bar failure fails the save
    # instead of reporting success for a file that was never replaced.
    progress_bar.close()
    if not has_data:
      raise InvalidDatasetError(f'No documents to save in: {output_file}')

    os.replace(temp_file, output_file)
    temp_file = None
  finally:
    if temp_file is not None:
      try:
        temp_file.unlink(missing_ok=True)
      except OSError:
        pass

  if show_progress:
    progress.print_save_complete(doc_count, str(output_file))


def _existing_file_stat(output_file: pathlib.Path) -> os.stat_result | None:
  """Returns the destination's stat result, or None if it is new.

  Args:
    output_file: The resolved destination path.

  Returns:
    The destination's stat result on POSIX, or None when the
    destination does not exist or permissions do not apply.
  """
  if os.name != 'posix':
    return None
  try:
    return output_file.stat()
  except FileNotFoundError:
    return None


def _match_existing_group_and_mode(
    destination_stat: os.stat_result, staged_file: pathlib.Path
) -> None:
  """Applies the destination's group and permission bits to a staged file.

  If the destination's group cannot be taken over, the group permission
  bits are dropped rather than granted to a different group.

  Args:
    destination_stat: The stat result of the existing destination.
    staged_file: The staged replacement for the destination.
  """
  mode = stat.S_IMODE(destination_stat.st_mode)
  try:
    os.chown(staged_file, -1, destination_stat.st_gid)
  except OSError:
    mode &= ~0o070
  os.chmod(staged_file, mode)


def _create_staged_file(
    directory: pathlib.Path, mode: int
) -> tuple[int, pathlib.Path]:
  """Creates the staged output file in the destination's directory.

  Args:
    directory: The directory that will hold the destination.
    mode: The mode to create the file with; the process umask still
      applies, as it would for a plain open().

  Returns:
    The open file descriptor and the path of the staged file.
  """
  for _ in range(100):
    staged_file = directory / f'.lx-save-{secrets.token_hex(8)}.tmp'
    try:
      fd = os.open(staged_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    except FileExistsError:
      continue
    return fd, staged_file
  raise FileExistsError(f'Could not create a staged file in: {directory}')


def load_annotated_documents_jsonl(
    jsonl_path: pathlib.Path,
    show_progress: bool = True,
) -> Iterator[data.AnnotatedDocument]:
  """Loads annotated documents from a JSON Lines file.

  Args:
    jsonl_path: The file path to the JSON Lines file.
    show_progress: Whether to show a progress bar during loading.

  Yields:
    AnnotatedDocument objects.

  Raises:
    IOError: If the file does not exist or is invalid.
  """
  if not os.path.exists(jsonl_path):
    raise IOError(f'File does not exist: {jsonl_path}')

  # Get file size for progress bar
  file_size = os.path.getsize(jsonl_path)

  # Create progress bar
  progress_bar = progress.create_load_progress_bar(
      file_path=str(jsonl_path),
      total_size=file_size if show_progress else None,
      disable=not show_progress,
  )

  doc_count = 0

  try:
    with open(jsonl_path, 'r', encoding='utf-8') as f:
      for line in f:
        progress_bar.update(len(line.encode('utf-8')))

        line = line.strip()
        if not line:
          continue
        doc_dict = json.loads(line)
        doc_count += 1
        yield data_lib.dict_to_annotated_document(doc_dict)
  finally:
    progress_bar.close()

  if show_progress:
    progress.print_load_complete(doc_count, str(jsonl_path))


def _read_csv(
    filepath: pathlib.Path, column_names: list[str], delimiter: str = ','
) -> Iterator[dict[str, Any]]:
  """Reads a CSV file and yields rows as dicts.

  Args:
    filepath: The path to the file.
    column_names: The names of the columns to read.
    delimiter: The delimiter to use when reading the CSV file.

  Yields:
    An iterator of dicts representing each row.

  Raises:
    IOError: If the file does not exist.
    InvalidDatasetError: If the dataset is empty or invalid.
  """
  if not os.path.exists(filepath):
    raise IOError(f'File does not exist: {filepath}')

  try:
    with open(filepath, 'r', encoding='utf-8') as f:
      df = pd.read_csv(
          f,
          usecols=column_names,
          dtype=str,
          delimiter=delimiter,
          # Otherwise, pandas reads 'NA', 'NULL' and empty fields as NaN, even
          # with dtype=str.
          keep_default_na=False,
      )
      for _, row in df.iterrows():
        yield row.to_dict()
  except pd.errors.EmptyDataError as e:
    raise InvalidDatasetError(f'Empty dataset: {filepath}') from e
  except ValueError as e:
    raise InvalidDatasetError(f'Invalid dataset file: {filepath}') from e


def is_url(text: str) -> bool:
  """Check if the given text is a valid URL.

  Uses urllib.parse to validate that the text is a properly formed URL
  with http or https scheme and a valid network location.

  Args:
    text: The string to check.

  Returns:
    True if the text is a valid URL with http(s) scheme, False otherwise.
  """
  if not text or not isinstance(text, str):
    return False

  text = text.strip()

  # Reject text with whitespace (not a pure URL)
  if ' ' in text or '\n' in text or '\t' in text:
    return False

  try:
    result = urlparse.urlparse(text)
    hostname = result.hostname

    # Must have valid scheme, netloc, and hostname
    if not (result.scheme in ('http', 'https') and result.netloc and hostname):
      return False

    # Accept IPs, localhost, or domains with dots
    try:
      ipaddress.ip_address(hostname)
      return True
    except ValueError:
      return hostname == 'localhost' or '.' in hostname
  except (ValueError, AttributeError):
    return False


def download_text_from_url(
    url: str,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    show_progress: bool = True,
    chunk_size: int = 8192,
) -> str:
  """Download text content from a URL with optional progress bar.

  Args:
    url: The URL to download from.
    timeout: Request timeout in seconds.
    show_progress: Whether to show a progress bar during download.
    chunk_size: Size of chunks to download at a time.

  Returns:
    The text content of the URL.

  Raises:
    requests.RequestException: If the download fails.
    ValueError: If the content is not text-based.
  """
  try:
    # Make initial request to get headers. Use a `with` block so the
    # streamed Response is closed even if iter_content raises mid-stream.
    with requests.get(url, stream=True, timeout=timeout) as response:
      response.raise_for_status()

      # Check content type
      content_type = response.headers.get('Content-Type', '').lower()
      if not any(
          ct in content_type
          for ct in ['text/', 'application/json', 'application/xml']
      ):
        # Try to proceed anyway, but warn
        print(f"Warning: Content-Type '{content_type}' may not be text-based")

      # Get content length for progress bar
      total_size = int(response.headers.get('Content-Length', 0))

      filename = url.split('/')[-1][:50]

      # Download content with progress bar
      chunks = []
      if show_progress and total_size > 0:
        progress_bar = progress.create_download_progress_bar(
            total_size=total_size, url=url
        )

        try:
          for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
              chunks.append(chunk)
              progress_bar.update(len(chunk))
        finally:
          progress_bar.close()
      else:
        # Download without progress bar
        for chunk in response.iter_content(chunk_size=chunk_size):
          if chunk:
            chunks.append(chunk)

      # Combine chunks and decode
      content = b''.join(chunks)

      # Try to decode as text
      encodings = ['utf-8', 'latin-1', 'ascii', 'utf-16']
      text_content = None
      for encoding in encodings:
        try:
          text_content = content.decode(encoding)
          break
        except UnicodeDecodeError:
          continue

      if text_content is None:
        raise ValueError(f'Could not decode content from {url} as text')

      # Show content summary with clean formatting
      if show_progress:
        char_count = len(text_content)
        word_count = len(text_content.split())
        progress.print_download_complete(char_count, word_count, filename)

      return text_content

  except requests.RequestException as e:
    raise requests.RequestException(
        f'Failed to download from {url}: {str(e)}'
    ) from e
