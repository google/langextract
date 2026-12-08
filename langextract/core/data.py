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

"""Classes used to represent core data types of annotation pipeline."""
from __future__ import annotations

import base64
import binascii
from collections.abc import Sequence
import dataclasses
import enum
import mimetypes
import pathlib
import urllib.parse
import uuid

from langextract.core import exceptions
from langextract.core import tokenizer
from langextract.core import types

FormatType = types.FormatType  # Backward compat

EXTRACTIONS_KEY = "extractions"
ATTRIBUTE_SUFFIX = "_attributes"

__all__ = [
    "AlignmentStatus",
    "CharInterval",
    "Extraction",
    "Image",
    "Document",
    "AnnotatedDocument",
    "ExampleData",
    "FormatType",
    "EXTRACTIONS_KEY",
    "ATTRIBUTE_SUFFIX",
    "coerce_image",
]


def _sniff_image_mime_type(raw: bytes) -> str | None:
  """Infer image MIME type from magic bytes."""
  if raw.startswith(b"\x89PNG\r\n\x1a\n"):
    return "image/png"
  if raw.startswith(b"\xff\xd8\xff"):
    return "image/jpeg"
  if raw.startswith((b"GIF87a", b"GIF89a")):
    return "image/gif"
  if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
    return "image/webp"
  return None


def _parse_data_uri(uri: str) -> tuple[str, bytes]:
  """Decode a data: URI into `(mime_type, raw_bytes)`."""
  header, sep, payload = uri[5:].partition(",")
  if not sep:
    raise exceptions.InferenceConfigError("Invalid data: image URI.")
  parts = [part for part in header.split(";") if part]
  is_base64 = bool(parts and parts[-1].lower() == "base64")
  if is_base64:
    parts = parts[:-1]
  mime_type = parts[0] if parts else "application/octet-stream"
  if is_base64:
    try:
      return mime_type, base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error) as e:
      raise exceptions.InferenceConfigError(
          "Invalid base64 payload in data: image URI."
      ) from e
  return mime_type, urllib.parse.unquote_to_bytes(payload)


@dataclasses.dataclass
class Image:
  """Image input for multimodal extraction."""

  data: bytes | None = None
  url: str | None = None
  path: pathlib.Path | str | None = None
  mime_type: str | None = None

  def __post_init__(self) -> None:
    sources = sum(x is not None for x in (self.data, self.url, self.path))
    if sources != 1:
      raise exceptions.InferenceConfigError(
          "Image requires exactly one of data, url, or path."
      )
    if self.data is not None:
      if not isinstance(self.data, (bytes, bytearray)) or not self.data:
        raise exceptions.InferenceConfigError(
            "Image.data must be non-empty bytes."
        )
      self.data = bytes(self.data)
    if self.url is not None:
      if not isinstance(self.url, str) or not self.url.strip():
        raise exceptions.InferenceConfigError(
            "Image.url must be a non-empty string."
        )
      if not self.url.startswith(("http://", "https://", "gs://", "data:")):
        raise exceptions.InferenceConfigError(
            "Image.url must start with http://, https://, gs://, or data:."
        )
    if self.path is not None:
      self.path = pathlib.Path(self.path)

  @classmethod
  def from_file(
      cls, path: str | pathlib.Path, mime_type: str | None = None
  ) -> Image:
    return cls(path=path, mime_type=mime_type)

  @classmethod
  def from_bytes(cls, data: bytes, mime_type: str | None = None) -> Image:
    return cls(data=data, mime_type=mime_type)

  @classmethod
  def from_url(cls, url: str, mime_type: str | None = None) -> Image:
    return cls(url=url, mime_type=mime_type)

  @property
  def is_remote_url(self) -> bool:
    """Return True when sourced from an http(s) or gs URI."""
    return self.url is not None and not self.url.startswith("data:")

  def to_bytes(self) -> bytes:
    """Return raw image bytes for local files, data URIs, or byte buffers."""
    if self.data is not None:
      return self.data
    if self.path is not None:
      return pathlib.Path(self.path).read_bytes()
    if self.url is not None and self.url.startswith("data:"):
      return _parse_data_uri(self.url)[1]
    raise exceptions.InferenceConfigError(
        f"Cannot read raw bytes from remote image URL: {self.url!r}."
    )

  def resolved_mime_type(self, *, allow_unknown: bool = False) -> str | None:
    """Resolve image MIME type from metadata, extension, or magic bytes."""
    resolved = self.mime_type
    if not resolved and self.url is not None:
      if self.url.startswith("data:"):
        resolved = _parse_data_uri(self.url)[0]
      else:
        guessed, _ = mimetypes.guess_type(self.url.split("?", 1)[0])
        if guessed and guessed.startswith("image/"):
          resolved = guessed
    if not resolved and self.path is not None:
      path_obj = pathlib.Path(self.path)
      if path_obj.is_file():
        resolved = _sniff_image_mime_type(path_obj.read_bytes())
      if not resolved:
        guessed, _ = mimetypes.guess_type(path_obj.name)
        if guessed and guessed.startswith("image/"):
          resolved = guessed
    if not resolved and self.data is not None:
      resolved = _sniff_image_mime_type(self.data)
    if resolved or allow_unknown:
      return resolved
    raise exceptions.InferenceConfigError(
        "Could not determine image mime_type; please specify mime_type."
    )

  def to_base64(self) -> str:
    """Return base64-encoded image bytes."""
    return base64.b64encode(self.to_bytes()).decode("ascii")

  def to_data_uri(self) -> str:
    """Return an image URL or base64 data: URI suitable for OpenAI."""
    if self.url is not None:
      if self.url.startswith("gs://"):
        raise exceptions.InferenceConfigError(
            "gs:// image URLs are not supported by OpenAI; pass bytes, a"
            " local path, or an http(s)/data URL."
        )
      return self.url
    mime_type = self.resolved_mime_type()
    return f"data:{mime_type};base64,{self.to_base64()}"


def coerce_image(item: Image | str | pathlib.Path | bytes) -> Image:
  """Convert a path, URL, data URI, or bytes object into an Image."""
  if isinstance(item, Image):
    return item
  if isinstance(item, (bytes, bytearray)):
    return Image(data=bytes(item))
  if isinstance(item, pathlib.Path):
    return Image(path=item)
  if isinstance(item, str):
    if item.startswith(("http://", "https://", "gs://", "data:")):
      return Image(url=item)
    return Image(path=item)
  raise exceptions.InferenceConfigError(
      f"Unsupported image input type: {type(item).__name__}."
  )


class AlignmentStatus(enum.Enum):
  MATCH_EXACT = "match_exact"
  MATCH_GREATER = "match_greater"
  MATCH_LESSER = "match_lesser"
  MATCH_FUZZY = "match_fuzzy"


@dataclasses.dataclass
class CharInterval:
  """Class for representing a character interval.

  Attributes:
    start_pos: The starting position of the interval (inclusive).
    end_pos: The ending position of the interval (exclusive).
  """

  start_pos: int | None = None
  end_pos: int | None = None


@dataclasses.dataclass(init=False)
class Extraction:
  """Represents an extraction extracted from text.

  This class encapsulates an extraction's characteristics and its position
  within the source text. It can represent a diverse range of information for
  NLP information extraction tasks.

  Attributes:
    extraction_class: The class of the extraction.
    extraction_text: The text of the extraction.
    char_interval: The character interval of the extraction in the original
      text. None when the extraction text could not be located in the source
      document.
    alignment_status: The alignment status of the extraction.
    extraction_index: The index of the extraction in the list of extractions.
    group_index: The index of the group the extraction belongs to.
    description: A description of the extraction.
    attributes: A list of attributes of the extraction.
    token_interval: The token interval of the extraction.
  """

  extraction_class: str
  extraction_text: str
  char_interval: CharInterval | None = None
  alignment_status: AlignmentStatus | None = None
  extraction_index: int | None = None
  group_index: int | None = None
  description: str | None = None
  attributes: dict[str, str | list[str]] | None = None
  _token_interval: tokenizer.TokenInterval | None = dataclasses.field(
      default=None, repr=False, compare=False
  )

  def __init__(
      self,
      extraction_class: str,
      extraction_text: str,
      *,
      token_interval: tokenizer.TokenInterval | None = None,
      char_interval: CharInterval | None = None,
      alignment_status: AlignmentStatus | None = None,
      extraction_index: int | None = None,
      group_index: int | None = None,
      description: str | None = None,
      attributes: dict[str, str | list[str]] | None = None,
  ):
    self.extraction_class = extraction_class
    self.extraction_text = extraction_text
    self.char_interval = char_interval
    self._token_interval = token_interval
    self.alignment_status = alignment_status
    self.extraction_index = extraction_index
    self.group_index = group_index
    self.description = description
    self.attributes = attributes

  @property
  def token_interval(self) -> tokenizer.TokenInterval | None:
    return self._token_interval

  @token_interval.setter
  def token_interval(self, value: tokenizer.TokenInterval | None) -> None:
    self._token_interval = value


@dataclasses.dataclass
class Document:
  """Document class for annotating documents.

  Attributes:
    text: Raw text representation for the document.
    document_id: Unique identifier for each document and is auto-generated if
      not set.
    additional_context: Additional context to supplement prompt instructions.
    tokenized_text: Tokenized text for the document, computed from `text`.
  """

  text: str = ""
  additional_context: str | None = None
  images: list[Image] = dataclasses.field(default_factory=list)
  _document_id: str | None = dataclasses.field(
      default=None, init=False, repr=False, compare=False
  )
  _tokenized_text: tokenizer.TokenizedText | None = dataclasses.field(
      init=False, default=None, repr=False, compare=False
  )

  def __init__(
      self,
      text: str = "",
      *,
      document_id: str | None = None,
      additional_context: str | None = None,
      images: Sequence[Image | str | pathlib.Path | bytes] | None = None,
  ):
    self.text = text
    self.additional_context = additional_context
    self.images = [coerce_image(img) for img in images] if images else []
    self._document_id = document_id

  @property
  def document_id(self) -> str:
    """Returns the document ID, generating a unique one if not set."""
    if self._document_id is None:
      self._document_id = f"doc_{uuid.uuid4().hex[:8]}"
    return self._document_id

  @document_id.setter
  def document_id(self, value: str | None) -> None:
    """Sets the document ID."""
    self._document_id = value

  @property
  def tokenized_text(self) -> tokenizer.TokenizedText:
    # `text` is a public field, so the cache may hold tokens for older text.
    if self._tokenized_text is None or self._tokenized_text.text != self.text:
      self._tokenized_text = tokenizer.tokenize(self.text)
    return self._tokenized_text

  @tokenized_text.setter
  def tokenized_text(self, value: tokenizer.TokenizedText) -> None:
    self._tokenized_text = value

  def with_additional_context(
      self, additional_context: str | None
  ) -> "Document":
    """Return a copy of this Document with additional_context overridden.

    The copy shares this Document's ID, generating one if needed, and
    preserves any cached tokenization without invoking the tokenization
    property getter.

    Args:
      additional_context: Value to set on the returned copy.
    """
    new_doc = Document(
        text=self.text,
        document_id=self.document_id,
        additional_context=additional_context,
        images=self.images,
    )
    if self._tokenized_text is not None:
      new_doc.tokenized_text = self._tokenized_text
    return new_doc


@dataclasses.dataclass
class AnnotatedDocument:
  """Class for representing annotated documents.

  Attributes:
    document_id: Unique identifier for each document - autogenerated if not
      set.
    extractions: List of extractions in the document.
    text: Raw text representation of the document.
    tokenized_text: Tokenized text of the document, computed from `text`.
  """

  extractions: list[Extraction] | None = None
  text: str | None = None
  _document_id: str | None = dataclasses.field(
      default=None, init=False, repr=False, compare=False
  )
  _tokenized_text: tokenizer.TokenizedText | None = dataclasses.field(
      init=False, default=None, repr=False, compare=False
  )

  def __init__(
      self,
      *,
      document_id: str | None = None,
      extractions: list[Extraction] | None = None,
      text: str | None = None,
  ):
    self.extractions = extractions
    self.text = text
    self._document_id = document_id

  @property
  def document_id(self) -> str:
    """Returns the document ID, generating a unique one if not set."""
    if self._document_id is None:
      self._document_id = f"doc_{uuid.uuid4().hex[:8]}"
    return self._document_id

  @document_id.setter
  def document_id(self, value: str | None) -> None:
    """Sets the document ID."""
    self._document_id = value

  @property
  def tokenized_text(self) -> tokenizer.TokenizedText | None:
    if self.text is None:
      self._tokenized_text = None
    elif self._tokenized_text is None or self._tokenized_text.text != self.text:
      self._tokenized_text = tokenizer.tokenize(self.text)
    return self._tokenized_text

  @tokenized_text.setter
  def tokenized_text(self, value: tokenizer.TokenizedText) -> None:
    self._tokenized_text = value


@dataclasses.dataclass
class ExampleData:
  """A single training/example data instance for a structured prompting.

  Attributes:
    text: The raw input text (sentence, paragraph, etc.).
    extractions: A list of Extraction objects extracted from the text.
    images: Optional list of example images accompanying `text`.
  """

  text: str = ""
  extractions: list[Extraction] = dataclasses.field(default_factory=list)
  images: list[Image] = dataclasses.field(default_factory=list)

  def __post_init__(self) -> None:
    if self.images:
      self.images = [coerce_image(img) for img in self.images]
