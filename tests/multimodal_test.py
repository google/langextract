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

"""Tests for native multimodal (text + image / image-only) extraction."""

from __future__ import annotations

import base64
import pathlib
import tempfile
from typing import Any, Iterator, Sequence
from unittest import mock

from absl.testing import absltest
from google.genai import types as genai_types
import requests

from langextract import prompt_validation as pv
from langextract import prompting
import langextract as lx
from langextract.core import base_model
from langextract.core import data
from langextract.core import exceptions
from langextract.core import format_handler as fh
from langextract.core import types as core_types
from langextract.providers import gemini
from langextract.providers import ollama
from langextract.providers import openai

_PNG_BYTES = b"\x89PNG\r\n\x1a\nfake-png-payload"
_JPEG_BYTES = b"\xff\xd8\xff\xe0fake-jpeg-payload"
_WEBP_BYTES = b"RIFF1234WEBPpayload"
_GIF_BYTES = b"GIF89apayload"


class _FakeVisionModel(base_model.BaseLanguageModel):
  """Test model with supports_images=True recording infer calls."""

  def __init__(self, outputs: list[str]):
    super().__init__()
    self.outputs = list(outputs)
    self.calls: list[dict[str, Any]] = []

  @property
  def supports_images(self) -> bool:
    return True

  def infer(
      self, batch_prompts: Sequence[str], **kwargs
  ) -> Iterator[Sequence[core_types.ScoredOutput]]:
    self.calls.append({"batch_prompts": list(batch_prompts), "kwargs": kwargs})
    for _ in batch_prompts:
      yield [core_types.ScoredOutput(score=1.0, output=self.outputs.pop(0))]


class _FakeTextModel(base_model.BaseLanguageModel):
  """Test model inheriting default supports_images=False."""

  def __init__(self, response: str = '{"extractions": []}'):
    super().__init__()
    self.response = response
    self.calls: list[dict[str, Any]] = []

  def infer(
      self, batch_prompts: Sequence[str], **kwargs
  ) -> Iterator[Sequence[core_types.ScoredOutput]]:
    self.calls.append({"batch_prompts": list(batch_prompts), "kwargs": kwargs})
    for _ in batch_prompts:
      yield [core_types.ScoredOutput(score=1.0, output=self.response)]


def _examples(with_image: bool = False) -> list[data.ExampleData]:
  return [
      data.ExampleData(
          text="" if with_image else "Invoice #101 total $50.",
          images=[_PNG_BYTES] if with_image else [],
          extractions=[
              data.Extraction(extraction_class="total", extraction_text="$50")
          ],
      )
  ]


class MultimodalTest(absltest.TestCase):
  """Unit tests for multimodal image handling and extraction."""

  def test_image_bytes_and_mime_sniffing(self):
    cases = (
        (_PNG_BYTES, "image/png"),
        (_JPEG_BYTES, "image/jpeg"),
        (_WEBP_BYTES, "image/webp"),
        (_GIF_BYTES, "image/gif"),
    )
    for raw, expected in cases:
      self.assertEqual(
          data.Image.from_bytes(raw).resolved_mime_type(), expected
      )
    img = data.Image.from_bytes(_PNG_BYTES)
    expected_b64 = base64.b64encode(_PNG_BYTES).decode("ascii")
    self.assertEqual(img.to_base64(), expected_b64)
    self.assertEqual(img.to_data_uri(), f"data:image/png;base64,{expected_b64}")

  def test_image_file_url_and_data_uri(self):
    b64 = base64.b64encode(_PNG_BYTES).decode("ascii")
    from_uri = data.coerce_image(f"data:image/png;base64,{b64}")
    self.assertFalse(from_uri.is_remote_url)
    self.assertEqual(from_uri.to_bytes(), _PNG_BYTES)
    self.assertEqual(from_uri.resolved_mime_type(), "image/png")

    remote = data.coerce_image("https://example.com/photo.jpg?size=lg")
    self.assertTrue(remote.is_remote_url)
    self.assertEqual(remote.resolved_mime_type(), "image/jpeg")
    self.assertTrue(data.coerce_image("gs://bucket/doc.png").is_remote_url)

    with tempfile.TemporaryDirectory() as tmpdir:
      path = pathlib.Path(tmpdir) / "scan.bin"
      path.write_bytes(_PNG_BYTES)
      from_path = data.coerce_image(str(path))
      self.assertEqual(from_path.to_bytes(), _PNG_BYTES)
      self.assertEqual(from_path.resolved_mime_type(), "image/png")

  def test_image_validation_errors(self):
    invalid_builders = (
        lambda: data.Image(data=_PNG_BYTES, url="https://example.com/a.png"),
        lambda: data.Image(data=b""),
        lambda: data.Image(url="ftp://example.com/a.png"),
        lambda: data.coerce_image(123),  # type: ignore[arg-type]
        lambda: data.Image(url="https://example.com/a.png").to_bytes(),
        lambda: data.Image(url="gs://bucket/a.png").to_data_uri(),
        lambda: data.Image(data=b"unknown").resolved_mime_type(),
        lambda: data.Image(url="data:image/png;base64,!!!").to_bytes(),
    )
    for fn in invalid_builders:
      with self.assertRaises(exceptions.InferenceConfigError):
        fn()

  def test_document_and_example_image_coercion(self):
    doc = data.Document(text="Receipt", images=[_PNG_BYTES])
    self.assertLen(doc.images, 1)
    self.assertIsInstance(doc.images[0], data.Image)
    self.assertEqual(doc.with_additional_context("USD").images, doc.images)

    ex = _examples(with_image=True)[0]
    self.assertLen(ex.images, 1)
    self.assertIsInstance(ex.images[0], data.Image)

  def test_prompt_validation_and_tags(self):
    img_examples = _examples(with_image=True)
    report = pv.validate_prompt_alignment(img_examples)
    self.assertFalse(report.has_failed)
    self.assertEmpty(report.issues)

    gen_img = prompting.QAPromptGenerator(
        template=prompting.PromptTemplateStructured(
            description="Extract total.", examples=img_examples
        ),
        format_handler=fh.FormatHandler(use_fences=False),
    )
    rendered = gen_img.render("", num_target_images=2)
    self.assertIn("Q: [Image 1]", rendered)
    self.assertIn("Q: [Image 2], [Image 3]", rendered)

    gen_txt = prompting.QAPromptGenerator(
        template=prompting.PromptTemplateStructured(
            description="Extract total.", examples=_examples(with_image=False)
        ),
        format_handler=fh.FormatHandler(use_fences=False),
    )
    self.assertEqual(
        gen_txt.render("Hi", num_target_images=1), gen_txt.render("Hi")
    )

  def test_extract_image_only_and_validation(self):
    model = _FakeVisionModel(['{"extractions": [{"total": "$99"}]}'])
    res = lx.extract(
        images=[_PNG_BYTES],
        prompt_description="Extract totals.",
        examples=_examples(with_image=True),
        model=model,
        show_progress=False,
    )
    self.assertLen(res.extractions, 1)
    self.assertEqual(res.extractions[0].extraction_text, "$99")
    self.assertIsNone(res.extractions[0].char_interval)
    self.assertLen(model.calls[0]["kwargs"]["batch_images"][0], 2)

    with self.assertRaises(ValueError):
      lx.extract(
          prompt_description="Extract.", examples=_examples(), model=model
      )
    with self.assertRaises(ValueError):
      lx.extract(
          text_or_documents=[data.Document(text="hi")],
          images=[_PNG_BYTES],
          prompt_description="Extract.",
          examples=_examples(),
          model=model,
      )

  def test_extract_text_plus_image_and_backcompat(self):
    model = _FakeVisionModel(['{"extractions": [{"total": "$42"}]}'])
    docs = [data.Document(text="Receipt total is $42.", images=[_PNG_BYTES])]
    res = lx.extract(
        text_or_documents=docs,
        prompt_description="Extract totals.",
        examples=_examples(),
        model=model,
        show_progress=False,
    )
    ext = res[0].extractions[0]
    self.assertEqual(ext.alignment_status, data.AlignmentStatus.MATCH_EXACT)
    span = ext.char_interval
    self.assertEqual(res[0].text[span.start_pos : span.end_pos], "$42")
    self.assertLen(model.calls[0]["kwargs"]["batch_images"][0], 1)

    text_model = _FakeTextModel('{"extractions": [{"total": "$50"}]}')
    lx.extract(
        text_or_documents="Invoice #101 total $50.",
        prompt_description="Extract.",
        examples=_examples(),
        model=text_model,
        show_progress=False,
    )
    self.assertNotIn("batch_images", text_model.calls[0]["kwargs"])

  def test_extract_rejects_unsupported_model(self):
    text_model = _FakeTextModel()
    with self.assertRaises(exceptions.InferenceConfigError):
      lx.extract(
          images=[_PNG_BYTES],
          prompt_description="X",
          examples=_examples(),
          model=text_model,
      )
    with self.assertRaises(exceptions.InferenceConfigError):
      lx.extract(
          text_or_documents=[data.Document(text="Hello", images=[_PNG_BYTES])],
          prompt_description="X",
          examples=_examples(),
          model=text_model,
          show_progress=False,
      )

  @mock.patch("google.genai.Client", autospec=True)
  def test_gemini_multimodal_and_batch_error(self, mock_client_cls):
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.return_value = mock.Mock(
        text='{"extractions": []}'
    )
    model = gemini.GeminiLanguageModel(model_id="gemini-2.5-flash", api_key="k")
    self.assertTrue(model.supports_images)
    imgs = [
        data.Image.from_bytes(_PNG_BYTES),
        data.Image.from_url("https://example.com/a.jpg"),
    ]
    out = list(model.infer(["Extract"], batch_images=[imgs]))
    self.assertEqual(out[0][0].output, '{"extractions": []}')

    contents = mock_client.models.generate_content.call_args.kwargs["contents"]
    self.assertLen(contents, 3)
    self.assertIsInstance(contents[0], genai_types.Part)
    self.assertEqual(contents[0].inline_data.data, _PNG_BYTES)
    self.assertEqual(
        contents[1].file_data.file_uri, "https://example.com/a.jpg"
    )
    self.assertEqual(contents[2], "Extract")

    with self.assertRaises(exceptions.InferenceConfigError):
      list(model.infer(["a", "b"], batch_images=[[imgs[0]]]))

    batch_model = gemini.GeminiLanguageModel(
        model_id="gemini-2.5-flash",
        api_key="k",
        batch={
            "enabled": True,
            "threshold": 1,
            "enable_caching": False,
            "retention_days": None,
        },
    )
    with self.assertRaises(exceptions.InferenceConfigError):
      list(batch_model.infer(["Extract"], batch_images=[[imgs[0]]]))

  @mock.patch("openai.OpenAI", autospec=True)
  def test_openai_multimodal_and_batch_error(self, mock_openai_cls):
    mock_client = mock.Mock()
    mock_openai_cls.return_value = mock_client
    mock_client.chat.completions.create.return_value = mock.Mock(
        choices=[
            mock.Mock(
                message=mock.Mock(content='{"extractions": []}', refusal=None)
            )
        ]
    )
    model = openai.OpenAILanguageModel(model_id="gpt-4o", api_key="k")
    self.assertTrue(model.supports_images)
    img = data.Image.from_bytes(_PNG_BYTES)
    list(model.infer(["Extract"], batch_images=[[img]]))

    messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
    self.assertEqual(
        messages[-1]["content"],
        [
            {"type": "text", "text": "Extract"},
            {"type": "image_url", "image_url": {"url": img.to_data_uri()}},
        ],
    )
    with self.assertRaises(exceptions.InferenceConfigError):
      list(
          model.infer(
              ["Extract"], batch_images=[[data.Image.from_url("gs://b/a.png")]]
          )
      )

    batch_model = openai.OpenAILanguageModel(
        model_id="gpt-4o", api_key="k", batch={"enabled": True, "threshold": 1}
    )
    with self.assertRaises(exceptions.InferenceConfigError):
      list(batch_model.infer(["Extract"], batch_images=[[img]]))

  @mock.patch.object(requests, "post", autospec=True)
  def test_ollama_multimodal_and_remote_error(self, mock_post):
    mock_post.return_value = mock.Mock(
        status_code=200,
        json=mock.Mock(return_value={"response": '{"extractions": []}'}),
    )
    model = ollama.OllamaLanguageModel(model_id="llava:latest")
    self.assertTrue(model.supports_images)
    img = data.Image.from_bytes(_PNG_BYTES)
    list(model.infer(["Extract"], batch_images=[[img]]))
    gen_payload = mock_post.call_args.kwargs["json"]
    self.assertEqual(gen_payload["images"], [img.to_base64()])
    self.assertNotIn("images", gen_payload["options"])

    mock_post.return_value = mock.Mock(
        status_code=200,
        json=mock.Mock(
            return_value={"message": {"content": '{"extractions": []}'}}
        ),
    )
    chat_model = ollama.OllamaLanguageModel(model_id="gpt-oss:20b")
    list(chat_model.infer(["Extract"], batch_images=[[img]]))
    self.assertEqual(
        mock_post.call_args.kwargs["json"]["messages"][-1]["images"],
        [img.to_base64()],
    )

    with self.assertRaises(exceptions.InferenceConfigError):
      list(
          model.infer(
              ["Extract"],
              batch_images=[[data.Image.from_url("https://example.com/a.png")]],
          )
      )


if __name__ == "__main__":
  absltest.main()
