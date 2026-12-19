"""Optional local vision runtime for Summit AI."""
from __future__ import annotations

import base64
import binascii
import io
from pathlib import Path


class VisionUnavailableError(RuntimeError):
    pass


class LocalVisionRuntime:
    """Load an official local image-text checkpoint only from disk."""

    def __init__(self, model_path: str, device: str = "auto", local_files_only: bool = True):
        try:
            import torch
            import transformers
        except ImportError as exc:
            raise VisionUnavailableError("install transformers and torch for local vision support") from exc
        try:
            from PIL import Image
        except ImportError as exc:
            raise VisionUnavailableError("Pillow is required for local image decoding") from exc

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise VisionUnavailableError("CUDA was requested but is unavailable")

        self.torch = torch
        self.Image = Image
        self.device = torch.device(device)
        self.model_path = str(Path(model_path).resolve())
        if not Path(self.model_path).is_dir():
            raise VisionUnavailableError("vision model must be a local directory")

        try:
            self.processor = transformers.AutoProcessor.from_pretrained(
                self.model_path, local_files_only=local_files_only
            )
            model_class = getattr(transformers, "AutoModelForImageTextToText", None)
            if model_class is None:
                model_class = getattr(transformers, "AutoModelForVision2Seq")
            dtype = "auto" if self.device.type == "cuda" else torch.float32
            self.model = model_class.from_pretrained(
                self.model_path,
                dtype=dtype,
                local_files_only=local_files_only,
                attn_implementation="eager",
            )
        except Exception as exc:
            raise VisionUnavailableError(f"cannot load local vision checkpoint: {exc}") from exc
        self.model.to(self.device)
        self.model.eval()

    def decode_image(self, data: str | bytes, max_bytes: int = 10 * 1024 * 1024, allow_path: bool = True):
        if isinstance(data, str):
            value = data.strip()
            if value.startswith("data:"):
                value = value.split(",", 1)[1] if "," in value else ""
            if not value:
                raise ValueError("image data is empty")
            try:
                raw = base64.b64decode(value, validate=True)
            except (binascii.Error, ValueError) as exc:
                if not allow_path:
                    raise ValueError("HTTP image must be valid base64 data") from exc
                path = Path(value)
                if not path.is_file():
                    raise ValueError("image must be valid base64 or an existing local file path") from exc
                raw = path.read_bytes()
        else:
            raw = bytes(data)
        if len(raw) > max_bytes:
            raise ValueError(f"image exceeds the {max_bytes}-byte limit")
        try:
            return self.Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise ValueError("image data could not be decoded") from exc

    def respond(self, prompt: str, image, max_new_tokens: int = 256, allow_path: bool = True):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("vision prompt must be non-empty")
        if not 1 <= max_new_tokens <= 2048:
            raise ValueError("max_new_tokens must be between 1 and 2048")
        decoded = self.decode_image(image, allow_path=allow_path) if not hasattr(image, "mode") else image.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": decoded}, {"type": "text", "text": prompt.strip()}]}]

        with_text = getattr(self.processor, "apply_chat_template", None)
        if not callable(with_text):
            raise VisionUnavailableError("the selected processor does not support chat templates")
        inputs = with_text(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        if hasattr(inputs, "to"):
            inputs = inputs.to(self.device)
        elif isinstance(inputs, dict):
            inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        input_ids = inputs.get("input_ids") if isinstance(inputs, dict) else getattr(inputs, "input_ids", None)
        if input_ids is None:
            return self.processor.batch_decode(output, skip_special_tokens=True)[0].strip()
        answer_ids = output[0, input_ids.shape[-1]:]
        return self.processor.decode(answer_ids, skip_special_tokens=True).strip()
