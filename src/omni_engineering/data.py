import copy
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image


def read_rows(path):
    rows = []
    for line, text in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not text.strip():
            continue
        row = json.loads(text)
        if not isinstance(row, dict):
            raise ValueError(f"Line {line}: expected a JSON object")
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Line {line}: messages must be a nonempty list")
        if not isinstance(row.get("soundtrack", False), bool):
            raise ValueError(f"Line {line}: soundtrack must be boolean")
        for message in messages:
            if (not isinstance(message, dict) or not isinstance(message.get("role"), str)
                    or message["role"] not in {"system", "user", "assistant"}):
                raise ValueError(f"Line {line}: invalid message or role")
            content = message.get("content")
            if isinstance(content, str):
                continue
            if not isinstance(content, list) or not content:
                raise ValueError(f"Line {line}: content must be text or a nonempty list")
            for item in content:
                if (not isinstance(item, dict) or not isinstance(item.get("type"), str)
                        or item["type"] not in {"text", "image", "audio", "audio_out", "video"}):
                    raise ValueError(f"Line {line}: invalid content block")
                field = "text" if item["type"] == "text" else "path"
                if not isinstance(item.get(field), str) or not item[field].strip():
                    raise ValueError(f"Line {line}: {field} must be nonempty text")
        rows.append(row)
    if not rows:
        raise ValueError("Training dataset is empty")
    return rows


def media_kwargs(messages, folder):
    media = {}
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            continue
        for item in content:
            kind = item["type"]
            if kind == "text":
                continue
            path = (folder / item["path"]).resolve()
            if kind == "image":
                with Image.open(path) as image:
                    media.setdefault("images", []).append(image.convert("RGB"))
            elif kind in {"audio", "audio_out"}:
                waveform, rate = sf.read(path, dtype="float32", always_2d=True)
                waveform = waveform.mean(axis=1)
                if not waveform.size or not np.isfinite(waveform).all():
                    raise ValueError(f"Audio must contain finite samples: {path}")
                target_rate = 24000 if kind == "audio_out" else 16000
                if rate != target_rate:
                    import librosa
                    waveform = librosa.resample(waveform, orig_sr=rate, target_sr=target_rate)
                media.setdefault(kind, []).append(waveform)
                if kind == "audio":
                    media["sampling_rate"] = 16000
            elif kind == "video":
                # Predecoded frames avoid depending on a particular container codec.
                frames = np.load(path, allow_pickle=False)
                fps = item.get("fps")
                if (frames.ndim != 4 or frames.shape[-1] != 3 or min(frames.shape[:3]) == 0
                        or frames.dtype != np.uint8 or isinstance(fps, bool)
                        or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0):
                    raise ValueError("Video requires nonempty uint8 [frames,height,width,3] data and finite fps > 0")
                media.setdefault("videos", []).append(frames)
                media.setdefault("video_metadata", []).append(
                    {"fps": fps, "total_num_frames": len(frames)})
            else:
                raise ValueError(f"Unsupported content type: {kind}")
    return media


def encode(processor, messages, folder, prompt=False, soundtrack=False):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=prompt)
    media = media_kwargs(messages, folder)
    if soundtrack:
        media["use_audio_in_video"] = True
    return processor(text=text, return_tensors="pt", **media)


def prepare(processor, row, folder, stage, max_length):
    if stage not in {"sft", "grpo"}:
        raise ValueError("Unknown training stage")
    messages = copy.deepcopy(row["messages"])
    if stage == "sft":
        if messages[-1]["role"] != "assistant" or len(messages) < 2:
            raise ValueError("SFT needs a final assistant answer after the prompt")
        prefix = encode(processor, messages[:-1], folder, prompt=True,
                        soundtrack=row.get("soundtrack", False))
        inputs = encode(processor, messages, folder, soundtrack=row.get("soundtrack", False))
        length = prefix["input_ids"].shape[1]
        if not torch.equal(prefix["input_ids"], inputs["input_ids"][:, :length]):
            raise ValueError("Assistant prefix differs from full template, inspect this row")
        labels = inputs["input_ids"].clone()
        labels[:, :length] = -100
        labels[inputs["attention_mask"] == 0] = -100
        if "audio_out_codes" in inputs:
            token = processor.tokenizer.convert_tokens_to_ids(processor.audio_out_token)
            positions = inputs["input_ids"] == token
            inputs["audio_labels"] = inputs["audio_out_codes"].clone()
            inputs["audio_labels"][positions.nonzero()[:, 1] < length] = -100
            labels[positions] = -100
        if not (labels[:, 1:] != -100).any():
            raise ValueError("No assistant text labels remain")
        inputs["labels"] = labels
    else:
        if messages[-1]["role"] != "user":
            raise ValueError("GRPO messages must end with user")
        if any(item.get("type") == "audio_out" for message in messages
               if isinstance(message["content"], list) for item in message["content"]):
            raise ValueError("GRPO currently supports text completions")
        inputs = encode(processor, messages, folder, prompt=True,
                        soundtrack=row.get("soundtrack", False))
    if inputs["input_ids"].shape[1] > max_length:
        raise ValueError("Example exceeds max_length, split the example instead of truncating labels")
    return inputs
