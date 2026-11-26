from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from .data import prepare


@dataclass
class OmniCollator:
    processor: object
    folder: Path
    max_length: int

    def __call__(self, rows):
        samples = [prepare(self.processor, row, self.folder, "sft", self.max_length) for row in rows]
        if not samples:
            raise ValueError("Empty batch")
        batch = {}
        for key, padding in (("input_ids", self.processor.tokenizer.pad_token_id),
                             ("attention_mask", 0), ("labels", -100)):
            batch[key] = pad_sequence([sample[key][0] for sample in samples],
                                      batch_first=True, padding_value=padding)
        for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw",
                    "audio_out_codes", "audio_labels"):
            values = [sample[key] for sample in samples if key in sample]
            if values:
                batch[key] = torch.cat(values, dim=0)
        audio = [sample for sample in samples if "input_features" in sample]
        if audio:
            length = max(sample["input_features"].shape[-1] for sample in audio)
            for key in ("input_features", "feature_attention_mask"):
                batch[key] = torch.cat([F.pad(sample[key], (0, length - sample[key].shape[-1]))
                                        for sample in audio], dim=0)
        known = set(batch)
        for sample in samples:
            unknown = sample.keys() - known
            if unknown:
                raise ValueError(f"Unsupported processor fields: {unknown}")
        return batch
