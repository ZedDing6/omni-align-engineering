"""Create local synthetic image/audio/video fixtures for training checks."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import soundfile as sf

root = Path(__file__).resolve().parents[1] / "data"
root.mkdir(parents=True, exist_ok=True)
Image.new("RGB", (128, 128), "red").save(root / "red.png")
tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
sf.write(root / "tone.wav", tone, 16000)
sf.write(root / "speech-target.wav", np.zeros(4800, dtype=np.float32), 24000)
np.save(root / "video.npy", np.stack([
    np.full((128, 128, 3), (i * 60, 0, 0), dtype=np.uint8) for i in range(4)]))
rows = [
    ([{"type":"text","text":"What is 2 + 2?"}], "4."),
    ([{"type":"image","path":"red.png"},{"type":"text","text":"What color is this?"}], "Red."),
    ([{"type":"audio","path":"tone.wav"},{"type":"text","text":"Describe the sound."}], "A steady tone."),
    ([{"type":"video","path":"video.npy","fps":2},{"type":"text","text":"Describe the video."}], "A red image brightens."),
    ([{"type":"image","path":"red.png"},{"type":"audio","path":"tone.wav"},
      {"type":"text","text":"Describe the picture and sound."}], "A red image and a steady tone."),
    ("Perform TTS for hello.", [{"type":"text","text":"<|audio_start|>"},
                               {"type":"audio_out","path":"speech-target.wav"}]),
]
with (root / "multimodal.jsonl").open("w", encoding="utf-8") as file:
    for content, answer in rows:
        file.write(json.dumps({"messages":[{"role":"user","content":content},
                                           {"role":"assistant","content":answer}]}) + "\n")
print(root)
