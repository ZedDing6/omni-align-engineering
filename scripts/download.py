import json
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[1]
repo = "LiquidAI/LFM3-Omni-2B"
revision = json.loads((root / "model-revisions.json").read_text())[repo]
snapshot_download(repo, revision=revision, local_dir=root / "models/LFM3-Omni-2B",
                  ignore_patterns=["assets/*"], max_workers=4)
