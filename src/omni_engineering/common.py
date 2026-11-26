from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor, TrainerCallback

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def load_base(config, device):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this process")
    torch.set_num_threads(4)
    path = ROOT / config["model"]
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForMultimodalLM.from_pretrained(
        path, trust_remote_code=True, local_files_only=True,
        dtype=dtype, attn_implementation="eager")
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    return model, processor


def attach_lora(model, config, adapter=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    if adapter:
        if not (Path(adapter) / "adapter_config.json").is_file():
            raise ValueError("Expected a standard PEFT adapter directory containing adapter_config.json")
        return PeftModel.from_pretrained(model, adapter, is_trainable=True)
    target = r"model\.language_model\..*\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj|w1|w2|w3)"
    if config.get("adapt_projectors", False):
        target += r"|model\.(multi_modal_projector|audio_projector)\.linear_[12]"
    return get_peft_model(model, LoraConfig(
        r=config["rank"], lora_alpha=config["alpha"], lora_dropout=config["lora_dropout"],
        bias="none", task_type="CAUSAL_LM", target_modules=target))


class StopAfter(TrainerCallback):
    """Use the maintained callback API to test an interrupted training run."""
    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            control.should_training_stop = True
            control.should_save = True
        return control


@contextmanager
def output_lock(output, resume):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if list(output.glob("checkpoint-*")) and not resume:
            raise ValueError("Output already contains checkpoints. Use --resume or a fresh --output.")
        yield


def verify_run(config, rows, data_path, output, resume):
    model = ROOT / config["model"]
    media = {}
    for row in rows:
        for message in row["messages"]:
            if isinstance(message["content"], list):
                for item in message["content"]:
                    if "path" in item:
                        media[item["path"]] = digest(data_path.parent / item["path"])
    signature = {
        "config": {key: value for key, value in config.items() if key not in {"output"}},
        "data": digest(data_path), "media": media,
        "model": {str(path.relative_to(model)): digest(path)
                  for path in sorted(model.rglob("*"))
                  if path.is_file() and ".cache" not in path.parts
                  and path.suffix in {".py", ".json", ".safetensors", ".jinja"}},
    }
    manifest = output / "run-manifest.json"
    if resume:
        if not manifest.is_file() or json.loads(manifest.read_text()) != signature:
            raise ValueError("Resume configuration, data or model differs from run manifest")
    else:
        manifest.write_text(json.dumps(signature, indent=2))
