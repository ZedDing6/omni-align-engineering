"""LiquidAI-style Processor + PEFT + Transformers Trainer SFT entry point."""
import argparse
import json
from pathlib import Path

from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments, set_seed

from .collator import OmniCollator
from .common import ROOT, StopAfter, attach_lora, load_base, output_lock, verify_run
from .data import read_rows


class Rows(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/sft.json"))
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    if args.output:
        config["output"] = str(args.output)
    output = ROOT / config["output"]
    data_path = ROOT / config["data"]
    rows = read_rows(data_path)
    with output_lock(output, args.resume):
        verify_run(config, rows, data_path, output, args.resume)
        set_seed(config["seed"])
        model, processor = load_base(config, args.device)
        model = attach_lora(model, config, args.resume or args.init)
        training = TrainingArguments(
            output_dir=str(output), max_steps=config["max_steps"],
            per_device_train_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            learning_rate=config["learning_rate"], lr_scheduler_type="cosine",
            warmup_steps=config["warmup_steps"], max_grad_norm=1.0,
            logging_steps=1, save_strategy="steps", save_steps=1, save_total_limit=3,
            bf16=args.device == "cuda", use_cpu=args.device == "cpu",
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            remove_unused_columns=False, dataloader_num_workers=0,
            report_to="none", seed=config["seed"], data_seed=config["seed"])
        trainer = Trainer(
            model=model, args=training, train_dataset=Rows(rows),
            data_collator=OmniCollator(processor, data_path.parent, config["max_length"]),
            callbacks=[StopAfter(args.stop_after)] if args.stop_after else None)
        trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
        trainer.save_model(str(output / "adapter"))
        (output / "run-config.json").write_text(json.dumps(config, indent=2))
        (output / "result.json").write_text(json.dumps({"global_step":trainer.state.global_step,
                                                      "trainer":"transformers.Trainer"},indent=2))


if __name__ == "__main__":
    main()
