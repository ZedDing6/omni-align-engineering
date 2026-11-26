"""Delegate GRPO optimization to TRL, adapt only Omni's generation return object."""
import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import set_seed
from trl import GRPOConfig, GRPOTrainer
from trl.models.utils import unwrap_model_for_generation

from .common import ROOT, StopAfter, attach_lora, load_base, output_lock, verify_run
from .data import read_rows
from .rewards import exact_reward, smoke_length_reward


def text_score_hook(model):
    """Use TRL's support_ids input to score the same text-only token support."""
    base = model.get_base_model()
    blocked = base._placeholder_token_ids + [base.config.mixed_start_token_id, base.config.audio_start_token_id]
    vocab_size = base.config.get_text_config().vocab_size
    def hook(module, inputs, kwargs):
        if not kwargs.get("fused_lm_head", False):
            return inputs, kwargs
        ids = kwargs["input_ids"]
        vocabulary = torch.arange(vocab_size, device=ids.device)
        allowed = vocabulary[~torch.isin(vocabulary, torch.tensor(blocked, device=ids.device))]
        kwargs = dict(kwargs)
        kwargs["support_ids"] = allowed.view(1, 1, -1).expand(*ids.shape, -1)
        return inputs, kwargs
    return model.register_forward_pre_hook(hook, with_kwargs=True)


def omni_rollout(prompts, trainer):
    """TRL's rollout_func API converts Omni's output object to token lists."""
    prompt_ids, completion_ids = [], []
    with unwrap_model_for_generation(
        trainer.model, trainer.accelerator,
        gradient_checkpointing_kwargs=trainer.args.gradient_checkpointing_kwargs,
    ) as model, torch.no_grad():
        for prompt in prompts:
            inputs = trainer.processing_class(prompt, return_tensors="pt", add_special_tokens=False)
            inputs = inputs.to(trainer.accelerator.device)
            output = model.generate(
                **inputs, generation_mode="text", max_new_tokens=trainer.args.max_completion_length,
                do_sample=True, temperature=trainer.args.temperature, top_k=0, top_p=1.0,
                repetition_penalty=1.0, return_dict_in_generate=True)
            length = inputs["input_ids"].shape[1]
            prompt_ids.append(inputs["input_ids"][0].tolist())
            completion_ids.append(output.sequences[0, length:int(output.sequence_lengths[0])].tolist())
    return {"prompt_ids": prompt_ids, "completion_ids": completion_ids, "logprobs": None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/grpo.json"))
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    if args.output:
        config["output"] = str(args.output)
    data_path, output = ROOT / config["data"], ROOT / config["output"]
    rows = read_rows(data_path)
    for row in rows:
        if row["messages"][-1]["role"] != "user" or any(not isinstance(m["content"], str) for m in row["messages"]):
            raise ValueError("This TRL entry currently accepts text prompts and text completions")
    with output_lock(output, args.resume):
        verify_run(config, rows, data_path, output, args.resume)
        set_seed(config["seed"])
        model, processor = load_base(config, args.device)
        model = attach_lora(model, config, args.resume or args.init)
        data = [{"prompt": processor.apply_chat_template(row["messages"], tokenize=False,
                                                        add_generation_prompt=True),
                 "answer":row.get("answer","")} for row in rows]
        if any(len(processor.tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]) >
               config["max_length"] for row in data):
            raise ValueError("Prompt exceeds max_length")
        training = GRPOConfig(
            output_dir=str(output), max_steps=config["max_steps"],
            per_device_train_batch_size=1, gradient_accumulation_steps=config["group_size"],
            num_generations=config["group_size"], generation_batch_size=config["group_size"],
            learning_rate=config["learning_rate"], max_completion_length=config["max_new_tokens"],
            beta=config["beta"], epsilon=.2, loss_type="grpo", scale_rewards="group",
            temperature=1.0, top_k=0, top_p=1.0, use_vllm=False,
            bf16=args.device=="cuda", use_cpu=args.device=="cpu",
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant":False},
            logging_steps=1, save_steps=1, save_total_limit=3, save_strategy="steps",
            report_to="none", seed=config["seed"], dataloader_num_workers=0,
            remove_unused_columns=False)
        trainer = GRPOTrainer(
            model=model, processing_class=processor.tokenizer, args=training,
            reward_funcs=smoke_length_reward if config["reward"]=="length" else exact_reward,
            train_dataset=Dataset.from_list(data), rollout_func=omni_rollout,
            callbacks=[StopAfter(args.stop_after)] if args.stop_after else None)
        if args.resume and (args.resume / "ref" / "adapter_config.json").is_file():
            trainer.model.load_adapter(args.resume / "ref", "ref", is_trainable=False)
            trainer.model.set_adapter("default")
        scoring = text_score_hook(trainer.model)
        try:
            trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
        finally:
            scoring.remove()
        trainer.save_model(str(output / "adapter"))
        (output / "run-config.json").write_text(json.dumps(config,indent=2))
        (output / "result.json").write_text(json.dumps({"global_step":trainer.state.global_step,
                                                      "trainer":"trl.GRPOTrainer"},indent=2))


if __name__ == "__main__":
    main()
