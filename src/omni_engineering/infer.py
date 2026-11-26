import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel

from .common import ROOT, load_base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/sft.json"))
    parser.add_argument("--question", default="Explain multimodal alignment.")
    parser.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    parser.add_argument("--output", type=Path, default=Path("outputs/inference"))
    args=parser.parse_args()
    config=json.loads((ROOT/args.config).read_text())
    model,processor=load_base(config,args.device)
    model=PeftModel.from_pretrained(model,args.adapter).to(args.device).eval()
    inputs=processor.apply_chat_template([{"role":"user","content":args.question}],
        add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt").to(args.device)
    with torch.inference_mode():
        result=model.generate(**inputs,generation_mode="text",max_new_tokens=64,
                              do_sample=False,return_dict_in_generate=True)
    answer=processor.decode(result.sequences[0,inputs["input_ids"].shape[1]:result.sequence_lengths[0]],
                            skip_special_tokens=True)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"answer.json").write_text(json.dumps({"answer":answer},ensure_ascii=False,indent=2))
    print(answer)


if __name__=="__main__":
    main()
