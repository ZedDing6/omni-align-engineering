"""Execute maintained-trainer update, resume, adapter and multimodal checks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from safetensors.torch import load_file
import torch

ROOT=Path(__file__).resolve().parents[1]


def weights(directory):
    return load_file(str(directory/"adapter_model.safetensors"))


def changed(left,right):
    return left.keys()==right.keys() and any(not torch.equal(left[key],right[key]) for key in left)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=parser.parse_args()
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run this verification from the host terminal.")
    (ROOT/"outputs").mkdir(exist_ok=True)
    result=Path(tempfile.mkdtemp(prefix="verification-",dir=ROOT/"outputs"))
    env=dict(os.environ)
    env["HF_HOME"]=str(ROOT/".cache/huggingface")
    env["HF_MODULES_CACHE"]=str(ROOT/".cache/modules")
    env["PYTHONPATH"]=str(ROOT/"src")
    def run(module,*arguments):
        name=module.rsplit(".",1)[-1]+"-"+str(len(list(result.glob("*.log"))))
        with (result/(name+".log")).open("w") as log:
            subprocess.run([sys.executable,"-m",module,*map(str,arguments)],
                           cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(f"Engineering verification output: {result}",flush=True)
    subprocess.run([sys.executable,"scripts/prepare_training_data.py"],cwd=ROOT,env=env,check=True)
    sft,grpo,multi=result/"sft",result/"grpo",result/"multimodal"
    run("omni_engineering.sft","--device",args.device,"--stop-after",1,"--output",sft)
    first=weights(sft/"checkpoint-1")
    assert any(torch.count_nonzero(value) for key,value in first.items() if "lora_B" in key)
    run("omni_engineering.sft","--device",args.device,"--resume",sft/"checkpoint-1","--output",sft)
    second=weights(sft/"checkpoint-2")
    assert changed(first,second)
    assert json.loads((sft/"checkpoint-2/trainer_state.json").read_text())["global_step"]==2
    run("omni_engineering.grpo","--config","configs/grpo_smoke.json","--device",args.device,
        "--init",sft/"adapter","--stop-after",1,"--output",grpo)
    policy=weights(grpo/"checkpoint-1")
    ref=weights(grpo/"checkpoint-1/ref")
    assert changed(second,policy)
    assert ref.keys()==second.keys() and all(torch.equal(value,second[key]) for key,value in ref.items())
    run("omni_engineering.grpo","--config","configs/grpo_smoke.json","--device",args.device,
        "--resume",grpo/"checkpoint-1","--output",grpo)
    resumed=weights(grpo/"checkpoint-2")
    restored_ref=weights(grpo/"checkpoint-2/ref")
    assert changed(policy,resumed)
    assert all(torch.equal(value,restored_ref[key]) for key,value in ref.items())
    run("omni_engineering.sft","--config","configs/sft_multimodal.json","--device",args.device,
        "--output",multi)
    projection=[value for key,value in weights(multi/"adapter").items()
                if "lora_B" in key and ("multi_modal_projector" in key or "audio_projector" in key)]
    assert len(projection)==4 and all(torch.count_nonzero(value) for value in projection)
    run("omni_engineering.infer","--adapter",grpo/"adapter","--device",args.device,
        "--output",result/"inference")
    assert json.loads((result/"inference/answer.json").read_text())["answer"].strip()
    checks={"route":"engineering","device":args.device,"sft_update":True,"sft_resume":True,
            "grpo_update":True,"grpo_resume":True,"frozen_reference_restored":True,
            "multimodal_sft":True,"standard_peft_adapter":True,"projectors_updated":True,
            "inference":True,"output":str(result)}
    (result/"CHECKS.json").write_text(json.dumps(checks,indent=2))
    (ROOT/"reports").mkdir(exist_ok=True)
    (ROOT/"reports"/f"verification-{args.device}.json").write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2),flush=True)


if __name__=="__main__":
    main()
