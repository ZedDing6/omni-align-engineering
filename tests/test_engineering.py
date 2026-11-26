from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import omni_engineering.collator as collator_module
from omni_engineering.collator import OmniCollator
from omni_engineering.rewards import exact_reward


def test_collator_pads_text_and_concatenates_media(monkeypatch):
    samples=[
        {"input_ids":torch.tensor([[1,2]]),"attention_mask":torch.tensor([[1,1]]),
         "labels":torch.tensor([[-100,2]]),"input_features":torch.ones(1,128,3),
         "feature_attention_mask":torch.ones(1,3)},
        {"input_ids":torch.tensor([[1,3,4]]),"attention_mask":torch.tensor([[1,1,1]]),
         "labels":torch.tensor([[-100,3,4]]),"input_features":torch.ones(1,128,5),
         "feature_attention_mask":torch.ones(1,5)},
    ]
    monkeypatch.setattr(collator_module,"prepare",lambda processor,row,*args:samples[row])
    collator=OmniCollator(SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0)),Path("."),32)
    batch=collator([0,1])
    assert batch["input_ids"].tolist()==[[1,2,0],[1,3,4]]
    assert batch["labels"].tolist()==[[-100,2,-100],[-100,3,4]]
    assert batch["input_features"].shape==(2,128,5)
    assert batch["feature_attention_mask"][0].tolist()==[1,1,1,0,0]


def test_unknown_processor_fields_are_rejected(monkeypatch):
    sample={"input_ids":torch.ones(1,2,dtype=torch.long),
            "labels":torch.ones(1,2,dtype=torch.long),
            "attention_mask":torch.ones(1,2,dtype=torch.long),"unknown":torch.ones(2)}
    monkeypatch.setattr(collator_module,"prepare",lambda *args:sample)
    collator=OmniCollator(SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0)),Path("."),32)
    with pytest.raises(ValueError,match="Unsupported"):
        collator([{}])


def test_exact_rewards_are_per_completion():
    assert exact_reward(["4\n","5"],["4","4"])==[1.,0.]


def test_grpo_uses_maintained_trainer_and_public_rollout_api():
    from omni_engineering.grpo import GRPOTrainer,omni_rollout
    assert GRPOTrainer.__module__.startswith("trl.")
    assert callable(omni_rollout)


def test_engineering_lora_uses_peft():
    from omni_engineering.common import attach_lora
    from transformers import LlamaConfig,LlamaForCausalLM
    # The documented LFM3 target path must match; a different architecture is rejected.
    model=LlamaForCausalLM(LlamaConfig(hidden_size=32,intermediate_size=64,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,vocab_size=32))
    with pytest.raises(ValueError):
        attach_lora(model,{"rank":4,"alpha":8,"lora_dropout":0.0})


def test_text_scoring_support_matches_generation():
    from omni_engineering.grpo import text_score_hook
    class Model(torch.nn.Module):
        def get_base_model(self):
            return SimpleNamespace(_placeholder_token_ids=[1],config=SimpleNamespace(
                mixed_start_token_id=2,audio_start_token_id=3,
                get_text_config=lambda:SimpleNamespace(vocab_size=5)))
        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(support_ids=kwargs.get("support_ids"))
    model=Model()
    handle=text_score_hook(model)
    result=model(input_ids=torch.zeros(1,3,dtype=torch.long),fused_lm_head=True)
    assert result.support_ids.shape==(1,3,2)
    assert result.support_ids[0,0].tolist()==[0,4]
    assert model(input_ids=torch.zeros(1,3,dtype=torch.long)).support_ids is None
    handle.remove()


def test_fused_probabilities_match_explicit_text_distribution():
    from peft import LoraConfig,get_peft_model
    from transformers import LlamaConfig,LlamaForCausalLM
    from trl.trainer.utils import add_fused_lm_head
    from omni_engineering.grpo import text_score_hook
    torch.manual_seed(4)
    base=LlamaForCausalLM(LlamaConfig(vocab_size=8,hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,
        bos_token_id=4,eos_token_id=7,pad_token_id=0))
    base._placeholder_token_ids=[1]
    base.config.mixed_start_token_id=2
    base.config.audio_start_token_id=3
    model=get_peft_model(base,LoraConfig(r=2,lora_alpha=4,target_modules=["q_proj","v_proj"],
                                       task_type="CAUSAL_LM")).eval()
    ids=torch.tensor([[4,5,6,7]])
    labels=torch.tensor([[-100,-100,6,7]])
    raw=model(input_ids=ids).logits[:,:-1].float()
    masked=raw.index_fill(-1,torch.tensor([1,2,3]),-torch.inf)
    expected=masked.log_softmax(-1)[:,1:].gather(-1,ids[:,2:].unsqueeze(-1)).squeeze(-1)
    add_fused_lm_head(base,outputs=("log_probs","entropy"))
    handle=text_score_hook(model)
    result=model(input_ids=ids,labels=labels,fused_lm_head=True)
    assert torch.allclose(result.log_probs[:,1:],expected,atol=1e-5)
    assert torch.isfinite(result.entropy).all()
    result.log_probs.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    handle.remove()
