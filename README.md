# OmniAlign Engineering

我把 LFM3-Omni 的应用训练单独放在这个项目中。SFT 使用 Transformers Trainer，适配器使用 PEFT，GRPO 使用 TRL。想逐行学习 LoRA 和训练循环时，我使用旁边的 OmniAlign Lab 学习项目。

本项目使用 LiquidAI 发布的模型架构和 Processor。自己维护的部分是 JSONL 数据转换、多模态批处理、奖励函数和 Omni 生成接口与 TRL 的适配。

## 安装

~~~bash
bash scripts/setup.sh
conda activate omni-align-engineering
export HF_HOME="$PWD/.cache/huggingface"
export HF_MODULES_CACHE="$PWD/.cache/modules"
python scripts/download.py
python scripts/prepare_training_data.py
python -m pytest -q
~~~

环境创建在 ~/miniconda3/envs/omni-align-engineering。当前训练库固定为 Transformers 5.20.2、PEFT 0.22.0、TRL 1.18.2、Datasets 4.7.0。实际验收环境的完整依赖见 requirements-tested.txt；换 CUDA 平台时先按 PyTorch 官方安装对应构建。

模型由 model-revisions.json 固定提交，下载后从本地加载。已有完整模型时，可将 models/LFM3-Omni-2B 链接到已有目录。

## 实现来源和边界

语言主干的 LoRA 目标层与参数取自 LiquidAI 的 [Omni SFT 示例](https://github.com/Liquid4All/cookbook/blob/3d0cbcb7dc40b690e3e4996c5b78e4d3020f8232/finetuning/notebooks/lfm3_omni_sft_with_transformers.ipynb)：rank=16、alpha=32、dropout=0.05，适配语言主干投影层。adapt_projectors=true 额外适配视觉和音频投影层，是本项目用于融合对齐的配置。

SFT 直接调用 Trainer；GRPO 的优势计算、裁剪目标、KL、优化器和保存由 GRPOTrainer 执行。Omni 的生成返回对象有独立结构，因此 grpo.py 使用 TRL 的 rollout_func 扩展点转换结果，并通过 fused LM head 的 support_ids 保持文本采样和概率计算的词表一致。rollout_func 是实验接口，这组版本已固定，升级后需要重新运行验证。

工程线当前支持图片、音频、视频帧和语音目标的 SFT；GRPO 与适配器推理入口支持文本输入和文本输出。GRPO 媒体输入会明确拒绝。完整模态生成与细粒度跟踪在学习线中进行。

当前入口面向单机单 GPU；多卡、量化训练、长任务和其他基础模型需要各自验证。采用官方库仍需要检查数据掩码、模型兼容性和检查点恢复。

## 文件位置

| 文件 | 职责 |
| --- | --- |
| models/LFM3-Omni-2B/modeling_lfm3_omni.py | 官方多模态融合、损失与生成 |
| models/LFM3-Omni-2B/modeling_lfm3.py | 官方语言主干 |
| models/LFM3-Omni-2B/modeling_lfm3_vl.py | 官方视觉编码器 |
| models/LFM3-Omni-2B/processing_lfm3_omni.py | 官方对话与媒体处理 |
| models/LFM3-Omni-2B/modeling_liquid_codec.py | 官方音频编解码器 |
| src/omni_engineering/common.py | 官方模型加载、PEFT 配置、恢复校验 |
| src/omni_engineering/data.py | JSONL、媒体读取与 assistant 标签掩码 |
| src/omni_engineering/collator.py | 多模态样本组批与补齐 |
| src/omni_engineering/sft.py | Transformers Trainer 入口 |
| src/omni_engineering/grpo.py | TRL GRPOTrainer 与 Omni 接口适配 |
| src/omni_engineering/rewards.py | 任务奖励与执行检查奖励 |
| src/omni_engineering/infer.py | 标准 PEFT 适配器推理 |
| scripts/verify.py | 参数更新、恢复、冻结参考策略及推理检查 |
| configs/ | 训练与执行检查配置 |
| .vscode/launch.json | 使用独立工程环境的 F5 入口 |

~~~mermaid
flowchart TD
    D[JSONL + 媒体] --> P[官方 Processor]
    P --> C[多模态 Collator / prompt 转换]
    C --> M[官方 Omni 模型 + PEFT LoRA]
    M --> S[Transformers Trainer SFT]
    M --> G[TRL GRPOTrainer 文本 GRPO]
    G --> R[Omni rollout + 任务奖励]
    R --> G
    S --> O[官方优化器和检查点]
    G --> O
    O --> A[标准 PEFT adapter]
    A --> I[加载官方基座与适配器推理]
~~~

## 训练

在项目根目录执行，配置中的 max_steps 为整个阶段的计划总步数。

~~~bash
python -m omni_engineering.sft --config configs/sft.json
python -m omni_engineering.sft --config configs/sft_multimodal.json
python -m omni_engineering.grpo --config configs/grpo.json --init outputs/sft/adapter
~~~

JSONL 最后一条 assistant 消息是 SFT 监督目标；前面的消息作为上下文。多模态 content 使用 type=image/audio/video/audio_out 和相对 JSONL 的 path。视频使用预解码 uint8 NPY 帧及 fps；具体样例在 data/multimodal.jsonl。

GRPO 数据以 user 消息结束，answer 提供精确匹配的参考答案。grpo_smoke.json 的长度奖励仅用于检查采样和更新链路，实际任务请修改 rewards.py。

训练输出包括 checkpoint-N、adapter、run-manifest.json 和 result.json。已有检查点时指定 --resume 或新建 --output，避免覆盖。

~~~bash
python -m omni_engineering.sft --config configs/sft.json --resume outputs/sft/checkpoint-1
python -m omni_engineering.grpo --config configs/grpo_smoke.json --resume outputs/grpo-smoke/checkpoint-1
python -m omni_engineering.infer --adapter outputs/sft/adapter --question 'Explain multimodal alignment.'
~~~

--resume 恢复同一阶段的模型、优化器、调度器和 RNG，配置、数据与基座需保持一致。--init 从标准 PEFT 适配器开始一个新阶段；学习线的原生 .pt 检查点不直接用于这个入口。GRPO 参考适配器在初始化时冻结，并随检查点保存，恢复时还原。

## 验证与调试

~~~bash
python scripts/verify.py --device cuda
python scripts/verify.py --device cpu
~~~

验证脚本使用完整模型，先中断并恢复 SFT，再以其适配器启动 GRPO、中断并恢复，检查参考策略保持不变，执行六类样例的多模态 SFT，最后重新加载适配器推理。CPU 模式也加载完整权重，需要足够内存。输出位于 outputs/verification-*，汇总写入 reports/verification-cpu.json 或 verification-cuda.json。

用 VS Code 打开此项目根目录，按 F5 选择训练入口。justMyCode=false 可进入已安装的 Trainer、PEFT 和 TRL。模型自定义源码执行位置在 .cache/modules；修改 models 中的源码后需重新启动 Python 进程。

~~~bash
python -m pdb -m omni_engineering.sft --config configs/sft.json --device cpu --output outputs/debug-sft
python scripts/package.py
~~~

压缩包包含源码、配置、样例和测试，不包含权重、缓存和训练产物。模型许可证以下载的 LICENSE 为准。
