# Motion Studio VLM Agent SFT

实验入口为 `experiments/studio_vlm/train_studio_vlm.py`，需要在实验环境单独安装 Transformers。HFTrainer 提供语言层 LoRA，兄弟目录 MotionAI 提供原始 Responses 格式、实时撤回检查、图像处理和助手目标掩码。运行环境需要 HFTrainer、MotionAI 及发布回执记录的 Transformers 版本。当前样本的处理器版本为 4.57.3。正式权重和处理器应来自同一模型修订。此入口支持单进程、每个优化步一条轨迹。

从 HFTrainer 根目录运行。audit 也会实际分词、解码视觉输入并统计监督长度。输出目录须是新目录。

```bash
export GAME_AGENT_DATAGEN_ROOT=/path/to/studio-datagen
processor=/path/to/qwen3-vl-processor
python experiments/studio_vlm/train_studio_vlm.py audit --datasets "$GAME_AGENT_DATAGEN_ROOT/datasets" --processor "$processor" --output work_dirs/studio-audit
python experiments/studio_vlm/train_studio_vlm.py train --datasets "$GAME_AGENT_DATAGEN_ROOT/datasets" --processor "$processor" --checkpoint "$QWEN3_VL_2B_CHECKPOINT" --mode lora --epochs 1 --output work_dirs/studio-lora
```

## 样本与监督

以会话保存用户意图、交互和来源，以每次可验证的助手决策作为监督单位。当前发布格式提供一个阶段内完整的历史上下文，加最后一次助手回复。图像、历史工具调用及回执作为输入，损失只计算目标回复。一个通过的步骤仅授权使用这个目标。每轮重新发现正式发布版本，核对撤回、拆分、内容和产物哈希，跨版本去重。

扩充数据时应分别收集以下三类目标。

- 规划与跳步。输入初始动作、检查视角和用户意图，标注应执行与应跳过的阶段。保留“已握稳”“刚性机甲”等正确跳步，以及相同角色下确实需要修改的对照。
- 工具与编辑。把轨迹切在真实助手调用前，输入只到当时可见的工具结果，以已验证可回放的下一次调用为目标。最终产物通过验收只能证明交付质量，逐个调用还应核对参数、回执及中间结果。当前发布器尚未提供这种逐调用监督。
- 跨步骤修订。对于“查看动作→指出问题→修改→采用”，在每个有效决策处分叉取前缀。保留先前要求、选中的版本和本步实际使用的视觉证据。回退、放弃和下载用于候选筛选，明确的同输入偏好对单独构建。短窗口和完整轨迹保留相同的来源记录。

## 长度、参数与评估

按处理器展开图像后的总 token 数设运行预算。现有 D06 有 101405 个上下文 token 和 107 个目标 token，使用 131072 的运行上限。超限整条跳过并记录原因。后续新建 8K、32K、128K 前缀版本，用相同任务和视觉证据比较，分别报告覆盖率、监督 token 数、显存和回放成功率。每个精简版本重新验收，保留工具调用与结果的配对，禁止加入当时未知的后续反馈。长度分桶是实验设置，当前没有最优长度测量结果。

以预训练 Qwen3-VL-2B 为基线，先用语言自注意力 Q/K/V/O 的 LoRA，rank 16、alpha 32、学习率 1e-4，冻结视觉编码器。当前单个样本只用于验证优化链路。积累多个角色、阶段、成功和正确跳步样本后，先跑一轮，按每类有效决策数控制采样并监测长轨迹占比。需要对照时在同一数据上用 --mode full --lr 1e-5，保持相同训练 token 预算与评测任务。加载低秩权重时，在同修订基座的 model.language_model 上用 apply_lora 建立相同配置，然后用 set_lora_state_dict 加载 adapter.pt 中的 state_dict。

Studio 会话全部进入训练候选池，训练读取器使用通过准入的样本。评测集由用户另行准备。比较原始基座、LoRA 和全量模型，分别统计该改却跳过、无需修改却执行的比例、工具调用可执行率、宿主验收率、盲审前后偏好和运行成本。用完整 Studio 作业验证规划、实际启动、最终 FBX/BLEND 和握持或次级骨骼回读。只在独立评测作业的成功率提升且过度编辑没有增加时推广。D06 已经进入训练，不得作为独立泛化评测。当前单样本不能估计收益。

方案参考 [Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923) 和 [LoRA](https://arxiv.org/abs/2106.09685)。具体长度、学习率和评测选择是本项目的试验起点。

## 完整步骤轨迹的多轮 SFT

`experiments/studio_vlm/train_studio_full_steps.py` 在四卡上按层放置 Qwen3.8-27B，以显式传入的每个 `--dataset` 训练一次，使用相同的 AdamW 状态连续更新。该入口用于用户授权的低质量实验数据，逐项复核发布文件及当前排除原因。每条输入保留步骤归档中的图像与完整消息。标签覆盖已配对工具调用的名字、参数及最终答复，跳过已识别的失败调用。监督位置与视觉处理器展开后的 token ID 逐项对齐。

传入本机模型目录 `--checkpoint`、四条记录各自的 `--dataset` 和新目录 `--output`。本配置只训练最后一个全注意力层的 Q/K/V/O LoRA，rank 16，alpha 32，学习率 1e-4。每次更新后写出 `step-N.pt` 与累积的 `receipt.json`。加载时从检查点的 base 创建原模型，在 `model.language_model.layers[layer].self_attn` 上按记录的参数调用 `apply_lora`，再以 `set_lora_state_dict` 恢复权重。一个样本对应一个 Studio 步骤的轨迹，业务评估需要独立的完整作业回放。
