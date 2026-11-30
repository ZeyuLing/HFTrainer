# 2026-09-28 本机音视频训练验证

> 验收更正：用户指出 H3 样例存在明显质量问题，生成质量未通过。此前结果仅代表部分执行链路验证；当时两个模型的一键训练/测试尚未完成端到端验收。后续已修复并跑通执行步骤，但 H3 面部质量仍未通过；最新状态见 [复核报告](video_followup_20260928.md)。

## 环境和数据

- 仓库：`/efs/zeyuling/HFTrainer`；单张 NVIDIA H200 143771 MiB。
- 独立 Python 环境：`/tmp/hftrainer-validation-venv`（没有覆盖系统的 PyTorch）。PyTorch 2.8.0+cu128、torchvision 0.23.0、torchaudio 2.8.0、Accelerate 1.15.0、MMEngine 0.10.7。
- 原视频目录：`/efs/nicorhli/data/dataset/dance/video`。
- 训练：`Ballet427.mp4`、`Popular-Jazz110.mp4`；留出验证：`Classic-dunhuang8.mp4`。都含原始真实音轨。
- 各取前 6 秒、256×256、24 FPS、32 kHz stereo，写入 `data/video_validation_20260928`。caption 是人工统一的简单动作描述，不是数据集原生标注。
- 本次为真实数据/完整权重的工程冒烟验证，数据量和训练步数不足以评估收敛、泛化、FVD 或音画质量。

## MiniMax H3：已验证的链路

使用本地完整 33B Transformer 和 Qwen3-VL-32B，原始权重目录：
`/efs/nicorhli/project/video/MiniMax-H3/models/MiniMax-H3/FL2VA`。
`checkpoints/MiniMax-H3` 链接其 Transformer、text encoder、processor/tokenizer；视频/音频 VAE 和 scheduler 从官方固定 revision
`42ed227ee7df40d41602854ae760620d6eb651fe` 下载。原始 Transformer 通过仓库已有转换器严格加载；没有部分加载或随机替代权重。

1. 分组件加载完整 VAE/条件器，缓存三段真实视频。每段视频 latent `[24,37,8,8]`，音频 `[2,32,207]`，文本 `[9,5120]`，均为有限值。
2. 正常 `tools/train.py` + `AccelerateRunner` 完成两步 rank-2 LoRA 更新和留出验证。
3. 从 `checkpoint-iter_2` 完整恢复 optimizer/RNG/step 后继续第 3 步。第 3 步 train loss=1.6407，val loss=0.9155（video=0.5523、audio=0.3632）。每次采样噪声/时间不同，不应直接用这几次数值判断下降趋势。
4. 416 个 adapter 张量、5,218,304 个参数在恢复后的第 3 步全部发生变化，全部有限。单个完整恢复 checkpoint 约 31 MiB，其中模型文件只含 adapter。
5. 回载并合并第 3 步 adapter，调用仓库 pipeline、解码双模态、封装 MP4。128×128/8 步样例输出 124 帧、24 FPS 视频和 165600 样本的 32 kHz 双声道音频，耗时 17.46 秒（含加载）、峰值分配 77.79 GB。该低分辨率画面为色块，不适合作为生成质量检查参数。

6. 补跑标准短边：768×768、50 步、124 帧、24 FPS，生成可辨识且姿态变化的舞者视频 `h3_generated_768.mp4`，耗时 216.11 秒（含加载），峰值分配 81.39 GB。已检查抽帧和媒体流；这不是正式生成质量 benchmark。

日志、模型和媒体位于 `outputs/validation_20260928/`，主训练目录是 `h3_train_verified/`；此前 `h3_train/` 是发现问题时中断的调试运行，不可用于恢复。

## 修复

- runner 在构建公共 hooks 时主动注册它们，修复 focused task imports 下 `CheckpointHook` 未注册。
- H3 两类 packed layout 接受 GPU token tags，修复训练时 CPU/CUDA 混用。
- 普通单卡/DDP、全部训练模块为 LoRA 时，通过 Accelerate 公共保存/加载 hooks 省略冻结 base model；用 `model.pt` 严格恢复 adapter，用 Accelerate 恢复 optimizer/scheduler/RNG。完整模型训练和分片后端沿用原路径。旧 checkpoint 按 metadata 兼容处理。本次只实测单卡；DDP/FSDP 未实测。

## 复现 H3

从仓库根目录执行；环境中应安装 pyproject 对应支持库以及兼容的 CUDA PyTorch。

```bash
PY=/tmp/hftrainer-validation-venv/bin/python
export OMP_NUM_THREADS=8
export MINIMAX_H3_ROOT="$PWD/checkpoints/MiniMax-H3"
$PY -m tools.validation.prepare_video_subset
$PY -m tools.validation.preprocess_h3 --model-root "$MINIMAX_H3_ROOT" \
  --manifest data/video_validation_20260928/all.jsonl \
  --output data/video_validation_20260928/h3
export MINIMAX_H3_CACHE_MANIFEST="$PWD/data/video_validation_20260928/h3/train.jsonl"
# 用新目录复现，不要覆盖已验证的 checkpoint。
export HFTRAINER_WORK_DIR="$PWD/outputs/h3_reproduction"
$PY tools/train.py configs/minimax_h3/validate_h3_local.py
$PY tools/train.py configs/minimax_h3/validate_h3_local.py \
  --auto-resume --cfg-options train_cfg.max_iters=3
$PY -m tools.validation.infer_h3 \
  --checkpoint "$HFTRAINER_WORK_DIR/checkpoint-iter_3" \
  --feature data/video_validation_20260928/h3/02.safetensors \
  --output outputs/h3_reproduction/generated.mp4 --size 768 --steps 50
```

## LTX-2.5：初次运行受阻（历史记录）

更新：用户随后提供授权，真实权重预处理、训练和恢复已完成。以下 401 是授权前历史状态；当前证据见 [复核报告](video_followup_20260928.md)。

共享盘定向搜索未找到 LTX-2.5 权重；官方仓库 `Lightricks/LTX-2.5` revision
`5e6e71018ee1756ed329b697a7b4aedc934dfce9` 为 gated，实际权重请求返回 HTTP 401，本机没有已配置的 HF token。
正常训练入口已实跑 preflight，并正确在缺失 dev Transformer 时失败。
因此**没有完成 LTX-2.5 22B 的真实视频预处理、训练和生成测评**。

已验证本地配置/预处理参数/推理/训练/恢复接口；额外 CUDA 测试运行本地真实 LTX Transformer 数学实现、联合 A/V loss、两步 LoRA 更新及回载后 eval。
后者是显式初始化的 tiny 随机模型和合成 tensor，只证明 CUDA 数学链路，不替代 22B 权重实测，也没有拿 H3 特征冒充 LTX 特征。

已准备 `configs/ltx_video/validate_ltx_2_5_local.py`。提供授权可读的完整权重目录后继续：

```bash
PY=/tmp/hftrainer-validation-venv/bin/python
export LTX25_CHECKPOINT_ROOT=/path/to/authorized/LTX-2.5
export LTX25_PREPROCESSED_DATA="$PWD/data/video_validation_20260928/ltx"
export HFTRAINER_WORK_DIR="$PWD/outputs/ltx_reproduction"
$PY tools/preprocess_ltx_video.py data/video_validation_20260928/train.jsonl \
  --resolution-buckets 256x256x49 \
  --model-path "$LTX25_CHECKPOINT_ROOT/diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors" \
  --text-encoder-path "$LTX25_CHECKPOINT_ROOT/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors" \
  --video-vae-path "$LTX25_CHECKPOINT_ROOT/vae/ltx-2.5-video-vae-bf16.safetensors" \
  --audio-vae-path "$LTX25_CHECKPOINT_ROOT/vae/ltx-2.5-audio-vae-bf16.safetensors" \
  --output-dir "$LTX25_PREPROCESSED_DATA"
$PY tools/train.py configs/ltx_video/validate_ltx_2_5_local.py
```

以上 LTX 命令是待执行步骤，不是成功运行记录。请在本机配置授权，勿在聊天中粘贴访问 token。

## 回归测试

`OMP_NUM_THREADS=4 /tmp/hftrainer-validation-venv/bin/python -m pytest tests -q`：220 passed、7 skipped，38.27 秒。跳过项是既有的其他任务大型权重/数据冒烟测试；H3 本次实际运行证据由独立日志记录。日志：`outputs/validation_20260928/logs/tests_final.log`。
