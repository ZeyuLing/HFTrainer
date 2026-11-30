# H3 / LTX-2.5 官方实现质量对齐（2026-09-28）

本报告区分 **实现对齐**、**训练流程跑通**、**模型画质**。逐元素一致证明本地没有引入额外差异，不能保证模型任意提示词不产生面部畸变。Regenerate-2K 已按用户要求取消。

## 独立参照与控制变量

- H3：MiniMax README 推荐的 SGLang，checkout `c11ce7c514c4dc30c2d243c43ecfb79c7a871db5`；公开 FL2VA 原始权重 revision `a9e1d8408c3453c899d151d0aa448082c10b0185`。本地与官方指向同一组权重；官方并非 HFTrainer 的包装。
- LTX：独立 checkout `/tmp/hftrainer-ltx-official`，Lightricks/LTX-2 commit `400fd31054597515f47125691032c04b1c3ee24e`；dev 22B 两阶段，同一组 Gemma4、VAE、upscaler、stage-2 distilled LoRA。
- 不更换种子选片，不使用训练后的 adapter 作为基座；本地文本特征由本地编码器实际生成，未借用官方条件。
- 舞蹈提示词：`A dancer performs a dance routine with music.`，seed 42。
- 人脸近景：`A close-up of a woman speaking calmly to the camera, natural facial expressions, soft daylight, detailed face, steady camera.`，seed 7。
- H3：768×768、124帧、24fps、50 sigma（49次更新）、video/audio shift 12/3、lossless 计算、无加速缓存。
- LTX：768×512、121帧、24fps、30步+3步 refinement，负向词 `blurry, distorted, low quality, artifacts`，不增强提示词、不量化、不使用 duration head。两边相同官方默认 guider。

## 修复

### H3

1. 默认音视频噪声各自从同一 CPU RNG 状态开始；旧实现共用顺序流，音频噪声不同，通过联合注意力影响人脸。显式 `noise_mode="sequential"` 可复现旧行为。
2. 纯 Linear 的 Q/K/V 使用合并 GEMM，对齐官方 fused QKV 的 BF16 舍入。参数名称不变；未合并 LoRA 仍执行各自 forward，不能跳过 adapter。
3. 增加显式 `flash_attention_3` 内核选项，固定 kernel revision `15c17db0bf9ce6599db795fa02a8f27467c92860`。仅依赖 kernels 的注意力内核，不导入 SGLang/Transformers/Diffusers 模型。通用默认 SDPA 保留，不能将其称为与 FA3 逐位相同。

### LTX

1. 修复 Gemma4 tokenizer 的空格 Replace + literal Split 处理和 byte fallback。旧版把带空格的 `▁dancer` 编成另一个 token。真实词表12类文本逐 token 对齐。
2. Gemma attention 改为官方 SDPA 路径，保留 Gemma4 的 `scale=1.0` 和显式 causal/sliding mask。
3. 音频解码局部启用 deterministic cuDNN。官方相同 latent 重复解码原本也不一致；双方启用相同确定性设置后波形完全相同。该设置不改变 diffusion。

## 已取得的证据

输出均在 `outputs/validation_alignment_20260928/`。

| 检查 | 结果 | 证据 |
|---|---|---|
| H3 真实本地 Qwen 文本条件 | 与官方逐元素一致 | `h3_aligned_text.json` |
| H3 首步 refiner + 50 层 + video/audio 更新 | 同输入、同 FA3，全部精确相同 | `h3_layers_fused.json` |
| H3 舞蹈完整生成 | 与官方末步 latent 经相同本地 codec/封装后，全部画面及音轨精确相同 | `h3_common_codec_comparison.json` |
| H3 直接比较不同封装 MP4 | MAE 从4.782降至0.935/255；不能将此差值直接归因 denoiser | `h3_media_comparison.json`；旧值见 `outputs/validation_h3_diagnosis/comparison.json` |
| LTX 舞蹈 | 条件、两阶段 video/audio latent 全部相同；121帧像素完全相同 | `ltx_aligned_comparison.json`, `ltx_media_comparison.json` |
| LTX 人脸近景 | 条件、两阶段 latent、原始音频、121帧画面和最终 AAC 音轨全部精确相同 | `ltx_face_comparison.json`, `ltx_face_media_comparison.json` |
| 回归 | 154 passed（训练反传、LoRA、checkpoint、推理、依赖隔离等） | `regression_final.log` |

H3 人脸近景的完整本地一键运行也已完成，末步 video/audio latent 与独立官方逐元素相同（`h3_face_latent_comparison.json`）。该入口从原始提示词编码，不依赖外部缓存。

H3 codec 尚非逐位一致：在相同官方末步 latent 上，独立原始权重官方 VAE 与本地 VAE 的归一化视频 RMSE 为 0.000630，原始音频 RMSE 为 0.0000779（`h3_sglang_codecs.json`）。未把这些差值隐藏为零。视频 QKV 和音频归约布局消融均未改善，已回退；没有保留无效修改。直接比较官方/本地近景 MP4 的像素 MAE 为1.678/255，还包含舍入、x264和AAC封装差异（`h3_face_media_comparison.json`）。因此 H3 的结论是去噪精确对齐、解码有小数值差异，不是整份 MP4 字节相同。

LTX 已从新缓存完成2步训练、恢复到第3步、每步验证、checkpoint保存及新adapter完整推理；见 `ltx_training_revalidated/status.json`。H3也已用官方对齐的本地文本条件完成2→3步训练恢复及留出集验证；新adapter的完整768×768、124帧、50 sigma推理也已通过（`h3_adapter_revalidated.json`），无非有限值，成功导出音视频。

## 执行环境与复现

LTX 对齐使用 `/tmp/hftrainer-validation-venv/bin/python`，PyTorch 2.8.0+cu128，官方 Transformers `a08ace4bbd97e721c98751deec37d87b026acadc`。本地运行不导入 Transformers。

H3 FA3 对齐使用 PyTorch 2.11.0+cu130（`/usr/bin/python3` + `/tmp/h3-official-site` 依赖）。当前 pinned kernel 提供 torch2.10/2.11 构建，不支持原来的 torch2.8 环境。安装额外内核依赖：`pip install -e '.[minimax-h3,minimax-h3-fa3]'`，选择与本机 CUDA 匹配的 PyTorch。官方对齐配置：`configs/minimax_h3/infer_h3_official_aligned.py`；可移植 SDPA 配置仍为 `infer_h3_base_fl2va.py`。

一条生成命令执行真实本地文本→本地 H3 完整生成（分阶段释放32B文本编码器，适配单H200）：

```bash
export OMP_NUM_THREADS=8
export PYTHONPATH=/efs/zeyuling/HFTrainer:/tmp/h3-official-site:/tmp/hftrainer-validation-venv/lib/python3.12/site-packages
/usr/bin/python3 tools/validation/infer_h3.py --output outputs/validation_alignment_20260928/h3_oneclick.mp4 --attention-backend flash_attention_3 --prompt "A dancer performs a dance routine with music." --seed 42
```

LTX 本地完整对照入口：

```bash
OMP_NUM_THREADS=8 /tmp/hftrainer-validation-venv/bin/python tests/reference/run_ltx_alignment.py --backend local --output-dir outputs/validation_alignment_20260928/ltx_local_dance_aligned
```

独立官方 LTX 使用相同脚本 `--backend official`，额外设置：
`PYTHONPATH=/tmp/hftrainer-ltx-official/packages/ltx-core/src:/tmp/hftrainer-ltx-official/packages/ltx-pipelines/src`。

## 数据和训练结论边界

原始验证数据来自本机真实视频 `/efs/nicorhli/data/dataset/dance/video/`：训练 Ballet427、Popular-Jazz110；留出 Classic-dunhuang8。每段取前6秒，256平方、24fps、保留立体声音轨；caption 为统一舞蹈描述。H3缓存使用128×128、124帧；LTX缓存使用256×256、49帧。这是微型功能验证集，不是充分的质量训练集。

旧 LTX 条件缓存与三步 adapter 使用错误分词生成，不应继续作为正确微调的依据。本轮已在 `data/video_validation_aligned_20260928/ltx` 重新生成缓存并重新训练；旧产物保留作问题追溯。H3新缓存复用已验证codec特征，但将所有prompt替换为本地FA3编码并验证与官方一致的特征，来源记录在 `data/video_validation_aligned_20260928/h3/provenance.json`。三步 LoRA 和恢复测试只能证明训练链路，不证明收敛或优于基座。

H3 官方 VAE 对照使用的是 SGLang 的原生 VAE 类和官方原始权重，非仅 Diffusers 对照；audio VAE 的1087个权重与本地转换权重逐项相同。音频 SnakeBeta 的官方 JIT/eager 算子消融可解释部分微小舍入误差，但没有完全消除，因此未增加该生产改动。

本机 LTX 完整训练验证复现命令（新输出目录，主动重建缓存）：

```bash
OMP_NUM_THREADS=8 /tmp/hftrainer-validation-venv/bin/python tools/validation/run_video_models.py --models ltx --data data/video_validation_aligned_20260928 --output outputs/validation_ltx_fresh
```

训练验证脚本仍明确标注 `visual_quality=NOT_ACCEPTED`：三步adapter的流程执行结果与基座实现对齐结果是不同证据。

## 可直接审阅的原始样片

- [H3 官方近景](/efs/zeyuling/HFTrainer/outputs/validation_alignment_20260928/h3_official_face/generated.mp4) / [H3 本地近景](/efs/zeyuling/HFTrainer/outputs/validation_alignment_20260928/h3_local_face/generated.mp4)
- [LTX 官方近景](/efs/zeyuling/HFTrainer/outputs/validation_alignment_20260928/ltx_official_face/generated.mp4) / [LTX 本地近景](/efs/zeyuling/HFTrainer/outputs/validation_alignment_20260928/ltx_local_face/generated.mp4)
- [H3 本地舞蹈基座](/efs/zeyuling/HFTrainer/outputs/validation_alignment_20260928/h3_local_aligned.mp4) / [LTX 本地舞蹈基座](/efs/zeyuling/HFTrainer/outputs/validation_alignment_20260928/ltx_local_dance_aligned/generated.mp4)

## 用户样片验收与模型卡更新

用户随后确认所展示的两个基座近景样片肉眼质量没有问题；该反馈仅覆盖展示样片。模型卡已同步实测状态、一键入口、依赖边界及20步demo loss，见[中文H3](../zh-cn/models/minimax_h3.md)、[中文LTX](../zh-cn/models/ltx_video_2_5.md)及[曲线来源](model_card_demo/README.md)。
