# H3 / LTX-2.5 实测复核（2026-09-28）

**视觉验收未通过。** 用户指出 H3 视频面部明显畸变；此前的执行冒烟不应称为生成质量验证通过。本文将执行链路、参考实现对照、视觉质量分别记录。两条视频、三步更新不构成收敛训练或模型质量测评。

## 数据及训练范围

源目录 `/efs/nicorhli/data/dataset/dance/video/`：

|用途|原文件|处理|
|---|---|---|
|训练|`Ballet427.mp4`|前 6 秒，256×256 居中裁切，24 fps，原音轨转为 32 kHz 双声道|
|训练|`Popular-Jazz110.mp4`|同上|
|H3 留出验证|`Classic-dunhuang8.mp4`|同上|

清单位于 `data/video_validation_20260928/`。文字统一为人工填写的 `A dancer performs a dance routine with music.`，不是数据原生精确描述。H3 缓存使用 128×128、124 帧；LTX 使用 256×256、49 帧。H3 生成检查使用 768×768、124 帧、50 个采样时间点。低分辨率训练仅用于验证执行，不用于证明人脸质量。

两个模型都加载完整预训练参数，只更新 rank=2 的 LoRA；不是全参数微调。LTX 的在线 validation 是固定提示词生成检查，没有把它当作留出集定量指标。

## 修复与运行证据

H3 修复包括 focused imports 下 hook 注册、CUDA token tags 构建 layout、LoRA checkpoint 省略重复冻结权重并恢复 optimizer/scheduler/RNG。此前实测记录见 `local_video_20260928.md`。

独立 LTX 推理还发现公共入口未禁用 autograd：默认调用在第一步采样就耗尽 139.8 GiB 显存。现为公共推理和延迟视频解码都启用 inference mode，并增加回归测试检查调用后用户的梯度上下文恢复正常。首次失败日志保留在统一入口目录 `ltx_infer.log`，没有将失败记为通过。

本次授权下载了 LTX-2.5 官方权重，revision 为 `5e6e71018ee1756ed329b697a7b4aedc934dfce9`。认证使用机器的 Hugging Face 凭据存储，不将 token 写入代码或日志。真实预处理暴露并修复了三处 Gemma 初始化问题：

- meta 初始化上下文中，tokenizer 字节资产必须实际加载到 CPU。
- `rope_parameters` 保持字典结构，避免误转为 config 对象。
- 权重载入后，重建不在 state dict 中的 RoPE 频率缓冲区。

`outputs/validation_followup/logs/ltx_preprocess.log` 记录完整音视频及文本缓存成功。`ltx_train.log` 记录两步训练完成，最终显示 loss 1.0980，峰值 GPU 内存 45.12 GB；`ltx_resume.log` 记录从第 2 步恢复到第 3 步，恢复了 optimizer、scheduler 和 RNG。第 2→3 步有 2296/2304 个 adapter tensors 发生变化，所有权重有限；8 个未变化 tensor 不据此判定失败。见 `ltx_resume_weights.json`。

## H3 面部畸变排查

相同提示词、seed=42、768×768、50 个采样时间点，对原始基座和三步 LoRA 分别生成：

- `outputs/validation_followup/h3_base_seed42.mp4`
- `outputs/validation_20260928/h3_generated_768.mp4`
- `outputs/validation_followup/h3_face_comparison.png`

两者都有相似面部问题。解码后整段像素 MAE 为 2.2538/255；该数值只描述差异，不是视觉质量指标。不能把问题简单归因于 LoRA，也不能因此排除本地推理实现。

参考对照使用 Diffusers commit `c1bf18c92c6285334adcaac7e75ef8946a227f49` 和 Transformers commit `a08ace4bbd97e721c98751deec37d87b026acadc`，脚本放在 `tests/reference/`，不进入仓库模型运行路径：

- 完整预训练 denoiser 在三个噪声时间点的音频/视频输出与参考逐元素相等，见 `h3_reference_parity.json`。双方共享本地转换后参数，因此不独立证明原始权重转换正确。
- 官方 Qwen 从原权重独立运行 CPU 文本编码，与本地 GPU 缓存的相对 RMSE 为 0.00072014，见 `h3_conditioner_reference.json`。CPU/GPU 数值差异仍存在。

- 真实留出样本的 video/audio latent 解码与官方 VAE 输出逐元素一致，见 `h3_codec_reference.json`；视频测试尺寸为 128×128。

- 参考管线完整执行布局、50 个采样时间点和双模态解码：768×768、124 帧，解码后与本地基座视频像素完全一致（MAE/RMSE/max abs 均为 0）。见 `h3_pipeline_reference_comparison.json`、`h3_reference_seed42.mp4`、`h3_local_reference_faces.png`。该实验复用相同转换后 Transformer 参数及文本缓存，未独立验证原始 Transformer 权重转换。

参考生成同样复现面部问题；没有把“与参考一致”冒充“生成质量通过”。以上均不替代人脸视觉验收。

## 一键入口

在已经准备好权重、CUDA 环境和可达源视频的当前机器上运行：

```bash
cd /efs/zeyuling/HFTrainer
/tmp/hftrainer-validation-venv/bin/python tools/validation/run_video_models.py \
  --models all --output outputs/video_validation_new
```

该入口准备数据、分别预处理、两步训练、恢复到第三步，并进行独立生成。输出目录必须是新目录，避免覆盖既有结果。可用 `--models h3` / `--models ltx` 选择单模型。已经准备好的缓存可显式使用 `--reuse-features`；本次统一入口实跑采用此选项，预处理则已在之前的独立实跑中完成。

`status.json` 分别记录 execution 和 visual_quality。命令成功只能说明所列执行步骤成功，视觉状态不会自动变为通过。该入口不安装依赖、不自动获取 gated 授权，也不代表干净机器无需准备即可使用。

失败后可用相同参数追加 `--resume`，显式复用已成功的阶段，重新执行失败/待执行阶段；原失败日志和退出码保留在历史记录中。修改已成功阶段的代码、权重或数据后应使用新输出目录重测，不应靠 resume 跳过该阶段。

统一入口运行记录位于 `outputs/validation_oneclick_20260928/`。首次运行的 LTX 独立推理因 autograd OOM 失败；修复后以相同参数追加 `--resume`，复用成功阶段并重跑失败阶段，最终七个阶段的最新退出码全部为 0。`status.json` 为 `execution=PASSED`、`visual_quality=NOT_ACCEPTED`，原失败退出码和日志保留。汇总在 `outputs/validation_followup/summary.json`。

## 回归检查

`outputs/validation_followup/logs/regression_final.log`：224 passed、7 skipped，44.38 秒。依赖边界测试确认本地模型运行路径不导入外部模型实现；参考脚本单独放在 `tests/reference/`。

## LTX 独立生成复测

修复推理梯度上下文后，以相同参数完成 dev 两阶段推理：512×768、49 帧、24 fps、第一阶段 30 步、seed=42，加载第 3 步用户 LoRA 和官方蒸馏 LoRA。独立复测产物为 `outputs/validation_followup/ltx_adapter_fixed.mp4`；日志 `ltx_infer_fixed.log`，媒体检查 `ltx_media_check.json`。原先 OOM 不是通过缩小分辨率或减步数绕过。此样例有可辨识人物、动作和音轨，但未据单样本宣称正式视觉质量通过。

## 后续：独立官方推荐路径复现

此前未跑 MiniMax 官方仓库推荐的原始权重推理路径，因此不能用共享转换权重的 Diffusers 对照替代它。本次随后实际执行官方 README 指向的 SGLang 本地 H3-Base 路径：直接读取原始 FL2VA 权重、从原始提示词重新编码、无 HFTrainer 转换/缓存/LoRA。单 H200，文本编码器 CPU layerwise offload，768×768、124 帧、seed=42、50 个采样时间点、lossless。

运行成功，但结果与 HFTrainer 不完全一致；动作和面部细节有差异。不同运行时、attention 后端及封装编码等因素尚未逐项隔离，不能据此认定某个环节是差异根因，也不能宣称视觉质量通过或达到官方模型质量上限。

原始视频、脸部对照、运行命令、配置、源码版本及日志均在 `outputs/validation_official_h3/`。这次仅验证官方推荐的本地 Base 路径，不包含托管 Context-IR / Regenerate-2K API，也不是官方 4×H200 性能基准拓扑。
