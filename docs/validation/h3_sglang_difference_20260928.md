# H3 与官方推荐 SGLang 路径的差异排查

Regenerate-2K 的本地权重和实现未开放。用户于本次排查中取消该模型运行和接入；没有发起 MiniMax API 请求，没有新增远程客户端。以下仅调查开源 H3-Base。

## 已证实：音频与视频的随机数流不同

HFTrainer 目前保持所对照 Diffusers 管线的行为：同一个 CPU generator 顺序生成视频和音频噪声。官方推荐的 SGLang commit `c11ce7c514c4dc30c2d243c43ecfb79c7a871db5` 则分别创建两个 CPU generator，并分别以相同 seed 初始化。两边即使都传 seed=42，初始视频相同，初始音频也不同。H3 联合去噪，音频输入会改变最终视频。

源码位置：SGLang `stages/model_specific_stages/minimax_h3/stages/latent_preparation.py` 中 `gen_v`、`gen_a`；HFTrainer `hftrainer/pipelines/minimax_h3/pipeline.py` 中目标视频与音频噪声生成。

控制实验保持基座、文本缓存、视频噪声、768×768、124 帧、50 个采样时间点不变，仅通过现有 `audio_latents` 接口注入独立 seed=42 的音频噪声：

```bash
OMP_NUM_THREADS=8 /tmp/hftrainer-validation-venv/bin/python -m tools.validation.infer_h3 \
  --feature data/video_validation_20260928/h3/02.safetensors \
  --output outputs/validation_h3_diagnosis/independent_audio_seed42.mp4 \
  --size 768 --steps 50 --audio-seed 42
```

|与原始权重 SGLang 视频比较|像素 MAE / 255|像素 RMSE / 255|
|---|---:|---:|
|原 HFTrainer|4.78222|17.20390|
|仅改音频随机数流|3.11230|11.45241|

全部 124 帧比较，见 `outputs/validation_h3_diagnosis/comparison.json`。人物发型和动作更接近，但仍有明显非零差异。这些数字描述两个视频之间的差异，不是质量评分，不能证明面部质量通过。

## 后续逐阶段对照

观察副本只在 SGLang 去噪入口及第 0/48 步增加 CPU tensor 保存，不修改计算公式。原源码目录与原始独立参考视频保持不变。运行脚本及追踪结果位于 `outputs/validation_h3_diagnosis/`。默认 HFTrainer 推理行为尚未改变。


追踪复跑的 124 帧与未修改 SGLang 的原视频逐像素相同（max abs=0），见 `sglang_repeat.json`。

- 独立 CPU seed=42 生成的音视频初始噪声，均与实际 SGLang 保存的输入逐元素相等。
- 两个 50 点 sigma 时间表逐元素相等。
- 有效 token 的坐标、视频/音频/文本索引及 token tags 均相等。SGLang 补齐到 64 的整数倍，并用 `[0,21735,21760]` 分离有效序列与 padding；本地直接使用 21735 个有效 token。
- SGLang 自有 Qwen 编码与缓存文本特征相对 RMSE 为 0.00070133。
- 完全相同噪声下，本地文本条件的第一步 video 更新 RMSE 为 2.4269e-5；替换为 SGLang 实际文本特征后降至 1.5781e-5。音频分别为 4.4319e-5、3.1803e-5。因此文本编码数值差异确实影响第一步，但不能解释全部残差。
- 使用相同文本后，残差在第一次 denoiser/scheduler 更新时已经出现，早于 VAE 解码与 MP4 编码；不能把全部残差归于视频压缩。

目前实际对照的运行栈不同：本地 PyTorch 2.8/CUDA 12.8、PyTorch SDPA；SGLang PyTorch 2.11/CUDA 13.0、FA3，并使用 fused QKV、QK norm/RoPE 等实现。具体某个融合算子是否解释全部残差，尚不能仅凭这些比较下结论。SGLang 权重来自原始 FL2VA 文件，本地使用转换后参数；本轮未逐 tensor 重新审核全部权重转换。

## 相同运行环境和注意力后端的进一步隔离

全部使用 SGLang 实际文本与初始音视频噪声，比较第一步更新：

|本地 denoiser 运行方式|video RMSE|audio RMSE|
|---|---:|---:|
|PyTorch 2.8 / SDPA|1.5781e-5|3.1803e-5|
|PyTorch 2.11 / SDPA|1.8699e-5|4.2238e-5|
|PyTorch 2.11 / SGLang FA3|1.6193e-5|3.2179e-5|

后两项直接复用 SGLang 环境；FA3 替换仅存在于参考诊断进程，没有给 HFTrainer 增加 SGLang 依赖。结果表明，单独对齐 PyTorch/CUDA 或注意力后端都没有消除首步残差，不能把全部残差归因于版本或注意力后端。后续若要求数值完全对齐，需要进一步审核投影、refiner、融合算子及权重布局转换。

本地 `checkpoints/MiniMax-H3/transformer` 实际解析到 SGLang 使用的同一个原始 `FL2VA/transformer` 目录；区别发生在加载时的参数布局转换及执行实现，不是用了另一个下载版本的 Transformer 文件。

本轮确认了一项会明显改变成片的采样差异，并定位了额外数值差异出现的阶段；**没有声称完整解释所有残差，也没有通过面部质量验收**。没有修改默认推理算法。保留 `tools/validation/infer_h3.py --audio-seed 42`，用于复现独立音频噪声对照。
