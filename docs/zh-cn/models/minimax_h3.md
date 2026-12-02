# MiniMax-H3

The canonical model card is maintained in English.

[Read the model card](../../en/models/minimax_h3.md).

## 视频演示

### 基础模型 · 说话人像

基础模型根据文本生成说话人像和立体声音轨，seed 为 42。

<video controls playsinline preload="metadata" width="640" src="https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@12cd06dada8400613f81efe1a729e7c53c1d4f59/docs/en/models/evidence/public_data/minimax_h3_demo.mp4"></video>

[打开 MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@12cd06dada8400613f81efe1a729e7c53c1d4f59/docs/en/models/evidence/public_data/minimax_h3_demo.mp4)

[在 Hugging Face 模型卡中播放](https://huggingface.co/ZeyuLing/HFTrainer-MiniMax-H3-Base-FL2VA#demos)

### 书店访谈

文字生成音视频。随机种子 137。 书店里的老人笑着说：“That was my favorite summer.”

<video controls playsinline preload="metadata" width="640" src="https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@ba7bc7c27324cd051a4f30e8ddc58f4c095a0f47/docs/en/models/evidence/public_data/minimax_h3/storyteller.mp4"></video>

[打开 MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@ba7bc7c27324cd051a4f30e8ddc58f4c095a0f47/docs/en/models/evidence/public_data/minimax_h3/storyteller.mp4)

### 浓缩咖啡萃取

文字生成音视频。随机种子 206。 镜头固定在咖啡机出水口，两股咖啡流注入杯中。

<video controls playsinline preload="metadata" width="640" src="https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@ba7bc7c27324cd051a4f30e8ddc58f4c095a0f47/docs/en/models/evidence/public_data/minimax_h3/espresso.mp4"></video>

[打开 MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@ba7bc7c27324cd051a4f30e8ddc58f4c095a0f47/docs/en/models/evidence/public_data/minimax_h3/espresso.mp4)

### 电台主播

文字生成音视频。随机种子 511。 主播对着麦克风说：“Good evening and welcome back.”

<video controls playsinline preload="metadata" width="640" src="https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@4c413329a2bcb35384cfab4ce39325b521683a87/docs/en/models/evidence/public_data/minimax_h3/radio.mp4"></video>

[打开 MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@4c413329a2bcb35384cfab4ce39325b521683a87/docs/en/models/evidence/public_data/minimax_h3/radio.mp4)

### 单张人像续拍

首帧生成音视频。输入取自原版说话人像的第 0.3 秒。随机种子 308。 人物在续拍片段中说：“It is lovely to see you.”

<video controls playsinline preload="metadata" width="640" src="https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@4c413329a2bcb35384cfab4ce39325b521683a87/docs/en/models/evidence/public_data/minimax_h3/first-frame.mp4"></video>

[打开 MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@4c413329a2bcb35384cfab4ce39325b521683a87/docs/en/models/evidence/public_data/minimax_h3/first-frame.mp4)

## Ref2VA 四步 Turbo 和姿态控制

`configs/minimax_h3/infer_h3_ref2va_turbo.py` 支持一段 24 fps 静音白模视频作为动作参考。用
`--reference-video` 指定白模，另加 `--pose-video` 即可启用 Fun ControlNet Union 2.0。
`--pose-strength` 默认为 1。两条路径都使用同一份四步 Turbo LoRA，输出静音 MP4。
权重版本、目录结构和完整命令见[推理说明](../../en/models/minimax_h3_reference.md#four-step-ref2va-turbo-with-optional-pose-control)。

在单张 H20 上用同一段街舞白模和提示词运行（960 × 544、24 fps、192 帧、seed 42），纯 Turbo 和 Turbo + Pose 的最终视频 latent 均与 ComfyUI 逐元素一致，全部未压缩 FP32 RGB 帧的 SHA-256 也分别一致。[MP4 对比指标](../../en/models/minimax_h3.md#ref2va-four-step-turbo-inference)。
