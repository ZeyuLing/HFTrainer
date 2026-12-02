# MiniMax-H3

The canonical model card is maintained in English.

[Read the model card](../../en/models/minimax_h3.md).


## Ref2VA 四步 Turbo 和姿态控制

`configs/minimax_h3/infer_h3_ref2va_turbo.py` 支持一段 24 fps 静音白模视频作为动作参考。用
`--reference-video` 指定白模，另加 `--pose-video` 即可启用 Fun ControlNet Union 2.0。
`--pose-strength` 默认为 1。两条路径都使用同一份四步 Turbo LoRA，输出静音 MP4。
权重版本、目录结构和完整命令见[推理说明](../../en/models/minimax_h3_reference.md#four-step-ref2va-turbo-with-optional-pose-control)。

在单张 H20 上用同一段街舞白模和提示词运行（960 × 544、24 fps、192 帧、seed 42），纯 Turbo 和 Turbo + Pose 的最终视频 latent 均与 ComfyUI 逐元素一致，全部未压缩 FP32 RGB 帧的 SHA-256 也分别一致。[MP4 对比指标](../../en/models/minimax_h3.md#ref2va-four-step-turbo-inference)。

## 视频演示

[在 Hugging Face 模型卡中播放全部示例](https://huggingface.co/ZeyuLing/HFTrainer-MiniMax-H3-Base-FL2VA#demos)

以下四段静音视频均由 HFTrainer 从白模动作参考生成，使用单张 H20、四步 Ref2VA Turbo LoRA、24 fps 和 seed 42。后三段使用强度为 1 的 Pose ControlNet。 [权重和运行命令](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/en/models/minimax_h3_reference.md#four-step-ref2va-turbo-with-optional-pose-control).

### 街头节庆舞者

两侧使用同一段白模和提示词。左侧为四步 Turbo，右侧加入 Pose ControlNet。

<video controls playsinline preload="metadata" width="640" src="https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@12cd06dada8400613f81efe1a729e7c53c1d4f59/docs/en/models/evidence/public_data/minimax_h3/street.mp4"></video>

[打开 MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@12cd06dada8400613f81efe1a729e7c53c1d4f59/docs/en/models/evidence/public_data/minimax_h3/street.mp4)

### 峡谷里的运动员

黄衣运动员在风格化游戏场景的峡谷石道上完成连续动作。

<video controls playsinline preload="metadata" width="640" src="https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@12cd06dada8400613f81efe1a729e7c53c1d4f59/docs/en/models/evidence/public_data/minimax_h3/combo.mp4"></video>

[打开 MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@12cd06dada8400613f81efe1a729e7c53c1d4f59/docs/en/models/evidence/public_data/minimax_h3/combo.mp4)

### 天台跑者

橙衣跑者在热带小镇的天台上起跳。

<video controls playsinline preload="metadata" width="640" src="https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@12cd06dada8400613f81efe1a729e7c53c1d4f59/docs/en/models/evidence/public_data/minimax_h3/jump.mp4"></video>

[打开 MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@12cd06dada8400613f81efe1a729e7c53c1d4f59/docs/en/models/evidence/public_data/minimax_h3/jump.mp4)

### 车库保洁员

固定监控视角下，身穿蓝色工作服的保洁员在地下车库转身。

<video controls playsinline preload="metadata" width="640" src="https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@12cd06dada8400613f81efe1a729e7c53c1d4f59/docs/en/models/evidence/public_data/minimax_h3/turn.mp4"></video>

[打开 MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@12cd06dada8400613f81efe1a729e7c53c1d4f59/docs/en/models/evidence/public_data/minimax_h3/turn.mp4)

### 基础模型 · 说话人像

基础模型根据文本生成说话人像和立体声音轨，seed 为 42。

<video controls playsinline preload="metadata" width="640" src="https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@12cd06dada8400613f81efe1a729e7c53c1d4f59/docs/en/models/evidence/public_data/minimax_h3_demo.mp4"></video>

[打开 MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@12cd06dada8400613f81efe1a729e7c53c1d4f59/docs/en/models/evidence/public_data/minimax_h3_demo.mp4)
