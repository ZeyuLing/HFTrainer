# MiniMax-H3

The canonical model card is maintained in English.

[Read the model card](../../en/models/minimax_h3.md).


## Ref2VA 四步 Turbo 和姿态控制

`configs/minimax_h3/infer_h3_ref2va_turbo.py` 支持一段 24 fps 静音白模视频作为动作参考。用
`--reference-video` 指定白模，另加 `--pose-video` 即可启用 Fun ControlNet Union 2.0。
`--pose-strength` 默认为 1。两条路径都使用同一份四步 Turbo LoRA，输出静音 MP4。
权重版本、目录结构和完整命令见[推理说明](../../en/models/minimax_h3_reference.md#four-step-ref2va-turbo-with-optional-pose-control)。

在单张 H20 上用同一段街舞白模和提示词运行（960 × 544、24 fps、192 帧、seed 42），纯 Turbo 和 Turbo + Pose 的最终视频 latent 均与 ComfyUI 逐元素一致，全部未压缩 FP32 RGB 帧的 SHA-256 也分别一致。[MP4 对比指标](../../en/models/minimax_h3.md#ref2va-four-step-turbo-inference)。
