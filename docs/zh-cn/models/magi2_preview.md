# MAGI-2 Preview 114B

HFTrainer 已接入本地 Preview 去噪器和音视频潜空间采样。当前支持缓存文本特征、
双流 CFG、Flow UniPC 和严格的去噪器分片导入与导出。

已逐项核对官方 56 个分片的 1,371 个张量键名、形状和 dtype，并在 CPU 小模型上验证
前后向、优化器更新、固定种子采样和重载。完整复现仍需接入文本编码器、音视频
编解码器、I2V 和 1080p refiner，并完成全权重对照及公开数据训练。

[英文记录和验证命令](../../en/models/magi2_preview.md)
