# EdenLive 5B 双向离线渲染

5B 静态提示词版本已在一张 H200 上完成训练和推理验证。用 CREMA-D 训练 20 步后，8 个留出片段的平均速度预测 MSE 从 0.7132 降到 0.5730。基础权重和训练后权重都能通过 `tools/infer.py --model` 直接生成视频。低分辨率人像样片在首帧后出现明显色块。

在官方 Cryo Crossing 的前 25 帧上，HFTrainer 与上游实现均以 1280 × 704、48 步运行，解码 RGB 的 RMSE 为 0.05007。公开训练入口为 `python tools/run_public_demo.py edenlive`。转换后的独立权重仍待发布到 Hugging Face。完整命令、两套视频及逐帧对照见[英文模型卡](../../en/models/edenlive.md)。
