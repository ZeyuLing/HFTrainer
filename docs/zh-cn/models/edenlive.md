# EdenLive 5B 双向离线渲染

VAST 用“双向”描述去噪器的时序自注意力。离线处理同一段视频时，每帧的潜变量都可以关注前后帧。上游另有按时间顺序逐块生成的少步自回归版本。

5B 静态提示词版本已在一张 H200 上完成训练和推理验证。用 CREMA-D 训练 20 步后，8 个留出片段的平均速度预测 MSE 从 0.7132 降到 0.5730。基础权重和训练后权重都能通过 `tools/infer.py --model` 直接生成视频。低分辨率人像样片在首帧后出现明显色块。

在官方 Cryo Crossing 的前 25 帧上，HFTrainer 与上游实现均以 1280 × 704、48 步运行，解码 RGB 的 RMSE 为 0.05007。公开训练入口为 `python tools/run_public_demo.py edenlive`。已发布的[独立基础权重](https://huggingface.co/ZeyuLing/HFTrainer-EdenLive-5B-Bidirectional/tree/6d0583177a211e84ae25c4180481099edc37bb8e)支持匿名下载，训练脚本固定使用此版本。[第 20 步的独立微调权重](https://huggingface.co/ZeyuLing/HFTrainer-EdenLive-5B-Bidirectional/tree/deeb1ed214b4e81ec128038661aa5382de2edd68)也可直接用于推理。完整命令、两套视频及逐帧对照见[英文模型卡](../../en/models/edenlive.md)。

**视频样例** · [Cryo Crossing](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive/cryo-crossing-base.mp4) · [CREMA-D 基础版](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive/base.mp4) · [CREMA-D 第 20 步](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive/trained.mp4)
