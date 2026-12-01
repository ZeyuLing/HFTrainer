# EdenLive 14B 双向离线渲染

VAST 用“双向”描述去噪器的时序自注意力。离线处理同一段视频时，每帧的潜变量都可以关注前后帧。上游另有按时间顺序逐块生成的少步自回归版本。

14B 已在 H200 上完成训练和推理验证。CREMA-D 的 24 个训练片段用于全量更新去噪器，第 10 步保存后由新进程续训到第 20 步。8 个留出片段的平均速度预测 MSE 从 0.15336 变为 0.11279。公开训练入口为 `python tools/run_public_demo.py edenlive_14b`。

公开基础版和第 20 步权重均支持匿名下载及独立推理。以官方 Cryo Crossing 为输入，HFTrainer 和上游实现分别生成 832 × 480 的 25 帧视频。使用 40 步采样，两者在编码前的 RGB RMSE 为 0.01976，PSNR 为 34.09 dB。验证范围是单条静态提示词的双向离线渲染。[基础权重](https://huggingface.co/ZeyuLing/HFTrainer-EdenLive-14B-Bidirectional/tree/625a0647ae4649adc9824db0bcc105eb2019a9af) · [第 20 步权重](https://huggingface.co/ZeyuLing/HFTrainer-EdenLive-14B-Bidirectional/tree/f20996cd619ef4616c75c87bd1b4eb002a431930) · [模型卡、视频和复现命令](../../en/models/edenlive_14b.md)

**视频样例** · [Cryo Crossing](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive_14b/cryo-base.mp4) · [CREMA-D 基础版](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive_14b/base.mp4) · [CREMA-D 第 20 步](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive_14b/trained.mp4)
