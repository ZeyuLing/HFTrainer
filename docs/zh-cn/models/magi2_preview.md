# MAGI-2 Preview 114B

HFTrainer 已接入原生文本编码器、首帧图像条件、音视频编解码器和 1080p refiner。
推理入口接受完整模型目录和提示词。公开数据训练入口从 CREMA-D 生成缓存，冻结
主干，更新音频和视频输出头，并支持断点续训和验证集评估。

官方快照的 89 个文件已校验，完整原生模型已严格重载。两张 H200 上完成了 CREMA-D 的 20 步输出头训练，第 6 步从第 5 步的状态恢复。8 个验证片段的平均总损失从 2.844104 变为 2.836792。标准训练入口另从第 20 步恢复并完成第 21 步。基础模型的 100 步推理生成了 10 秒、125 帧的双声道样片。另用一张 CREMA-D 验证集首帧完成了 100 步图生视频。1080p refiner 在两张 H200 上生成了 1920 × 1088、25 fps 的 249 帧视频，音轨为 10 秒双声道。

在同一组权重、提示词、种子 42 和 4 步采样下，以四张 H200 上运行的官方代码为参照。修正默认负面提示词的分词后，视频 latent 余弦相似度为 0.999485，音频 latent 为 0.992532，解码视频 PSNR 为 51.54 dB。解码音频波形的逐采样余弦相似度为 0.1366。四步视频都偏暗，这组数据只覆盖该诊断样例。HFTrainer 格式的[公开基础权重](https://huggingface.co/ZeyuLing/hftrainer_magi2_preview/tree/3d7bf9b069407ee5e1d817b196e647c046dbfa3f)共 141 个文件，支持匿名下载。

官方默认的 8 卡并行配置还完成了 4 步和 100 步对照。100 步样片上，视频和音频 latent 的余弦相似度分别为 0.975394 和 0.995727，解码视频 PSNR 为 27.15 dB，解码音轨的逐采样余弦相似度为 0.9895。

[官方对照数据与微调权重重载记录](../../en/models/evidence/public_data/magi2_preview_reference.json)

[英文模型卡、训练与推理命令、逐步损失记录](../../en/models/magi2_preview.md)

## 视频样片

<video controls preload="metadata" width="896" style="max-width: 100%; height: auto;" src="https://huggingface.co/ZeyuLing/hftrainer_magi2_preview/resolve/771400b5aeb12132b0c23d84e2051a3f2871407a/demo/hftrainer_workshop.mp4"></video>

[打开 HFTrainer 工坊 MP4](https://huggingface.co/ZeyuLing/hftrainer_magi2_preview/resolve/771400b5aeb12132b0c23d84e2051a3f2871407a/demo/hftrainer_workshop.mp4) · [完整提示词](https://huggingface.co/ZeyuLing/hftrainer_magi2_preview/resolve/771400b5aeb12132b0c23d84e2051a3f2871407a/demo/hftrainer_workshop_prompt.txt)

这段 10 秒样片由公开基础权重生成，分辨率为 896 × 512，共 125 帧，带 44.1 kHz 双声道音轨。两张 H200 以种子 42 运行了 100 步。镜头展示了机器人和运行中的微缩火车，随后切到 HFTrainer 招牌特写，音轨中有 “Welcome to HFTrainer”。提示词要求一镜到底，实际输出包含一次切镜。

[原 100 步人像样片](https://huggingface.co/ZeyuLing/hftrainer_magi2_preview/resolve/771400b5aeb12132b0c23d84e2051a3f2871407a/demo/magi2_preview.mp4)用于上面的官方对照。
