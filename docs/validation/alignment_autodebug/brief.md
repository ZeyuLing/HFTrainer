# H3 / LTX 官方质量对齐

用户目标：那你先对齐我们的实现与Minimax H3官方库的质量，同理，LTX也要对齐。

边界：本地 H3-Base、LTX-2.5；Regenerate-2K 已由用户取消。使用当前 H200、现有真实视频、已下载原始权重。禁止将冒烟或数值测试等同于生成质量验收。

基线：H3 官方 README 推荐 SGLang c11ce7c514c4dc30c2d243c43ecfb79c7a871db5。实际输出与追踪位于 outputs/validation_official_h3 和 outputs/validation_h3_diagnosis。LTX 对照上游 Lightricks/LTX-2 400fd31054597515f47125691032c04b1c3ee24e。

代码：H3 pipeline 生成噪声→bundle 文本和 layout→50点49步 denoiser/scheduler→video/audio VAE。LTX pipeline 使用仓库内移植的两阶段 pipeline，dev checkpoint+第二阶段官方 distilled LoRA+latent upsampler+video/audio codec，Gemma4 本地实现。

已有发现：H3 顺序噪声流与 SGLang 各模态独立重置不同；独立音频 seed42使视频 MAE4.782→3.112。初始噪声、sigmas、有效layout相同。文本相对RMSE .0007013，使用相同文本仍存在第一步残差。仅替换PyTorch/CUDA或FA3未消除。

验收：固定权重、提示词、seed、分辨率、帧数、采样设置，先基座再LoRA；逐阶段相对误差、完整成片差异、面部/动作/音画比较。至少原舞蹈例及一个清晰面部例；不择优更换seed掩盖缺陷。独立原始官方实现，不能用本地代码作为 reference。所有失败保留。
