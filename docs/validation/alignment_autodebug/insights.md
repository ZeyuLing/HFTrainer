# Debug Insights
> status: completed with documented codec tolerance and visual-review boundary
> iteration: 11

## 已证实的修复
- H3 独立模态RNG、DiT联合QKV、Qwen/DiT显式FA3内核。真实Qwen条件、首步50层、第二个近景样例完整49步后的video/audio latent逐元素等于官方SGLang。
- LTX Gemma tokenizer Replace/Split/byte fallback、Gemma SDPA。舞蹈和近景的条件与两阶段latents相同；近景完整MP4解码像素和AAC音频完全相同。
- LTX官方audio decoder自身非确定性；局部deterministic cuDNN使双方原始波形相同。
- 154项回归通过。新缓存LTX完整预处理/2→3步训练恢复/adapter成片通过；H3新条件2→3步训练恢复通过，adapter完整768平方124帧成片通过。

## 边界与排除
- H3不同MP4封装不能作denoiser错误证据。官方末步latent走本地codec得到与本地完整生成精确相同的舞蹈成片；近景直接保存末步latent也完全相同。
- H3原生codec仍有小数值差：归一化视频RMSE6.30e-4，音频7.79e-5。视频联合QKV无改善已回退；音频deterministic没有改善；attention归约不在音频decode路径，误判已记录并回退。
- 官方音频SnakeBeta的JIT/eager消融只降低部分误差(至6.40e-5)，不作为完全解释，也未引入生产修改。
- 不声称三步微调收敛，不声称官方模型任意输入无面部问题。质量等待用户审阅；Regenerate-2K取消。

## 交付
报告 docs/validation/official_alignment_20260928.md；数据 data/video_validation_aligned_20260928；证据 outputs/validation_alignment_20260928。
