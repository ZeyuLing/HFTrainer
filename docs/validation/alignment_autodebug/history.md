# Debug History

## Iteration 1 (INFRA) — 2026-09-28
目标：H3 采集第一步逐层特征，找出最早偏离；LTX 准备未经修改的官方对照入口。完成标准：可比较输入、首层、后续层输出，有可复现命令及独立官方来源。
假设：H3 同输入残差来自执行实现的数值或参数布局差异，需要逐层验证，不能直接归因库版本。若首层前已不同，转向嵌入/refiner；若全部相同而最终不同，检查解码。

## Iteration 1 结果
H3前三种输入投影和时间嵌入完全一致；首个有意义的分歧在token_refiner（相对RMSE .003706），第49层达 .007065。rope输出与最终模块输入的跨类接口含义不同，不将其直接差值作为错误证据。LTX官方两阶段121帧生成完成，正在运行同参数本地基座。

## Iteration 2 — 2026-09-28
假设：H3 refiner的QKV合并矩阵乘或归一化/激活算子存在数值差异。单独加载原始refiner，先复现官方trace，再对照每层子模块；预期定位最早算子。若官方独立refiner无法复现trace，先排除诊断环境或trace错误。

## Iteration 3 — 2026-09-28
假设（已由上一轮成片消融证实）：默认顺序 RNG 与官方推荐采样不一致。将默认改为各模态独立同初态的 RNG，并对齐视觉条件 full temporal draw→prefix 规则；保留显式 sequential 模式复现旧输出。验收：真实 SGLang 保存的初始噪声完全一致，单元测试验证条件不扰动目标噪声，旧模式保留既有输入latents的RNG消耗行为。若不符，回退并检查shape/生成设备。

## Iteration 4 — 2026-09-28
LTX基线发现真实tokenizer配置为 Replace(空格→▁) + Split(空格,MergedWithPrevious)。LocalTokenizer未执行Replace且错误按词/标点分割：dancer编码为219527而官方带前导空格的▁dancer为52904，负向prompt长度11而官方10。文本条件相对误差video7.35%，stage2 video64.95%。假设：正确执行serialized normalizer与pre-tokenizer会修复主要差异。验收：真实词表多种提示词逐token相同、完整两阶段latent和成片比较。若token相同但文本特征不等，转向Gemma实现。

## Iteration 2 结果 / Iteration 5 预注册
独立原始权重SGLang refiner完全复现trace；local norm1完全相同，最早不同在分开的Q/K/V GEMM。仅将三个投影合为一次GEMM（仍使用相同权重）后，整个refiner输出逐元素相同；额外调整MLP gate/value顺序没有进一步变化，不做该改动。将纯nn.Linear路径改为联合QKV计算；保留自定义/未合并LoRA投影的forward调用，避免绕过adapter。验证：首步逐层误差及完整成片；有梯度和LoRA的回归。

## Iteration 4 初步结果
真实Gemma4词表12类文本（含中英文、重音分解字符、emoji、空白、特殊token和截断）全部逐token一致。继续跑完整LTX生成，不能用token修复代替模型和成片验收。

## Iteration 5 结果
相同文本、FA3与原始噪声下，修复联合QKV后，refiner、50个Transformer层、最终video/audio首步更新全部逐元素相同。需要将生成入口和可用注意力内核配置对齐，并重新生成完整视频。

## Iteration 6 — 2026-09-28
LTX分词已相同，但Gemma第1层开始有差异：本地是显式BF16 QK matmul/softmax，官方默认SDPA。将该层改为scale=1的SDPA，对照真实编码各层与条件。若仍有差异，检查RMSNorm pow与rsqrt、RoPE、mask，不同时改变多个算子。

## Iteration 6 结果
改为SDPA后，真实Gemma正负提示词的0/1/24/48层以及最终video/audio条件逐元素相同。无需更改RMSNorm。完整两阶段重跑中。

## Iteration 7
H3同输入FA3已使所有50层首步相同。增加显式kernel-only flash_attention_3选择，不引入SGLang模型依赖；默认保留可移植SDPA，官方对齐配方显式选择FA3。验证本地Qwen实际生成文本特征和完整视频。kernel hub目前只有torch>=2.10构建，使用已验证的torch2.11+cu130环境，不静默回退。

## Iteration 7 初步结果
本地Qwen使用同一个固定revision FA3 kernel后，真实提示词第50层输出与官方SGLang逐元素相同。正在从该本地生成条件跑完整49步、768平方、124帧视频。

## Iteration 8
LTX两个stage的video/audio latent全部相同，导出画面逐像素相同。音频解码出现差值；相同latent在官方AudioDecoder重复运行本身也不一致(max .061)。对双方设置cudnn deterministic=True,benchmark=False后，官方重复与本地波形均逐元素相同。将该范围限制到本地音频解码，使固定输入可复现；官方对照明确记录同样的执行设置。后续补测近景人脸样例。

## Iteration 8 结果
LTX近景seed7真实独立官方/本地两次完整运行：正负条件、两个stage视频/音频latent、原始音频波形、最终MP4解码画面与音轨全部精确相同。154项回归通过。音频确定性设置在本地实现中仅限AudioDecoder；官方对照脚本施加相同cuDNN设置并明确记录。

## Iteration 9
H3舞蹈：将官方末步latents通过本地公开codec和同样封装，结果与本地独立完整生成的视频/音轨全部精确相同，说明直接MP4比较的残余差异不能用于判断denoiser错误。补测独立近景seed7，并保存两边末步latents直接比较。新增一键本地文本编码→释放32B编码器→加载denoiser的验证入口，避免单H200同时驻留两套大模型。

## Iteration 9 结果
H3近景最后49步结束的video/audio rows数值均完全相同（视频本地patchify多了batch维，比较前需统一形状）。单命令无外部缓存入口完成，226.9秒。

## Iteration 10
进一步独立检查官方原始VAE：相同官方末步latent，音频raw RMSE7.79e-5，视频归一化空间RMSE6.30e-4。视频VAE同样是官方head-interleaved fused QKV，而本地三次Linear；预注册将其按原始head/QKV排列合成一次GEMM的实验。音频双方设置deterministic cuDNN排查非确定性。若不减小误差，回退并检查其他算子。

## Iteration 10 结果
视频VAE联合QKV没有改变解码差值（max/RMSE完全不变），已回退该实验，未保留无效改动。音频差值在deterministic cuDNN下也完全不变，排除该解释，不将LTX的结论套用到H3。当前H3原始codec差值很小：视频归一化RGB RMSE .000630，音频RMSE .0000779；完整去噪latent精确一致。进一步只做有证据的音频head-reduction布局消融。

## Iteration 11
音频注意力权重/SDPA公式一致，但官方在BHND布局对head(dim1)求均值，本地先转BNHD再对dim2求均值。检验是否改变FP32归约路径；保持其他算子不变。若codec误差无改善则回退，不为追求逐位一致堆叠无效修改。

## Iteration 11 结果
head归约布局变更未改变音频差值，已回退。H3 codec不宣称逐位一致；记录归一化空间真实误差和完整成片比对，而非继续保留无效变更。

后续源码检查发现音频attention只参与encoder，decode只调用dec_in_proj+BigVGAN；因此iteration11不会影响解码，已明确排除此误判。两边1087个原始audio权重全部相同。新假设：官方BigVGAN SnakeBeta为torch.jit.script函数，本地为eager，融合舍入路径导致微小波形差异；只替换该算子做参考侧消融。

SnakeBeta参考侧单算子消融仅把音频RMSE从7.79e-5降低至6.40e-5，说明JIT/eager舍入贡献了部分微小误差，但不完全解释。未引入新的生产JIT依赖或将该结果夸大为解码精确对齐。

## 最终验收
H3新缓存2→3步训练恢复、留出loss、新adapter完整768平方124帧推理全部通过。LTX新预处理、2→3步训练恢复、每步验证、新adapter完整两阶段推理全部通过。154项回归通过。基座对齐证据与微型训练执行检查分开；H3 codec误差明确保留，视觉质量不自动判定普遍通过。最终报告：docs/validation/official_alignment_20260928.md。
