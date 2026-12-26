# AGENTS.md — Software Artificial Larynx (软件版人工喉) Project Rules

> **⚠️ 核心方向红线（不可违背，每次任务与规划前必须核对）**

## 1. 产品定位与非妥协规则（Hard Constraints）

1. **核心目标是“软件版人工喉”**：
   - 面向**所有人类发声**，不局限于普通话、英语；必须天然兼容**任意方言、非标准口音、叹词、语气声及非语言发声**。
2. **严禁使用 ASR → TTS 级联路线（`Audio -> Text -> Audio`）**：
   - **禁止**把“Whisper / FunASR 等语音识别 + CosyVoice / Qwen3-TTS / Piper 等文本转语音”当作最终方案。
   - 原因：ASR 无法覆盖未支持的方言与非文字发声，且经过文字瓶颈会彻底丢失说话人原本的方言音素、语速微节奏、情绪与即时交互感，也无法做到真正实时。
3. **必须是真正实时流式的“音频输入 → 音频输出”（`Audio -> Audio`）**：
   - 必须采用**因果（Causal）小窗/逐帧流式处理**（例如 `20ms–100ms` 步长输入并实时吐出对应音频块），端侧 CPU 上须以 **`RTF < 1.0`** 为硬性实时性目标。
   - 不局限于纯黑盒端到端大模型：鼓励通过**频谱差异分析 + 声源-滤波器（Source-Filter）重建 + 定向基频（F0）与谐波激励补充**、因果特征匹配（流式 kNN / 因果桥接网络）或轻量实时 DSP + Vocoder 混合架构实现。
4. **已验证的真流式主线（`v10.1` RAG-Larynx 多说话人旗舰 + `v8` 纯录音棚女声旗舰，10 轮独立盲听验证）**：
   - 已彻底废除旧版 Edge-TTS 记忆码本 + 单向 Viterbi + 非因果整句 Vocos 解码；
   - **`v10.1` RAG-Larynx 通用多说话人检索增强精修引擎（当前主力，16.54h / 1,802 说话人全量训练）**：
     - 发现并消除 `DistilHuBERT L2` / `WavLM L6` 原始特征中的强说话人均值偏置（减去 `0.85 * mu_s` 后随机跨人余弦从 `0.213 -> 0.008`），构建严格因果双路联合音素查询网络 `DualSSLPhoneticQueryNetV10`（23 MB 一套模型统一支持所有真人音色）；
     - 结合真人高 HNR 录音棚声库（`SSB0395` / `SSB0758` / `SSB0394` / `SSB0623`）的非对称级联 Soft-kNN 检索 + 解析 Vocos-Mel 谐波梳 + 辅音直通旁路（`w_ssl` 25% modality dropout）一步确定性因果精修网络 `UniversalRAGMelRefinerV10`（逐比特对齐 `err = 0.00e+00`，`diff = 0 smp`，CPU `RTF = 0.75–0.85`）；
     - **Round 9 & Round 10 零上下文独立多模态盲听（每轮 30 条匿名音频）**：
       - 温婉播音女声 `zh_warm_female` (`SSB0395`)：**`4.095`（Round 9 #1，超出 `v8` +0.385）/ `4.165`（Round 10，音色 `4.22` #1、自然度 `4.16` #1、手机实录 `4.05` #1、台湾国语 `4.425` #1、英语 `4.375` #1）**；
       - 醇厚播音男声 `zh_warm_male_394` (`SSB0394`)：**`3.865`**、磁性低沉男声 `zh_deep_male` (`SSB0623`)：**`3.940`（R9 #2）/ `3.855`（R10）**，较旧版 `v9.1` 男声（`3.085`）暴涨 **`+0.78 ~ +0.85` MOS**，彻底消除电子机械感；
       - 支持 **`set_reference_audio()` 零样本 5–30s 自定义参考音频实时构建微型声库克隆**（CPU `RTF = 0.66`）；
   - **`v8` 经典清亮录音棚女声旗舰（Git Tag `v8.0-knn-baseline`）**：保留 `v8 studio_female`（`SSB0005` 零 `aidataset` 污染 + `WavLM-L6` 感知回环精修，Round 10 盲听 `4.180`），与 `v10.1` 共享同一份冻结 `WavLM-L6` + `DistilHuBERT-L2` + `Vocos 24kHz` 底座零冗余切换；
   - Web 测试台 v6.0 精简为 6 档高分生产音色（5 档真人录音棚男女声 + 1 档自定义零样本克隆），全模式严格 `diff = 0 smp`、`RTF < 1.0`。

---

## 2. 仓库代码导览

- **核心实时流式引擎与模型（当前主线）**：
  - `src/larynx_v10_models.py`：`v10.1` RAG-Larynx 核心模型（`DualSSLPhoneticQueryNetV10` 说话人去中心化双路联合音素查询 + 96-d GRL 瓶颈 + 韵律前端、`UniversalRAGMelRefinerV10` 检索增强 + 解析谐波梳 + `w_ssl` 辅音旁路一步确定性因果精修器）
  - `src/stream_larynx_v10.py`：`StreamingArtificialLarynxV10`（`v10.1` 真逐块流式引擎，支持共享 SSL/Vocos 底座、静音帧剪枝与 36k 活跃帧限幅、多音色录音棚声库热切换及 `set_reference_audio()` 零样本 5–30s 参考音频微型声库克隆，严格 `diff = 0 smp`、`RTF = 0.66–0.85`）
  - `src/larynx_models.py`：`SuperCausalMemF0Net`（v4/v6/v8 主线，逐帧 `ChannelLayerNorm` + 有状态 `forward_step()`）、`CausalKNNMelRefiner`（v8 `hid=256` 因果残差梅尔精修网络）、以及兼容保留的 `FastCausalMemF0Net`（v2）
  - `src/stream_larynx.py`：`StreamingArtificialLarynx`（v8 旗舰录音棚女声检索增强真逐块流式引擎，支持共享 SSL/Vocos 底座及 v6/v4/v2 向后兼容，严格 `diff = 0 smp`）
  - `src/larynx_v9_models.py` / `src/stream_larynx_v9.py`：Gen-2 `v9.1`/`v9.2` 零码本多说话人历史实验线（提供 `compute_harmonic_comb` 与 `_estimate_f0_stats_np` 公共工具函数）
  - `scripts/train_larynx_v10_rag.py` / `scripts/eval_v10_blind.py`：`v10` / `v10.1` RAG-Larynx 全量 Colab GPU 两阶段训练器（Stage 1 说话人去中心化双路查询 + Stage 2 跨说话人检索精修 + 冻结 Vocos/WavLM-L6/WavLM-SV/GAN）与真流式盲听生成脚本
  - `scripts/extract_v9_features_colab.py`：全量 12 分片 + `aidataset` 滑窗 SSL + Clean SSL + Vocos Mel + Praat F0/UV + WavLM-SV 512-d 说话人嵌入特征提取器
  - `scripts/train_larynx_v9_cfm.py` / `scripts/train_larynx_v92_sf.py` / `scripts/eval_v9_blind.py`：Gen-2 `v9.1`/`v9.2` 历史训练与评测脚本
  - `scripts/extract_v3_features_colab.py` / `scripts/train_larynx_v4_knn.py` / `scripts/train_larynx_v6_knn_refiner.py` / `scripts/train_larynx_v8_studio_refiner.py`：v4/v6/v8 检索增强主线特征提取与训练脚本
  - `scripts/eval_larynx_suite.py`：6 场景客观声学评测器（`UTMOS22Strong`、`HNR`、`Mel-L1`、`MCD`、`F0_r`、`UV`、CPU `RTF`、接缝二阶导）
  - `scripts/build_larynx.py`：v2 经典真实配对对齐与训练脚本（保留兼容参考）
  - `scripts/pseudo_whisper.py`：物理标定反向伪气声合成器（`Normal -> Pseudo-Whisper`，0ms 天然对齐，含 `world_whisper`、`lpc_whisper`、`phone_whisper` 三种模式及 `synth_random_whisper()` 物理边界域随机化；大规模训练采用 **40% WORLD + 40% LPC + 20% Phone Mix** 多视图域随机化扩充输入，目标码本不重复存）
  - `scripts/build_pseudo_whisper_dataset.py`：多语种/多方言大规模伪气声配对数据集并行构建器（支持分阶段断点续跑 `--only`、自动跨划分说话人去重、WebDataset 风格 1,000 条/片无损 24kHz FLAC `.tar` 打包与 SHA-256 清单生成）
  - `scripts/verify_pseudo_whisper_dataset.py`：分片 SHA-256、3 文件完整性、说话人防泄露与 0 样本对齐声学校验器
  - `manifests/pseudo_whisper_v1_summary.json` + `manifests/pseudo_whisper_v1_manifest.jsonl.gz`：`pseudo_whisper_v1` 全量元信息、分片 SHA-256、Drive File ID 与 12,000 条逐样本随机化合成参数清单（0.69 MB，随 Git 托管）
  - `test_larynx_stream.py`：端到端真流式基准测试（支持 `--mode` 与 `--voice`，校验 `RTF < 1.0`、精确样本对齐、接缝二阶导爆音率）
- **Web 实时测试台**：
  - `web_app/app.py` + `web_app/static/{index.html,styles.css,app.js}`（FastAPI v6.0 旗舰多音色实时测试台，共享 1 份冻结 SSL+Vocos 底座，提供 7 组内置样例与 6 档精选音色含自定义 5–30s 参考音频实时克隆、上传音频、浏览器麦克风录音、双波形 A/B 试听对照与实时 RTF 遥测）
- **配套真实对照数据**：
  - Git 仓库托管（共 210 MB）：
    - `dataset/aidataset/audio_breath_{1,2,3}.wav` vs `dataset/aidataset/audio_normal_{1,2,3}.wav`（有效配对 ~8.9 分钟，49,912 帧）
    - `dataset/audio_breath_9.wav` vs `dataset/audio_normal_9.wav`（3.44s 留出测试句）
    - `dataset/studio_eval/*_{whisper,clean}.wav`（4 组来自 `pseudo_whisper_v1/val_0000.tar` 的跨说话人录音棚留出测试对照样例）
  - Google Drive `datasets/eval_real/` 托管（因 `.gitignore` 忽略 `*.mp3`，见第 4/5 节）：
    - `dataset/周六 10点41分.mp3`（~7.9s 完全未见手机实录耳语，严禁用于训练）
- **历史脚本（仅供参考，不再作为主线）**：
  - `build_clean_yunyang_codebook.py` / `build_full_studio_dataset.py` / `test_clean_yunyang.py` / `test_yunyang_studio_warm.py`

---

## 3. 工程与验证规范

- **经验记录**：历史工程细节与排坑记录见 [lessons.md](lessons.md)（其中历史 CosyVoice3 / ASR-TTS 仅作为旧过渡方案的参考教训保留，不得再作为新主线方向）。
- **CPU OpenMP 线程硬约束（极其重要）**：
  - 在 4 vCPU KVM 环境下，PyTorch 默认 `num_threads=4` 或双线程并发争用会触发严重 OpenMP 自旋锁争用。
  - 训练与启动 Web 服务/推理时必须设置 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`（`StreamingArtificialLarynx` 内部默认采用无锁顺序多线程，4+ vCPU 自动锁定 `threads=3` 留 1 核余量，2 vCPU 锁定 `threads=2`）。
- **Colab 算力加速与实例释放规范（涉及训练必读）**：
  - **免重复授权初始化（优先走 `env-setup.sh` + `COLAB_OAUTH_TOKEN_B64`）**：凡涉及 **GPU 训练、大规模伪气声生成/提特征或 Colab 重计算任务**，Agent 应提前加载 `colab-operator` 技能：
    1. 项目开机脚本 `/home/antigravity/env-setup.sh` 会自动安装 `google-colab-cli`（含 `keyrings.alt`）并在检测到 Antigravity 安全凭据 `COLAB_OAUTH_TOKEN_B64` 时通过 `colab-sync-token` 自动恢复 OAuth2 token 到 `PlaintextKeyring`（新会话直接 `colab whoami` 验证即可，**无需重复浏览器登录**）；
    2. 仅当 `COLAB_OAUTH_TOKEN_B64` 未配置或 `refresh_token` 失效时，才按下方 **Step 5.4 兜底流程**引导用户重新完成一次 OAuth2 授权。
  - **默认数据传输路线（方案 A：VM 中转直传，不再依赖 `drive.mount`）**：
    - **默认不要运行 `colab drivemount`**（避免每次新实例触发浏览器 Drive 授权、120s 超时以及 FUSE 慢 I/O）；
    - 统一利用当前 VM 已免登录的 `gdrive` 插件 + `colab upload` / `colab download`（或 `colab ssh` tar 管道）将代码、数据、权重在 **Google Drive ↔ 当前 VM ↔ Colab 本地 SSD `/content/`** 之间高速中转，训练完将新产物拉回 VM 再由 `gdrive mutate upload` 存档。
  - **强制及时释放实例**：训练或验证完毕后，**必须立即执行 `colab stop -s <name>` 并用 `colab sessions` 复核无残留在线实例**，严禁空跑消耗计算单元。
- **必须先用真实声学/听觉指标闭环验收**：
  1. **真流式时延**：逐块处理接口必须验证块对齐（`diff = 0 smp`）及端到端 **`RTF < 1.0`**；
  2. **语言无关性**：验证过程不得依赖文本转写纠正或语言特定分词规则；
  3. **多模态独立盲评**：每次输出必须先经 `view_file` 试听，并通过无上下文独立 `research` subagent 检查自然度、清晰度及是否仍残留破音/卡顿/气音撕裂。

---

## 4. 远端资产与 Google Drive 目录结构（防跨会话丢失）

> **双轨同步原则**：
> - **GitHub (`sharmt1411/voice-enhancement`, `main` 分支)**：存放所有代码、脚本、`web_app/`、`AGENTS.md`、`manifests/` 清单、依赖清单与现有 210 MB 真实基准数据；**严禁提交 `checkpoints/*.pt` 或 GB 级合成音频**。
> - **Google Drive (`tangluyang@foxmail.com`)**：存放模型权重、码本、大规模合成数据集与特征缓存；已将 `Colab/voice-enhancement/` 与 `pseudo_whisper_v1/` 挂载到本项目资源，**新窗口与 Colab GPU 双端共享**。

### Google Drive 远端目录树与 Folder ID

```text
My Drive/Colab/ (ID: 1DTKAMJ6j-xAwQlmdNxUYAoh2d9ydlSFJ)
└── voice-enhancement/ (ID: 1L99nBBYHFzlUdjvacYAf-qF-6BMPW9VF)  [已挂载为项目资源]
    ├── checkpoints/ (ID: 1ctmF2AF8ZCKXFnRIAkY-9KYLM36-W_Ws)   # 已备份 v10.1 RAG-Larynx (5 文件, 576 MB) + Gen-2 v9.1/v9.2 (3 文件, 52.5 MB) + v8 主线 (5 文件, 142 MB) + v6/v4 主线 (9 文件, 148 MB) + v2 兼容基线 (7 文件, 245 MB)
    │   ├── [v10.1 RAG-Larynx 旗舰多说话人主线 — 16.54h / 1,802 说话人训练，Round 9/10 盲听女声 4.165 / 男声 3.865–3.940 + 零样本克隆]
    │   ├── larynx_v101_rag.pt                   (ID: 1H-5CIiWrGtKNfwHYJv1orXMtEnKlxo7P, 23 MB, 通用双路检索+谐波梳精修主权重)
    │   ├── larynx_v10_cb_zh_warm_female.pt      (ID: 1RLVJW0le_w15ZexIasPNBMd3i0CF8ny6, 161 MB, SSB0395 温婉播音女声, 盲听 4.165)
    │   ├── larynx_v10_cb_zh_clear_female.pt     (ID: 1iiku1VM7lEjLpItq7TlFRFEX88eN93fq, 145 MB, SSB0758 清澈播音女声, 盲听 3.970)
    │   ├── larynx_v10_cb_zh_warm_male_394.pt    (ID: 1j1vNnGV0Ogj4ECVFp8V43C7DwqRrH_uf, 118 MB, SSB0394 醇厚播音男声, 盲听 3.865)
    │   ├── larynx_v10_cb_zh_deep_male.pt        (ID: 1iJrmPnIfv2H7UIIBhNJWmxpvmibpTGbu, 129 MB, SSB0623 磁性低沉男声, 盲听 3.855–3.940)
    │   ├── [Gen-2 v9.1 / v9.2 历史零码本多说话人实验线]
    │   ├── larynx_v91_cfm.pt                    (ID: 1Fj-33vUaqB2O1d7-fB6TH1bB_lSu4lCp, 27 MB, Round 7 男声 3.79/5.0)
    │   ├── larynx_v92_sf.pt                     (ID: 1K5pkrlNVukBFC4OSAT-v-afAmTwMSRVF, 25 MB, Round 8 声源滤波 RTF 0.61)
    │   ├── v9_studio_voice_bank.pt              (ID: 1SKf9PshznpgCLmLkxVHMqKl9c7vFye3W, 541 KB, 6 精选 + 159 录音棚声纹库)
    │   ├── [v8 旗舰纯录音棚女声主线 (Tag v8.0-knn-baseline) — Round 7/8 盲听 4.18/5.0 全胜]
    │   ├── larynx_v8_refiner_studio_female.pt   (ID: 1eNQJmPLLfpUJYyOyu_v0Vw4w28-FpUtR, 7.0 MB)
    │   ├── larynx_v8_cb_meta_studio_female.pt   (ID: 1aKpJ0HjRS90TPvxeEhu053Q2Tu4k1kUh, 8.0 MB)
    │   ├── larynx_v8_cb_studio_female_wlbp6.pt  (ID: 1keSVYxYAlIxix020sqHWzHnfSMwX-1Bv, 60 MB)
    │   ├── larynx_v8_cb_studio_female_dh2.pt    (ID: 1SvHNkLgf6teOL8bqBDec_49SkTUEnMEb, 60 MB)
    │   ├── larynx_v8_refiner_warm_male.pt       (ID: 1BAjYo_iyYoQzDAvr22R1NDm0kVcf3Tx3, 7.0 MB)
    │   ├── [v6/v4 共享上游编码器与男声码本 — 16.54h pseudo_whisper_v1 + real aidataset 训练]
    │   ├── larynx_v4_knn_wlbp6.pt               (ID: 175F21T47r3tjgBd1uk8Fm2QaR02XVd7-, 7.1 MB)
    │   ├── larynx_v4_univ_dh2.pt                (ID: 1-5xC9y80memF4BcrxI5cbYwVckR58x-7, 7.1 MB)
    │   ├── larynx_v4_knn_dh2.pt                 (ID: 1kbxFRI4ae0ROvY4lcScYv2mtfHGbKFTr, 7.1 MB)
    │   ├── larynx_v4_knn_mh6.pt                 (ID: 15a9BzuifqBAqkyKQL47UdufU5vaB00cY, 7.1 MB)
    │   ├── larynx_v6_refiner_aidataset_male.pt  (ID: 1cIwLjplSSctUEr47CnTqtPDCJJY4zq08, 3.6 MB)
    │   ├── larynx_v4_cb_meta_aidataset.pt       (ID: 1b1IvmnLXxFPbCeQjQw5MYG9d8m2IIceF, 4.9 MB)
    │   ├── larynx_v4_cb_aidataset_wlbp6.pt      (ID: 1FCqC9uXIVXQT5ciCg7GxP1ts5hYLTmxq, 37 MB)
    │   ├── larynx_v4_cb_aidataset_dh2.pt        (ID: 1csrlPKlqc_o8xWSENwOgiWnXzNaBlwBI, 37 MB)
    │   ├── larynx_v4_cb_aidataset_mh6.pt        (ID: 1WuH6dBvXWBEKiapUG-dzwMVMmCrgfSKv, 37 MB)
    │   ├── [v2 历史兼容基线]
    │   ├── larynx_codebook_meta.pt              (ID: 1ZDOyZyhaaO4-WDmIrzRKy5jrPh_rWTxX, 9.7 MB)
    │   ├── larynx_cb_wlbp6.pt                   (ID: 1riO-ShalxTHE-0fNw94o7FMHmPB4tJyJ, 73.1 MB)
    │   ├── larynx_cb_dh2.pt                     (ID: 1MZSV8qkIw_yvbgXDsvHcUqNin3mgqtbA, 73.1 MB)
    │   ├── larynx_cb_mh6.pt                     (ID: 1E2UcB4ivAX65ZdjmuAJoVIvpYOMx91jA, 73.1 MB)
    │   ├── larynx_net_wlbp6.pt                  (ID: 1CMlQlO9LwnJxbW9yvw6lw6HNozkkRbjN, 5.1 MB)
    │   ├── larynx_net_dh2.pt                    (ID: 1poNOyhCuGR_9ixAS5sdPhafpFOVc4Sf8, 5.1 MB)
    │   └── larynx_net_mh6.pt                    (ID: 1rpWxbaQC_8xlEbACrBaDcd0BIVRg941p, 5.1 MB)
    ├── datasets/ (ID: 1xFExBoVrRa4qHpvjmebCbyUFVQE1g0QX)
    │   ├── eval_real/ (ID: 1OiCENF4EhTTkdS8B1OUcx_1JpUExHSem)       # 真实域外评估音频（严禁进入训练集/码本）
    │   │   └── 周六 10点41分.mp3 (ID: 1caInWTrDK48akSYYSL0_GhvDfNfWMNik, 92.5 KB)  # ~5.9s 手机实录未见气声，专用于域外泛化评估与盲听验收
    │   ├── raw_clean/ (ID: 1VdoiwA6GyJau94Q-BNUY4pecnEgXawJg)       # 开源干净正常声源预留目录（v1 已按配对形式内置于 pseudo_whisper_v1）
    │   └── pseudo_whisper/ (ID: 1JwjB2qCmZOfjri8A59YkYYkIFUGyHqzr)  # 合成伪气声配对集（无损 FLAC + .tar 分片存储）
    │       └── pseudo_whisper_v1/ (ID: 1HrNrnlNLObzHS4fwkiSGfbIhvk99yubP) [已挂载为项目资源, 12,000 对 / 16.544h / 2.721 GB]
    │           ├── dataset_summary.json (ID: 1C49MbMUWUxqEoe_wouByfOmhmzSuq6yv, 6.4 KB)
    │           ├── manifest.jsonl       (ID: 11PYYbSKYPRYhdM7-khfTeW_gWxY1bIzL, 6.7 MB)
    │           ├── train_0000.tar       (ID: 1GTR25j6VzO4FlgrCakaQUfUt8jKKqs71, 232.1 MB, 1,000 对)
    │           ├── train_0001.tar       (ID: 1TpLEr5AzYqnBFBxexeLAY5-tpEsxn15R, 230.0 MB, 1,000 对)
    │           ├── train_0002.tar       (ID: 1usbbuVyS3MU05pSw5zW6hAIRBQQgmFiP, 233.0 MB, 1,000 对)
    │           ├── train_0003.tar       (ID: 1TN8qw0g--US-Sq576D_LFWMaHqFOEZy9, 231.2 MB, 1,000 对)
    │           ├── train_0004.tar       (ID: 1VchpysaX4J_Zsk5dDaBz8QHT4pyXt4By, 234.7 MB, 1,000 对)
    │           ├── train_0005.tar       (ID: 1KISYvim9c_VJ1hSQGTFeJsYJg1x3b9sP, 237.9 MB, 1,000 对)
    │           ├── train_0006.tar       (ID: 1TN7s4xiHvkeKc_qGSAA0CYTj19kCZAmk, 234.0 MB, 1,000 对)
    │           ├── train_0007.tar       (ID: 188JTUsV9Apvn4iKLcKAQzeqXKSSRSGwt, 225.7 MB, 1,000 对)
    │           ├── train_0008.tar       (ID: 1opC0QvHKbvVjlv8VGj_jT8qOUUkEfvmi, 234.6 MB, 1,000 对)
    │           ├── train_0009.tar       (ID: 14OAx8xSFzjbRWbz0TVEk3gBLl86prBFy, 234.1 MB, 1,000 对)
    │           ├── train_0010.tar       (ID: 1i3Vrt8MsEEpSZE13lq8DzUkhYZWzLen8, 230.3 MB, 1,000 对)
    │           └── val_0000.tar         (ID: 1PgfqHWRQ2GYHAImJ6UFgYF3EQ33GH3US, 228.6 MB, 1,000 对, 跨说话人隔离验证)
    └── feats_cache/ (ID: 1afu8lcUm23C5hW8OAKU1U5cDcIvkw2Wa)         # 预提取滑窗 SSL 特征缓存（Colab 重训免重复提特征）
```

### `pseudo_whisper_v1` 已登记数据集规格（Stage 1 预训练主数据集）

- **总规模**：**12,000 条** 0 ms 严格逐样本对齐配对（`train`: 11,000 条 / 15.193 h；`val`: 1,000 条 / 1.351 h），总计 **16.544 小时 / 5,583,711 Vocos 24 kHz 帧**（约为现有 8.9 分钟真实配对数据的 **112 倍**），无损 24 kHz 单声道 16-bit FLAC 打包总体积 **2.721 GB**。
- **WebDataset 分片结构**：每个 `.tar` 内每条样本由 `{uid}.clean.flac` + `{uid}.whisper.flac` + `{uid}.json` 组成，全部 12 分片均按域均匀混洗；`AISHELL-3 / KeSpeech / LibriTTS-R / VCTK` 443 位说话人严格跨 train/val 零泄露，`Expresso` 已剔除原库 `whisper` 样式。
- **合成模式配比（逐条物理边界域随机化）**：`world_whisper` 4,814 条（40.12%）+ `lpc_whisper` 4,781 条（39.84%）+ `phone_whisper` 2,405 条（20.04%）。
- **六大声学域构成（13 语种/方言组）**：
  - 普通话多说话人录音棚（`AISHELL-3`）：4,000 条（3.638 h）
  - 中文方言与口音（`KeSpeech` 八大方言 1,600 条 + 粤语 `FLEURS yue` 400 条 + 台湾国语 400 条 + 上海话吴语 400 条）：2,800 条（4.520 h）
  - 英语录音棚（`LibriTTS-R`）：2,000 条（3.292 h）
  - 跨语种音素多样性（`FLEURS` 日/韩/法/西/德各 240 条）：1,200 条（3.092 h）
  - 情绪/语气发声（`Expresso`，不含 `whisper`）：1,000 条（1.038 h）
  - 多口音英语（`VCTK` 仅 `mic1`）：1,000 条（0.965 h）
- **声学抽检验收（120 对跨全分片解码）**：0 样本对齐误差、`Clean HF(>1kHz)=0.158 / Voiced=0.584` vs `Whisper HF(>1kHz)=0.674 / Voiced=0.038`，所有 12 分片 SHA-256 校验通过（详见证于 [`manifests/pseudo_whisper_v1_summary.json`](manifests/pseudo_whisper_v1_summary.json)）。

---

## 5. 新对话窗口一键恢复指南（New-Session Recovery Runbook）

每次在本项目中新开对话窗口，云端 VM 会自动克隆 GitHub 仓库到 `/home/antigravity/sharmt1411/voice-enhancement`。按以下 4 步即可在 ~1 分钟内完整恢复推理、训练与 Web 测试环境（无需重训模型）：

### Step 1：创建 Python 虚拟环境并安装依赖
```bash
cd /home/antigravity/sharmt1411/voice-enhancement
uv venv /home/antigravity/.venv_larynx --python 3.12
uv pip install --python /home/antigravity/.venv_larynx/bin/python \
  torch torchaudio --index-url https://download.pytorch.org/whl/cpu
uv pip install --python /home/antigravity/.venv_larynx/bin/python \
  -r requirements.txt fastapi uvicorn python-multipart pyworld librosa "setuptools<81"
```

### Step 2：从 Google Drive 秒速拉回 245 MB 权重与域外测试音频
```bash
mkdir -p /home/antigravity/sharmt1411/voice-enhancement/checkpoints
gdrive readonly ls 1ctmF2AF8ZCKXFnRIAkY-9KYLM36-W_Ws --json | \
  jq -r '.[] | "\(.id) \(.name)"' | while read -r fid fname; do
    gdrive readonly download "$fid" --out "/home/antigravity/sharmt1411/voice-enhancement/checkpoints/$fname"
  done
# 拉回真实手机实录域外评估音频（严禁用于训练，仅作评估与 Web 测试台样例）
gdrive readonly download 1caInWTrDK48akSYYSL0_GhvDfNfWMNik \
  --out "/home/antigravity/sharmt1411/voice-enhancement/dataset/周六 10点41分.mp3"
# 如需在本地 VM 拉取 pseudo_whisper_v1 全量 2.72 GB 数据集（12 个 .tar 分片 + 清单）：
# mkdir -p /home/antigravity/pseudo_whisper_v1
# gdrive readonly ls 1HrNrnlNLObzHS4fwkiSGfbIhvk99yubP --json | \
#   jq -r '.[] | "\(.id) \(.name)"' | while read -r fid fname; do
#     gdrive readonly download "$fid" --out "/home/antigravity/pseudo_whisper_v1/$fname"
#   done
```

### Step 3：验证真流式引擎（确认 `RTF < 1.0` 且 `diff = 0 smp`）
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/antigravity/.venv_larynx/bin/python test_larynx_stream.py --mode quality --chunk_ms 256
```

### Step 4：启动 Web 测试台（如需公网访问则挂 Cloudflare Quick Tunnel）
```bash
# 1) 启动 FastAPI 后端（务必 IsDaemon: true）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/antigravity/.venv_larynx/bin/uvicorn web_app.app:app --host 0.0.0.0 --port 8000

# 2) 如需公网 HTTPS 链接（支持浏览器麦克风录音）
mkdir -p /home/antigravity/.local/bin
curl -fsSL -o /home/antigravity/.local/bin/cloudflared \
  https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
chmod +x /home/antigravity/.local/bin/cloudflared
/home/antigravity/.local/bin/cloudflared tunnel --url http://127.0.0.1:8000 --protocol http2 --no-autoupdate
```

### Step 5（涉及训练必须前置执行）：Colab GPU 免重复授权启动与方案 A 数据中转

> 已实测跑通（`google-colab-cli==0.8.1` + `keyrings-alt==5.0.2` + `Tesla T4 15360 MiB`）。
> 项目已配置开机脚本 `/home/antigravity/env-setup.sh`（随 Antigravity 项目持久保存，不进 Git），并在安全凭据中配置了环境变量 `COLAB_OAUTH_TOKEN_B64`。只要任务涉及 GPU 训练或特征提取，Agent 应先加载 `colab-operator` 技能，按以下流程执行：

#### 5.1 校验 Colab CLI 与凭据已自动就绪（0 浏览器授权）
```bash
# env-setup.sh 已自动安装 colab CLI 并将 /home/antigravity/.local/bin 加入 ~/.bashrc；
# 若 COLAB_OAUTH_TOKEN_B64 在运行时才注入，显式跑一次同步确保写入 PlaintextKeyring：
colab-sync-token
colab whoami   # 应直接显示 Email: tangluyang@foxmail.com，无需人工授权
```

#### 5.2 启动 T4 GPU 并按方案 A（VM 中转直传）传输代码/数据/产物（免 `drive.mount`）
```bash
# 1) 启动 GPU 实例（也可按配额选用 L4 / A100）
colab new -s train-t4 --gpu T4

# 2) 从 Google Drive 拉取所需权重或合成数据包到当前 VM（gdrive 已免登录）
#    gdrive readonly download <FILE_ID> --out /tmp/data_pack.tar

# 3) 将代码/数据直接推送到 Colab 本地 SSD /content/（比 Drive FUSE 快一个数量级且免二次授权）
#    小文件/单包：colab upload -s train-t4 /tmp/data_pack.tar /content/data_pack.tar
#    整个工作目录打包直传：
tar -czf /tmp/work_bundle.tar.gz -C /home/antigravity/sharmt1411/voice-enhancement src scripts dataset
colab upload -s train-t4 /tmp/work_bundle.tar.gz /content/work_bundle.tar.gz
echo '!mkdir -p /content/work && tar -xzf /content/work_bundle.tar.gz -C /content/work' | colab exec -s train-t4

# 4) 在 Colab GPU 执行训练脚本
#    colab exec -s train-t4 -f scripts/train_on_colab.py

# 5) 将训练产物拉回当前 VM，再通过 gdrive 存档到 Google Drive（checkpoints Folder ID: 1ctmF2AF8ZCKXFnRIAkY-9KYLM36-W_Ws）
#    colab download -s train-t4 /content/work/checkpoints/new_model.pt /tmp/new_model.pt
#    gdrive mutate upload /tmp/new_model.pt --parent 1ctmF2AF8ZCKXFnRIAkY-9KYLM36-W_Ws
```

#### 5.3 训练/验证完毕立即释放实例（严禁遗漏）
```bash
colab stop -s train-t4
colab sessions   # 必须确认输出: [colab] No active sessions found on server.
```

#### 5.4 兜底流程（仅当 `COLAB_OAUTH_TOKEN_B64` 失效/缺失或确需 `drive.mount` 时使用）
- **CLI 重新授权**：运行 `PYTHONUNBUFFERED=1 /home/antigravity/.local/bin/colab sessions`，将打印的 OAuth2 链接发给用户（使用 `tangluyang@foxmail.com`），收到 `authorization code` 后通过 `manage_task(send_input)` 写入；完成后可重新导出 base64 更新 `COLAB_OAUTH_TOKEN_B64`。
- **可选挂载 Drive（仅超大数据集确需直挂 `/content/drive/MyDrive/Colab/voice-enhancement/datasets/pseudo_whisper/pseudo_whisper_v1` 时）**：运行 `BROWSER=/bin/true PYTHONUNBUFFERED=1 /home/antigravity/.local/bin/colab drivemount -s train-t4 /content/drive`，引导用户打开 `authorize-for-drive-credentials-ephem` 链接点允许后发送 `\n`；若超过 `drive.mount` 默认 120s 超时而报 `ValueError: mount failed`，因 `Credentials propagated` 已生效，直接重跑同一条 `colab drivemount` 命令即可在 ~15s 内免二次授权挂载成功。


