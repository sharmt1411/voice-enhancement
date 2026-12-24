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
4. **已验证的真流式基线（v2 Zero-Gap Streaming）**：
   - 已彻底废除旧版 Edge-TTS 记忆码本 + 单向 Viterbi + 非因果整句 Vocos 解码；
   - 当前主线为 **Zero-Gap 滑窗截断 SSL（`L=300ms, R=60ms`，复用 Vocos 64ms OLA 零额外延迟）+ 严格因果 `FastCausalMemF0Net`（5.1 MB）+ F0 相干/基频连续 Soft-kNN + 增量 Vocos 24kHz Hann OLA + 有状态因果 DSP**。

---

## 2. 仓库代码导览

- **核心实时流式引擎与模型（当前主线）**：
  - `src/larynx_models.py`：`FastCausalMemF0Net`（纯因果 `Conv1d(groups=1)` 膨胀门控 WaveNet，感受野 37 帧 ≈ 395ms，联合预测 768-d 目标检索向量 + `log F0` + `UV`）
  - `src/stream_larynx.py`：`StreamingArtificialLarynx`（真逐块接口 `process_chunk()` + `flush()` + `process_file_streaming()`，支持 `quality` / `balanced` / `fast` / `multilingual` 四种模式，输入输出严格 `diff = 0 smp`）
  - `scripts/build_larynx.py`：无泄露互相关对齐（修正 `-11/-12` 帧漂移，隔离 Pair 1 `[16s..28s]`）、`L=300ms/R=60ms` 滑窗特征提取、两阶段 F0 相干 Soft-kNN 训练与 `fp16` 码本/权重导出
  - `scripts/pseudo_whisper.py`：物理标定反向伪气声合成器（`Normal -> Pseudo-Whisper`，0ms 天然对齐，含 `world_whisper`、`lpc_whisper`、`phone_whisper` 三种模式；大规模训练推荐按 **40% WORLD + 40% LPC + 20% Phone Mix** 多视图域随机化扩充输入，目标码本不重复存）
  - `test_larynx_stream.py`：端到端真流式基准测试（校验 `RTF < 1.0`、精确样本对齐、接缝二阶导爆音率）
- **Web 实时测试台**：
  - `web_app/app.py` + `web_app/static/{index.html,styles.css,app.js}`（FastAPI，支持内置样例、上传音频、浏览器麦克风录音、模式/步长切换、双波形 A/B 试听对照与实时 RTF 遥测）
- **配套真实对照数据（已随 Git 仓库托管，共 210 MB）**：
  - `dataset/aidataset/audio_breath_{1,2,3}.wav` vs `dataset/aidataset/audio_normal_{1,2,3}.wav`（有效配对 ~8.9 分钟，49,912 帧）
  - `dataset/audio_breath_9.wav` vs `dataset/audio_normal_9.wav`（3.44s 留出测试句）
  - `dataset/周六 10点41分.mp3`（~5.9s 完全未见手机实录耳语）
- **历史脚本（仅供参考，不再作为主线）**：
  - `build_clean_yunyang_codebook.py` / `build_full_studio_dataset.py` / `test_clean_yunyang.py` / `test_yunyang_studio_warm.py`

---

## 3. 工程与验证规范

- **经验记录**：历史工程细节与排坑记录见 [lessons.md](lessons.md)（其中历史 CosyVoice3 / ASR-TTS 仅作为旧过渡方案的参考教训保留，不得再作为新主线方向）。
- **CPU OpenMP 线程硬约束（极其重要）**：
  - 在 4 vCPU KVM 环境下，PyTorch 默认 `num_threads=4` 会触发严重 OpenMP 自旋锁争用（`RTF` 飙升至 `3.5–6.4`）。
  - 训练与启动 Web 服务/推理时必须设置 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`（`StreamingArtificialLarynx` 内部亦按模式自动锁定 `threads=1` 双路并行 / `threads=2` 单路）。
- **Colab 算力加速与实例释放规范**：
  - 允许使用 `colab-cli` 或 Google Colab 挂载 Drive 进行 GPU 加速训练（尤其是大规模合成伪气声数据集 Stage 1 预训练 + Stage 2 真实微调）；
  - **训练完毕后必须立即释放/关闭 Colab 实例**，避免配额持续消耗。
  - 使用 `uv tool install --with keyrings.alt google-colab-cli`（auth.py / runtime.py），确保 `jupyter-kernel-client==0.9.0`、`websocket-client==1.9.2` 兼容，并且无桌面环境下 `keyring` 能正常持久化 OAuth2 token。
- **必须先用真实声学/听觉指标闭环验收**：
  1. **真流式时延**：逐块处理接口必须验证块对齐（`diff = 0 smp`）及端到端 **`RTF < 1.0`**；
  2. **语言无关性**：验证过程不得依赖文本转写纠正或语言特定分词规则；
  3. **多模态独立盲评**：每次输出必须先经 `view_file` 试听，并通过无上下文独立 `research` subagent 检查自然度、清晰度及是否仍残留破音/卡顿/气音撕裂。

---

## 4. 远端资产与 Google Drive 目录结构（防跨会话丢失）

> **双轨同步原则**：
> - **GitHub (`sharmt1411/voice-enhancement`, `main` 分支)**：存放所有代码、脚本、`web_app/`、`AGENTS.md`、依赖清单与现有 210 MB 真实基准数据；**严禁提交 `checkpoints/*.pt` 或 GB 级合成音频**。
> - **Google Drive (`tangluyang@foxmail.com`)**：存放模型权重、码本、大规模合成数据集与特征缓存；已将 `Colab/voice-enhancement/` 挂载到本项目资源，**新窗口与 Colab GPU 双端共享**。

### Google Drive 远端目录树与 Folder ID

```text
My Drive/Colab/ (ID: 1DTKAMJ6j-xAwQlmdNxUYAoh2d9ydlSFJ)
└── voice-enhancement/ (ID: 1L99nBBYHFzlUdjvacYAf-qF-6BMPW9VF)  [已挂载为项目资源]
    ├── checkpoints/ (ID: 1ctmF2AF8ZCKXFnRIAkY-9KYLM36-W_Ws)   # 当前已备份 7 个权重/码本，共 245 MB
    │   ├── larynx_codebook_meta.pt (ID: 1ZDOyZyhaaO4-WDmIrzRKy5jrPh_rWTxX, 9.7 MB)
    │   ├── larynx_cb_wlbp6.pt      (ID: 1riO-ShalxTHE-0fNw94o7FMHmPB4tJyJ, 73.1 MB)
    │   ├── larynx_cb_dh2.pt        (ID: 1MZSV8qkIw_yvbgXDsvHcUqNin3mgqtbA, 73.1 MB)
    │   ├── larynx_cb_mh6.pt        (ID: 1E2UcB4ivAX65ZdjmuAJoVIvpYOMx91jA, 73.1 MB)
    │   ├── larynx_net_wlbp6.pt     (ID: 1CMlQlO9LwnJxbW9yvw6lw6HNozkkRbjN, 5.1 MB)
    │   ├── larynx_net_dh2.pt       (ID: 1poNOyhCuGR_9ixAS5sdPhafpFOVc4Sf8, 5.1 MB)
    │   └── larynx_net_mh6.pt       (ID: 1rpWxbaQC_8xlEbACrBaDcd0BIVRg941p, 5.1 MB)
    ├── datasets/ (ID: 1xFExBoVrRa4qHpvjmebCbyUFVQE1g0QX)
    │   ├── eval_real/ (ID: 1OiCENF4EhTTkdS8B1OUcx_1JpUExHSem)       # 真实域外评估音频（严禁进入训练集/码本）
    │   │   └── 周六 10点41分.mp3 (ID: 1caInWTrDK48akSYYSL0_GhvDfNfWMNik, 92.5 KB)  # ~5.9s 手机实录未见气声，专用于域外泛化评估与盲听验收
    │   ├── raw_clean/ (ID: 1VdoiwA6GyJau94Q-BNUY4pecnEgXawJg)       # 开源干净正常声源（如 AISHELL-3 / LibriTTS 子集）
    │   └── pseudo_whisper/ (ID: 1JwjB2qCmZOfjri8A59YkYYkIFUGyHqzr)  # 合成伪气声配对集（务必用 FLAC + .tar 分片存储）
    └── feats_cache/ (ID: 1afu8lcUm23C5hW8OAKU1U5cDcIvkw2Wa)         # 预提取滑窗 SSL 特征缓存（Colab 重训免重复提特征）
```

> **大规模合成数据存储规范**：向 `datasets/pseudo_whisper/` 存放数据时，避免散落数万个小 WAV 文件；建议统一转为无损 `FLAC` 并按每 1000 条打包为 `.tar` 分片，清单文件（`manifest.jsonl`）可随代码留存 Git。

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
  -r requirements.txt fastapi uvicorn python-multipart pyworld librosa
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

### Step 5（可选）：在 Google Colab GPU 上直接挂载复用
```python
from google.colab import drive
drive.mount('/content/drive')
DRIVE_ROOT = '/content/drive/MyDrive/Colab/voice-enhancement'
# 权重目录:   f'{DRIVE_ROOT}/checkpoints'
# 合成数据集: f'{DRIVE_ROOT}/datasets/pseudo_whisper'
# 特征缓存:   f'{DRIVE_ROOT}/feats_cache'
```
