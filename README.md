# 软件版人工喉 (Software Artificial Larynx)

面向无喉人士、发声障碍者及静音耳语场景的**纯音频低延迟流式声音转换系统（`Audio -> Audio`）**。

- **零文本瓶颈（严禁 ASR → TTS）**：全程不依赖语音识别、文本转写或语言分词，理论兼容任意语言、方言、语气词与非语言发声。
- **真正逐块流式（`process_chunk` + `flush`）**：消除旧版“末尾整句非因果 `Vocos.decode` / 后处理”及旧版 `Yunyang` TTS 记忆码本 + 单向 Viterbi 复读问题。
- **零 train/test 滑窗偏移**：训练端与流式推理端采用完全一致的 `L=300ms, R=60ms` 滑窗与帧中心对齐公式（端到端串行算法前瞻共 `12` 帧 = `128 ms`：`64 ms` SSL RLA + `64 ms` Vocos OLA/RLA）。

---

## 核心架构

1. **滑窗截断自监督编码器（`src/stream_larynx.py`）**：
   - `quality`（默认，并行双线程）：`microsoft/wavlm-base-plus` 前 6 层 + `ntu-spml/distilhubert`（2 层），半密度码本（`cb_stride=2`，24,956 帧）
   - `balanced`：`ntu-spml/distilhubert`（2 层），全量码本（49,912 帧）
   - `fast`：`ntu-spml/distilhubert`（2 层），半密度码本，支持 `100ms` 小块实时
   - `multilingual`：`utter-project/mHuBERT-147` 前 6 层（147 语种预训练），全量码本
2. **因果联合映射网络 `FastCausalMemF0Net`（`src/larynx_models.py`）**：
   - 纯因果膨胀门控 WaveNet（`Conv1d(groups=1)`，感受野 37 帧 ≈ 395ms，约 5.1MB）；
   - 同时预测归一化目标空间检索向量、`log F0` 与清浊音概率 `UV`；不依赖 Mel 输入，降低手机麦克风频响倾斜影响。
3. **F0 相干 + 基频连续 Soft-kNN 检索**：
   - 先用 `top-256` 向量化预筛选，再结合当前预测 `F0` 谐波相干惩罚（`lam_f0`）与上一帧因果基频连续性（`prev_f0_lam`）检索真人 `Vocos` Mel 帧并加权合成。
4. **增量 `Vocos` 24kHz 解码 + 有状态因果 DSP**：
   - `24` 帧左上下文 + `4` 帧（`42.7ms`）Hann 交叉淡化 + `2` 帧（`21.3ms`）前瞻；
   - 跨块有状态 45Hz 高通滤波、1-pole 因果 RMS 静音门控及软限幅，输出与输入严格逐样本对齐（`diff = 0 smp`）。

---

## 实测性能与诚实评测（4 vCPU @ 2.0GHz，无泄露切分）

> 数据切分：`dataset/aidataset/audio_{breath,normal}_{1,2,3}.wav` 经互相关对齐（修正 `-11/-12` 帧固定延迟），排除 Pair 1 `[16s..28s]`（含 `audio_breath_9.wav`）作为验证/测试隔离；`周六 10点41分.mp3` 为完全未见的手机实录耳语。

### 1. 真流式实时率与接缝指标

| 模式 | 编码器 | 码本密度 | 分块 | 平均 RTF | 样本误差 | 接缝二阶导 p95 / max（相对内部） |
|---|---|---:|---:|---:|---:|---:|
| **`quality`** | `wlbp6 + dh2` | 24,956 (`stride=2`) | `256ms` | **`0.890`** (`0.852–0.956`) | `0 smp` | `0.87x / 0.11x`（`audio_breath_9`） |
| **`balanced`** | `dh2` | 49,912 (`stride=1`) | `200ms` | **`0.589`** (`0.585–0.613`) | `0 smp` | `0.53x–1.20x / 0.05x–0.19x` |
| **`multilingual`** | `mh6` | 49,912 (`stride=1`) | `200ms` | **`0.718`** (`0.706–0.732`) | `0 smp` | `0.69x–2.40x / 0.07x–0.39x` |
| **`fast`** | `dh2` | 24,956 (`stride=2`) | `100ms` | **`0.921`** (`0.910–0.931`) | `0 smp` | `0.92x–1.36x / 0.11x–0.31x` |

*(注：旧版默认 `num_threads=4` 在 KVM 4 核上存在严重 OpenMP 争用，实测 `RTF=3.5–6.4`；新版按模式自动设置 `threads=1`（并行双编码器）或 `threads=2`（单编码器）。)*

### 2. 客观声学指标（对比旧版无泄露基线）

| 测试样本 | 系统 | `UTMOS` | `HNR` | `MCD` | `MelL1` | `F0_r` | `UV` | `sil_rms` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pair3`（留出 15s） | 旧版基线 (`WavLM L11 + Viterbi`) | `1.57` | `9.8 dB` | `106.37` | `2.324` | `+0.044` | `61.5%` | — |
| `pair3`（留出 15s） | **新版真流式 (`quality`, 256ms)** | **`2.21`** | **`11.2 dB`** | **`43.51`** | **`0.832`** | **`+0.592`** | **`90.5%`** | **`0.00006`** |
| `pair3`（留出 15s） | 参考上限 (`Vocos` 拷贝合成 / 真人原声) | `2.69 / 2.92` | `10.1 dB` | `9.77 / —` | `0.419 / —` | `+0.970 / —` | `95.6% / —` | — |
| `1041`（未见手机耳语） | **新版真流式 (`quality`, 256ms)** | **`2.13`** | **`11.2 dB`** | — | — | — | — | **`0.00003`** |
| `breath9`（留出 3.4s） | **新版真流式 (`quality`, 256ms)** | **`2.65`** | **`11.0 dB`** | — | — | — | — | — |
| `eng`（合成英文耳语） | **新版真流式 (`quality`, 256ms)** | `1.78` | `11.3 dB` | — | — | — | — | `0.00024` |

*(注：若在整句离线长上下文下运行双编码器 `mHuBERT-147 L6 + WavLM-base+ L6` F0 相干 Soft-kNN，平均 `UTMOS` 可达 `2.853`（`1041=2.79, pair3=2.41, breath9=3.19, eng=3.02`，`MCD=39.6, F0_r=+0.618`）。)*

### 3. 乱序双盲独立 Subagent 评测（无上下文 `research` subagent）

将旧版基线、新版真流式输出及真人参考锚点混洗为匿名文件 `sample_01.wav`–`sample_09.wav` 进行严格盲评（注：当前 `view_file` 音频通道返回带时间戳的转写文本流，以下评分基于转写准确度、缺字与连贯性）：

| 样本组 | 旧版基线 (可懂度/流畅度) | 新版 `quality` 真流式 (可懂度/流畅度) | 新版 `balanced` | 盲评观察 |
|---|---:|---:|---:|---|
| **`1041` 未见手机耳语** | `1.5 / 2.0` | **`3.8 / 4.0`** | — | 整句结构清晰可读；`你` 声母 `n-` 轻微弱化为 `以` |
| **`breath9` 留出句** | `2.8 / 2.5` | **`5.0 / 5.0`** | **`4.0 / 4.0`** | **`quality` 一字不差还原“乌鸦看见旁边有许多小石子”** |
| **`pair3` 留出 15s** | `1.2 / 1.8` | **`2.2 / 2.5`** | — | 节奏完整保留，大幅优于旧版乱码；部分辅音仍软化（真人参考 `4.8 / 4.8`） |
| **`eng` 合成英文耳语** | — | `1.0 / 1.0` | — | **诚实局限**：仅约 8.9 分钟单人中文配对数据，短窗跨语种泛化仍受限 |

### 已知局限与后续改进方向

- 训练数据仅含 ~8.9 分钟单一中文男声配对录音（且真人原声 `UTMOS=2.92`、`HNR=10.1dB`），限制了跨语种英语/女声及快速辅音起音上限；扩大多语种/多音色真实耳语配对数据或使用伪耳语预训练后再微调，有望进一步拉升音质与辅音清晰度。
- 旧版仓库脚本（`build_clean_yunyang_codebook.py`、`build_full_studio_dataset.py`、`test_clean_yunyang.py`、`test_yunyang_studio_warm.py`）仅作历史记录保留，不再作为主线方案。

---

## 快速上手

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 构建权重与码本（本地可完全复现）

> `checkpoints/*.pt` 已在 `.gitignore` 中忽略。首次在新环境克隆仓库后执行：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/build_larynx.py --encoders wlbp6 dh2 mh6
```

### 3. 运行真流式基准测试

```bash
python3 test_larynx_stream.py --mode quality --chunk_ms 256
# 或：
python3 test_larynx_stream.py --mode balanced --chunk_ms 200
python3 test_larynx_stream.py --mode fast --chunk_ms 100
python3 test_larynx_stream.py --mode multilingual --chunk_ms 200
```

### 4. Python 实时流式 API

```python
from src.stream_larynx import StreamingArtificialLarynx

larynx = StreamingArtificialLarynx(mode="quality")
larynx.reset()

# 麦克风逐块输入（24kHz float32 numpy 数组）
for chunk_24k in mic_chunks:
    out_chunk = larynx.process_chunk(chunk_24k)
    play(out_chunk)
tail = larynx.flush()
play(tail)
larynx.close()

# 或直接流式转换文件
out_path, rtf, avg_lat_ms = larynx.process_file_streaming(
    "dataset/audio_breath_9.wav", "larynx_stream_output9.wav", chunk_len_ms=256
)
```

---

## 大规模伪气声预训练数据集（`pseudo_whisper_v1`）

为突破单说话人 8.9 分钟真实录音的跨语种、跨方言与多音色泛化上限，项目已基于物理标定反向伪气声合成器构建并上传 **`pseudo_whisper_v1`**（Google Drive Folder ID: `1HrNrnlNLObzHS4fwkiSGfbIhvk99yubP`）：

- **规模**：**12,000 条** 0 ms 严格逐样本对齐配对（11,000 训练 / 15.193 h + 1,000 说话人隔离验证 / 1.351 h），共 **16.544 小时 / 558.4 万 Vocos 帧**，打包为 12 个无损 24 kHz FLAC WebDataset `.tar` 分片（共 2.721 GB）。
- **域随机化配比**：`40.12% world_whisper` + `39.84% lpc_whisper` + `20.04% phone_whisper`，每条独立随机化声道共振峰偏移、带宽阻尼、高通截止、预加重及手机带通/AGC/底噪。
- **六大声学域**：普通话多说话人（`AISHELL-3` 4,000 条）、中文八大方言+粤语+吴语+台语（2,800 条）、英语录音棚（`LibriTTS-R` 2,000 条）、多口音英语（`VCTK` 1,000 条）、情绪/语气发声（`Expresso` 剔除 `whisper` 后 1,000 条）、跨语种日/韩/法/西/德（`FLEURS` 1,200 条）。
- **清单与复现**：完整元信息、SHA-256 与 Drive File ID 见 [`manifests/pseudo_whisper_v1_summary.json`](manifests/pseudo_whisper_v1_summary.json) 与 [`manifests/pseudo_whisper_v1_manifest.jsonl.gz`](manifests/pseudo_whisper_v1_manifest.jsonl.gz)。

---

## 目录结构

```
├── scripts/
│   ├── build_larynx.py                 # 无泄露对齐、滑窗特征提取与两阶段 F0 相干 Soft-kNN 训练导出
│   ├── pseudo_whisper.py               # 物理标定反向伪气声合成器（world / lpc / phone + 域随机化）
│   ├── build_pseudo_whisper_dataset.py # 多语种/多方言大规模伪气声 WebDataset 分片构建器
│   └── verify_pseudo_whisper_dataset.py# SHA-256、防说话人泄露与 0 样本对齐声学校验器
├── manifests/
│   ├── pseudo_whisper_v1_summary.json  # pseudo_whisper_v1 统计、SHA-256 与 Google Drive File ID 索引
│   └── pseudo_whisper_v1_manifest.jsonl.gz # 12,000 条样本全量元数据与随机合成参数清单
├── src/
│   ├── larynx_models.py                # FastCausalMemF0Net 严格因果膨胀门控网络
│   └── stream_larynx.py                # 逐块流式引擎（process_chunk / flush / process_file_streaming）
├── test_larynx_stream.py               # 端到端真流式 RTF、样本对齐与接缝爆音校验
├── checkpoints/                        # 由 build_larynx.py 生成（gitignored）
├── dataset/                            # 真实配对耳语/正常声学基准数据
└── requirements.txt                    # 兼容 PyTorch 2.x 的依赖版本约束
```
