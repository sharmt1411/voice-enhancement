# Voice-Enhancement Engineering Lessons

> 项目实战经验沉淀：针对本地 CPU 端侧流式气音（Whispered Speech）转自然正常人声系统。

---

## 1. 模型与声学架构选型

1. **连续声学模型优于离散低码率编解码声码器**
   - `Piper (VITS)`、`Matcha-Baker`、`Kokoro`、`ZipVoice` 及基于 12Hz 离散 `SpeechTokenizer` 的 `Qwen3-TTS (0.6B / 1.7B)` 在客观盲评中普遍停留在 `3.0–3.9` 区间，容易在高频清音、元音延续处暴露机械颗粒感、金属电音或呼吸气流残噪。
   - **`Fun-CosyVoice3-0.5B-2512`（25Hz FSQ + 10 步 Flow Matching DiT + 连续 FP32 HiFi-GAN @ 24kHz）** 从底层声学重构上消除了离散码本量化失真，配合高质量真人参考音频可直接达到 `4.1–4.4 / 5.0` 自然度。
2. **绝不对 Flow Matching (`DiT`) 做全量 INT8 动态量化**
   - 对 `CosyVoice3` 的 `llm` 和 `flow` 同时启用 `torch.ao.quantization.quantize_dynamic(..., qint8)` 虽然能将 RTF 从 `8–16` 降至 `~3.3`，但会破坏连续 Mel 预测精度与 LLM 句尾 EOS 边界，造成提示音泄漏、截字及严重闷糊颗粒失真（盲评直接跌至 `2.6–2.8`）。
   - 正确做法：保持 **`bfloat16`**（利用 `avx512_bf16`）运行 `llm` 与 `flow`（`n_timesteps=10`），vocoder `hift` 保持 **`float32`**。

---

## 2. 参考音色（Zero-Shot Prompt）比后处理 DSP 更决定上限

1. **不要试图用重度 EQ / 激励器 / 人工底噪“挽救”沉闷声线**
   - 经多次对照盲评验证：对 HiFi-GAN 直出波形叠加 `tanh` 非线性高频激励器（导致“滋滋/嗡嗡”谐波失真，评分跌至 `3.2`）、IIR 高通/低架均衡器（引入轻微相位涂抹与盒音 `3.6–3.8`）、`-68dB ~ -76dB` 人工高斯底噪（引发闷罐混响感 `3.3`）以及首尾死静音补零块（造成“噪声门门限截断感”），都会**拉低**最终自然度。
   - 保持 **HiFi-GAN 原生相位直出 + 仅做峰值归一化（`0.88`）** 表现最稳。
2. **严格核验参考音频的性别、频谱与起音干净度**
   - **不可盲信第三方整理索引的性别标签**：例如部分衍生索引将 `AISHELL-3` 的 `SSB0080` / `SSB0033` / `SSB0122` 误标为男声；必须对照官方 `spk-info.txt` 并实际试听核验。
   - **优先保证 1.2–3.5kHz 临场语音频段能量，避开剧烈吸气起音**：
     - 跨语言英文男声参考（`cross_lingual_prompt.wav`, 22kHz）普通话容易带朗读腔；
     - 戏剧演播片段（如 `voice_07.wav`）起音带重吸气，会被模型稳定克隆成句首喷气杂音；
     - 低高频录音棚样本（如 `SSB0273` 的 `1.2–3.5kHz` 仅占 `2.6%`）容易被盲评扣“发闷/带宽受限”；
     - 最终选定 `AISHELL-3` 北方真男声 `SSB02610003.wav`（`male_aishell_261`，44.1kHz，`1.2–3.5kHz` 占比 `20.0%`，起音干净无喘息）和 24kHz 真女声 `zero_shot_prompt.wav`（`female_studio`），配合 `seed=2025` 与从容语速（男 `0.95` / 女 `0.94`）。

---

## 3. 低内存 CPU 边缘部署与持久化规范

1. **防止 7.8 GiB 无 Swap 环境加载 OOM (`exit code 137`)**
   - `CosyVoice3` 原生 FP32 加载会在初始化阶段同时持有 `CosyVoice-BlankEN`、全量 `llm.pt`/`flow.pt` 字典与约 925MB `speech_tokenizer_v3.onnx`，峰值突破 7 GiB 触发 OOM。
   - 解决组合拳：
     1. 离线提前提取参考说话人的特征（文本 token、语音 token、梅尔谱、声纹向量）并保存为 `pretrained_models/Fun-CosyVoice3-0.5B/spk2info.pt`；
     2. 推理 Worker（`src_v2/cosy3_server.py`）检测到 `spk2info.pt` 时直接跳过初始化 `onnxruntime.InferenceSession`，省下 ~1 GB 内存；
     3. 模型权重采用 `torch.load(..., mmap=True, weights_only=True)` + `load_state_dict(..., assign=True)` 零拷贝加载，随即 `.to(torch.bfloat16)` 并调用 `gc.collect()` 与 `libc.malloc_trim(0)`；
     4. 通过虚拟模块桩跳过未使用的训练依赖（`lightning`, `pyarrow`, `pyworld`, `wetext`, `matplotlib` 等；注意不要 stub `tensorboard`，以免干扰 `diffusers` 检测 `find_spec`）。
2. **禁止依赖 `/tmp` 存放运行时环境或源码**
   - 容器重启/超时重连会清空 `/tmp`。推理虚拟环境必须持久安装于项目目录 `.cosy_env`（使用 CPU 版 `torch==2.5.1+cpu` + `transformers==4.51.3`，安装后执行 `uv cache clean`，严防误装 3.9GB CUDA `nvidia-*` 轮子占满 `/dev/vdb`），CosyVoice 核心源码打包于 `third_party/cosyvoice_pkg/`。
3. **沙箱代理与本地 HTTP 通信**
   - 沙箱环境中 `HTTP_PROXY` / `HTTPS_PROXY` 默认开启，Python `urllib` 请求本地 TTS Worker（`127.0.0.1`）必须使用 `urllib.request.build_opener(urllib.request.ProxyHandler({}))` 绕过代理；`curl` 测本地服务必须带 `--noproxy 127.0.0.1`。

---

## 4. 流式转写、标点韵律与验收规范

1. **流式 VAD + 中文标点规整决定最终语调**
   - 气音 ASR（Whisper Base）常出现口吃重复字或中文词间多余空格，若直接喂给 TTS 会造成停顿生硬与平调朗读感。
   - 通过 [`_polish_mandarin_punctuation`](src_v2/stream_infer.py#L69) 清理 `你是能不能` 等口吃并去除 CJK 间冗余空格、补全疑问标点（`？`），可在整轮合成时自动激发自然的疑问上扬语调。
2. **多模态零上下文盲评是唯一可靠的自然度门禁**
   - 频谱百分比、RMS 或常规客观指标无法替代听觉感知；不同文件名或随机种子也会引起一定波动。
   - 任何修改后都必须**亲自通过 `view_file` 试听**，并对最终交付文件路径（如 `dataset/user_output_stream_male.wav`）触发**零上下文、仅告知路径、要求客观打分 1.0–5.0** 的独立 `research` subagent 验证，严格满足 `> 4.0 / 5.0`（本轮最终连续通过 `4.1 / 4.1 / 4.2`）。


---

## 5. 【重要方向修正 2026-11-23】软件版人工喉（回归音频直转与真正实时）

> **踩坑总结：此前 `Whisper ASR + CosyVoice3 TTS` 路线为什么跑偏了？**

1. **语言/方言盲区（根本性缺陷）**：
   - 基于 ASR（如 Whisper / FunASR）转文字再 TTS 合成，只能工作在识别器支持的语言（如标准普通话、英语）内；一旦用户说**方言、地方口音、生僻音节、拟声词或非语言发声**，ASR 环节直接丢失全部信息，TTS 也无法发出对应声音，完全不符合“**所有发声通用**”的目标。
   - 依赖正则修文本（如修复 `你是能不能`）更是典型的文字层补丁，治标不治本。
2. **假流式与高延迟**：
   - 回合结束再整句 TTS 属于非流式延迟，且百兆/五百兆参数 LLM+DiT 在端侧 CPU 上 `RTF ≈ 5.7–6.4`，无法做到人工喉所需的实时同步发声。
3. **后续必须坚持的正确技术方向（Software Artificial Larynx）**：
   - **纯音频输入 → 音频输出（`Audio -> Audio`）**：完全跳过文本表示与语言依赖。
   - **实时性底线**：因果小窗流式处理，目标端侧 CPU **`RTF < 1.0`**。
   - **声学物理优先路线**：不强求重型生成大模型，优先深入分析“气音/无喉音 vs 正常有声语音”的**频谱与激励源差异**（共有的声道共振峰共振包络 vs 缺失的基频 F0 周期性声门脉冲与谐波结构），通过**定向补充基频 F0 / 混合激励（Mixed Excitation）重构 / 因果特征检索与轻量级因果声码器**实现实时发声恢复。
   - 重点复用并改造仓库中**既有效果不错的离线直转基线**（如 kNN 特征匹配、声学直连管线）向低延迟因果实时演化。
