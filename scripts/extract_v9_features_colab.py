"""
GPU-Batched Feature Extractor for Software Artificial Larynx v9 (Gen-2 Multi-Speaker Causal CFM).

Extracts exact streaming-matched (L=300ms, R=60ms, ch_f=24) sliding-window whisper SSL features
(`wlbp6`, `dh2`), whisper Vocos Mel (`w_mel` for AdaptiveTimbreNet), clean SSL targets (`c_wlbp6`,
`c_dh2`), target clean Vocos Mel (`mel`), Praat AC F0/UV, 24kHz PCM waveform (`wav.i16`), and
per-utterance `microsoft/wavlm-base-plus-sv` 512-d speaker embeddings from:
  1. `pseudo_whisper_v1` (11 train shards + 1 val shard, 12,000 pairs / 16.54h, 1,992 speakers)
  2. Real paired `aidataset` (`audio_{breath,normal}_{1,2,3}.wav`)

Also computes per-speaker centered clean SSL means (for speaker-invariant phonetic distillation),
global Mel standardization stats, and exports a curated `v9_studio_voice_bank.pt` + reference WAVs
of top verified real-human studio male & female speakers.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import parselmouth
from scipy.signal import correlate
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
import torchaudio
from transformers import AutoModel, WavLMForXVector, WavLMModel
from vocos import Vocos

SR = 24000
HOP = 256
SR_SSL = 16000
LEFT_CTX_MS = 300
RIGHT_CTX_MS = 60
CH_F = 24  # 256ms streaming chunk geometry

STUDIO_SOURCES = {
    "MatrixStudio/AISHELL-3",
    "parler-tts/libritts_r_filtered",
    "ylacombe/expresso",
    "sanchit-gandhi/vctk",
}
MIXED_SOURCES_PREFIXES = ("TwinkStart/KeSpeech", "google/fleurs:")


def get_is_studio(source: str) -> float:
    if source in STUDIO_SOURCES:
        return 1.0
    if any(source.startswith(p) for p in MIXED_SOURCES_PREFIXES):
        return 0.5
    return 0.0


def load_24k(path: str) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = soxr.resample(y, sr, SR).astype(np.float32)
    return y.astype(np.float32)


def align_pair(yb: np.ndarray, yn: np.ndarray, max_lag_frames: int = 40):
    nb = len(yb) // HOP
    nn_ = len(yn) // HOP
    eb = np.array([np.sqrt(np.mean(yb[i * HOP : (i + 1) * HOP] ** 2)) for i in range(nb)])
    en = np.array([np.sqrt(np.mean(yn[i * HOP : (i + 1) * HOP] ** 2)) for i in range(nn_)])
    eb = (eb - eb.mean()) / (eb.std() + 1e-6)
    en = (en - en.mean()) / (en.std() + 1e-6)
    corr = correlate(en, eb, mode="full")
    center = len(eb) - 1
    window = corr[center - max_lag_frames : center + max_lag_frames + 1]
    lag = int(np.argmax(window) - max_lag_frames)
    if lag > 0:
        yn = yn[lag * HOP :]
    elif lag < 0:
        yb = yb[(-lag) * HOP :]
    n = min(len(yb), len(yn)) // HOP * HOP
    return yb[:n], yn[:n], lag


def _extract_f0_worker(args):
    y_bytes, n_frames = args
    y = np.frombuffer(y_bytes, dtype=np.float32)
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=SR)
    dt = HOP / SR
    pitch = snd.to_pitch_ac(
        time_step=dt,
        pitch_floor=55,
        pitch_ceiling=420,
        silence_threshold=0.03,
        voicing_threshold=0.35,
    )
    t_grid = np.arange(n_frames) * dt + dt * 0.5
    f0 = np.nan_to_num([pitch.get_value_at_time(float(t)) for t in t_grid], nan=0.0).astype(np.float32)
    uv = (f0 > 0).astype(np.uint8)
    return f0, uv


@torch.no_grad()
def extract_ssl_sliding_batched(
    model,
    layer: int,
    wavs_24k: list[np.ndarray],
    n_frames_list: list[int],
    resampler_gpu,
    device: str,
    batch_size: int = 128,
) -> list[np.ndarray]:
    left_ctx_24k = int(round(LEFT_CTX_MS * SR / 1000.0)) // HOP * HOP
    right_ctx_frames = int(np.ceil(RIGHT_CTX_MS * SR / 1000.0 / HOP))
    right_ctx_24k = right_ctx_frames * HOP

    jobs = []
    outputs = [np.empty((nf, 768), dtype=np.float16) for nf in n_frames_list]
    for u_idx, (y, nf) in enumerate(zip(wavs_24k, n_frames_list)):
        n_samp = nf * HOP
        y_use = y[:n_samp]
        for s_f in range(0, nf, CH_F):
            e_f = min(nf, s_f + CH_F)
            n_new = e_f - s_f
            cur = s_f * HOP
            ls = max(0, cur - left_ctx_24k)
            re_ = min(n_samp, e_f * HOP + right_ctx_24k)
            win = y_use[ls:re_]
            left_off_16k = int(round((cur - ls) * SR_SSL / SR))
            jobs.append((len(win), u_idx, s_f, n_new, left_off_16k, win))

    # Group by exact length for fast zero-pad batching
    by_len = defaultdict(list)
    for j in jobs:
        by_len[j[0]].append(j)

    for wlen, group in by_len.items():
        for i in range(0, len(group), batch_size):
            sub = group[i : i + batch_size]
            arr = np.stack([g[5] for g in sub], axis=0)
            w24 = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
            w16 = resampler_gpu(w24)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                h = model(w16, output_hidden_states=True).hidden_states[layer]  # [B, Tw, 768]
            h = h.float()
            n_w = h.shape[1]
            for bi, (_, u_idx, s_f, n_new, loff, _) in enumerate(sub):
                t_out = (torch.arange(n_new, device=device).float() + 0.5) * HOP / SR * SR_SSL + loff
                pos = ((t_out - 200.0) / 320.0).clamp(0.0, max(0.0, float(n_w) - 1.0001))
                pl = pos.long()
                pw = (pos - pl.float()).unsqueeze(-1)
                pr = (pl + 1).clamp(max=n_w - 1)
                feat = h[bi, pl] * (1.0 - pw) + h[bi, pr] * pw
                outputs[u_idx][s_f : s_f + n_new] = feat.half().cpu().numpy()
    return outputs


@torch.no_grad()
def extract_ssl_full_batched(
    model,
    layer: int,
    wavs_24k: list[np.ndarray],
    n_frames_list: list[int],
    resampler_gpu,
    device: str,
    batch_size: int = 32,
) -> list[np.ndarray]:
    order = np.argsort(n_frames_list)
    outputs = [None] * len(wavs_24k)
    for i in range(0, len(order), batch_size):
        idxs = order[i : i + batch_size]
        max_len = max(n_frames_list[k] * HOP for k in idxs)
        buf = np.zeros((len(idxs), max_len), dtype=np.float32)
        lens_16k = []
        for bi, k in enumerate(idxs):
            n_s = n_frames_list[k] * HOP
            buf[bi, :n_s] = wavs_24k[k][:n_s]
            lens_16k.append(int(round(n_s * SR_SSL / SR)))
        w24 = torch.from_numpy(buf).to(device=device)
        w16 = resampler_gpu(w24)
        mask = torch.zeros(w16.shape, dtype=torch.long, device=device)
        for bi, l16 in enumerate(lens_16k):
            mask[bi, : min(l16, w16.shape[1])] = 1
        with torch.amp.autocast("cuda", dtype=torch.float16):
            h = model(w16, attention_mask=mask, output_hidden_states=True).hidden_states[layer]
        h = h.float()
        for bi, k in enumerate(idxs):
            nf = n_frames_list[k]
            n_w = max(1, min(h.shape[1], int((lens_16k[bi] - 80) // 320)))
            t_out = (torch.arange(nf, device=device).float() + 0.5) * HOP / SR * SR_SSL
            pos = ((t_out - 200.0) / 320.0).clamp(0.0, max(0.0, float(n_w) - 1.0001))
            pl = pos.long()
            pw = (pos - pl.float()).unsqueeze(-1)
            pr = (pl + 1).clamp(max=n_w - 1)
            feat = h[bi, pl] * (1.0 - pw) + h[bi, pr] * pw
            outputs[k] = feat.half().cpu().numpy()
    return outputs


@torch.no_grad()
def extract_vocos_mel(vocos: Vocos, wavs_24k: list[np.ndarray], n_frames_list: list[int], device: str) -> list[np.ndarray]:
    outs = []
    for y, nf in zip(wavs_24k, n_frames_list):
        t = torch.from_numpy(y[: nf * HOP]).float().unsqueeze(0).to(device)
        m = vocos.feature_extractor(t)[0].transpose(0, 1).cpu().numpy()  # [Tm, 100]
        if m.shape[0] < nf:
            m = np.pad(m, ((0, nf - m.shape[0]), (0, 0)), mode="edge")
        outs.append(m[:nf].astype(np.float16))
    return outs


@torch.no_grad()
def extract_spk_embs(sv_model: WavLMForXVector, wavs_24k: list[np.ndarray], resampler_gpu, device: str, batch_size: int = 16) -> list[np.ndarray]:
    embs = [None] * len(wavs_24k)
    order = np.argsort([len(w) for w in wavs_24k])
    for i in range(0, len(order), batch_size):
        idxs = order[i : i + batch_size]
        max_len = max(len(wavs_24k[k]) for k in idxs)
        buf = np.zeros((len(idxs), max_len), dtype=np.float32)
        lens_16k = []
        for bi, k in enumerate(idxs):
            w = wavs_24k[k]
            buf[bi, : len(w)] = w
            lens_16k.append(int(round(len(w) * SR_SSL / SR)))
        w24 = torch.from_numpy(buf).to(device=device)
        w16 = resampler_gpu(w24)
        mask = torch.zeros(w16.shape, dtype=torch.long, device=device)
        for bi, l16 in enumerate(lens_16k):
            mask[bi, : min(l16, w16.shape[1])] = 1
        with torch.amp.autocast("cuda", dtype=torch.float16):
            e = sv_model(w16, attention_mask=mask).embeddings
        e = F.normalize(e.float(), p=2, dim=-1).cpu().numpy().astype(np.float32)
        for bi, k in enumerate(idxs):
            embs[k] = e[bi]
    return embs


def read_tar_pairs(tar_path: Path):
    items = defaultdict(dict)
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = os.path.basename(m.name)
            if name.endswith(".clean.flac"):
                uid = name[: -len(".clean.flac")]
                items[uid]["clean"] = tf.extractfile(m).read()
            elif name.endswith(".whisper.flac"):
                uid = name[: -len(".whisper.flac")]
                items[uid]["whisper"] = tf.extractfile(m).read()
            elif name.endswith(".json"):
                uid = name[: -len(".json")]
                items[uid]["meta"] = json.loads(tf.extractfile(m).read().decode("utf-8"))
    out = []
    for uid in sorted(items.keys()):
        d = items[uid]
        if "clean" not in d or "whisper" not in d or "meta" not in d:
            continue
        yc, sr_c = sf.read(io.BytesIO(d["clean"]), dtype="float32")
        yw, sr_w = sf.read(io.BytesIO(d["whisper"]), dtype="float32")
        if yc.ndim > 1:
            yc = yc.mean(axis=1)
        if yw.ndim > 1:
            yw = yw.mean(axis=1)
        if sr_c != SR:
            yc = soxr.resample(yc, sr_c, SR).astype(np.float32)
        if sr_w != SR:
            yw = soxr.resample(yw, sr_w, SR).astype(np.float32)
        n = min(len(yc), len(yw)) // HOP * HOP
        nf = n // HOP
        if nf < 32:
            continue
        meta = d["meta"]
        out.append((uid, yw[:n], yc[:n], nf, meta))
    return out


def read_aidataset_pairs(aidataset_dir: Path):
    train_pairs, val_pairs = [], []
    seg_s = 4.5
    seg_n = int(round(seg_s * SR)) // HOP * HOP
    for idx in (1, 2, 3):
        pb = aidataset_dir / f"audio_breath_{idx}.wav"
        pn = aidataset_dir / f"audio_normal_{idx}.wav"
        if not pb.exists() or not pn.exists():
            continue
        yb = load_24k(str(pb))
        yn = load_24k(str(pn))
        yb, yn, lag = align_pair(yb, yn)
        print(f"  [aidataset] pair {idx}: {len(yn)/SR:.1f}s aligned (lag={lag}f)", flush=True)
        n_segs = len(yn) // seg_n
        for si in range(n_segs):
            s = si * seg_n
            e = s + seg_n
            uid = f"aidataset_p{idx}_{si:03d}"
            meta = {
                "speaker_id": "aidataset_male",
                "domain": "real_whisper",
                "language": "zh-CN",
                "source": "aidataset_real",
            }
            item = (uid, yb[s:e], yn[s:e], seg_n // HOP, meta)
            if idx == 3 and si >= n_segs - 4:
                val_pairs.append(item)
            else:
                train_pairs.append(item)
    return train_pairs, val_pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards_dir", type=Path, required=True)
    parser.add_argument("--aidataset_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--max_train_shards", type=int, default=11)
    args = parser.parse_args()

    t_all = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[v9-extract] device={device}, out={args.out_dir}", flush=True)

    # Load frozen feature extractors once
    wlbp = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device)
    wlbp.encoder.layers = wlbp.encoder.layers[:6]
    wlbp.eval()

    dh2 = AutoModel.from_pretrained("ntu-spml/distilhubert").to(device)
    dh2.eval()

    sv_model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device)
    sv_model.eval()

    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device)
    vocos.eval()

    resampler = torchaudio.transforms.Resample(SR, SR_SSL).to(device)

    ai_train, ai_val = read_aidataset_pairs(args.aidataset_dir)

    train_shards = sorted(args.shards_dir.glob("train_*.tar"))[: args.max_train_shards]
    val_shards = sorted(args.shards_dir.glob("val_*.tar"))
    split_specs = [
        ("val", val_shards, ai_val),
        ("train", train_shards, ai_train),
    ]

    meta_out = {"version": "v9_multi_speaker_cfm_cache", "sr": SR, "hop": HOP, "splits": {}}
    # Track curated reference WAV candidates from clean studio speakers (train & val)
    ref_wav_dir = args.out_dir / "studio_refs"
    ref_wav_dir.mkdir(exist_ok=True)
    best_ref_audio = {}  # spk_id -> (dur_score, uid, wav_24k, f0_mu, f0_sd, spk_emb, source, lang)

    mel_sum = np.zeros(100, dtype=np.float64)
    mel_sq = np.zeros(100, dtype=np.float64)
    mel_cnt = 0

    for split_name, shard_list, extra_pairs in split_specs:
        t_sp = time.time()
        print(f"\n=== Extracting split '{split_name}' ({len(shard_list)} shards + {len(extra_pairs)} real pairs) ===", flush=True)

        # First pass: read shards in chunks, accumulate temporary shard buffers, then concatenate to exact memmap
        # Actually, to stay well inside 12.7 GB RAM, pre-allocate generous memmaps or grow per shard using open('ab')!
        f_paths = {
            "w_wlbp6": args.out_dir / f"{split_name}_w_wlbp6.f16",
            "w_dh2": args.out_dir / f"{split_name}_w_dh2.f16",
            "w_mel": args.out_dir / f"{split_name}_w_mel.f16",
            "c_wlbp6": args.out_dir / f"{split_name}_c_wlbp6.f16",
            "c_dh2": args.out_dir / f"{split_name}_c_dh2.f16",
            "mel": args.out_dir / f"{split_name}_mel.f16",
            "f0": args.out_dir / f"{split_name}_f0.f16",
            "uv": args.out_dir / f"{split_name}_uv.u8",
            "wav": args.out_dir / f"{split_name}_wav.i16",
        }
        handles = {k: open(p, "wb") for k, p in f_paths.items()}

        utts_meta = []
        offset = 0
        spk_acc = defaultdict(lambda: {
            "f0_vals": [],
            "embs": [],
            "c_w_sum": np.zeros(768, dtype=np.float64),
            "c_d_sum": np.zeros(768, dtype=np.float64),
            "n_frames": 0,
            "utt_indices": [],
            "is_studio": 0.0,
            "source": "",
            "language": "",
            "domain": "",
        })

        batches_to_run = [(f"shard:{p.name}", p) for p in shard_list]
        if extra_pairs:
            batches_to_run.append(("aidataset", extra_pairs))

        with ProcessPoolExecutor(max_workers=2) as pool:
            for b_label, src_obj in batches_to_run:
                t_b = time.time()
                pairs = read_tar_pairs(src_obj) if isinstance(src_obj, Path) else src_obj
                if not pairs:
                    continue

                # Process in sub-batches of 250 utterances to keep RAM < 3 GB
                for s0 in range(0, len(pairs), 250):
                    sub = pairs[s0 : s0 + 250]
                    uids = [x[0] for x in sub]
                    w_wavs = [x[1] for x in sub]
                    c_wavs = [x[2] for x in sub]
                    nfs = [x[3] for x in sub]
                    metas = [x[4] for x in sub]

                    # Parallel Praat F0/UV on CPU while GPU runs SSL!
                    f0_fut = pool.map(_extract_f0_worker, [(y.tobytes(), nf) for y, nf in zip(c_wavs, nfs)])

                    w_wlbp6_l = extract_ssl_sliding_batched(wlbp, 6, w_wavs, nfs, resampler, device, batch_size=32)
                    w_dh2_l = extract_ssl_sliding_batched(dh2, 2, w_wavs, nfs, resampler, device, batch_size=48)
                    c_wlbp6_l = extract_ssl_full_batched(wlbp, 6, c_wavs, nfs, resampler, device, batch_size=8)
                    c_dh2_l = extract_ssl_full_batched(dh2, 2, c_wavs, nfs, resampler, device, batch_size=12)
                    w_mel_l = extract_vocos_mel(vocos, w_wavs, nfs, device)
                    c_mel_l = extract_vocos_mel(vocos, c_wavs, nfs, device)
                    spk_emb_l = extract_spk_embs(sv_model, c_wavs, resampler, device, batch_size=6)
                    f0_uv_l = list(f0_fut)
                    if device == "cuda":
                        torch.cuda.empty_cache()

                    for idx_u in range(len(sub)):
                        uid = uids[idx_u]
                        nf = nfs[idx_u]
                        m_info = metas[idx_u]
                        spk_id = str(m_info.get("speaker_id", uid))
                        source = str(m_info.get("source", "unknown"))
                        domain = str(m_info.get("domain", "unknown"))
                        lang = str(m_info.get("language", "unknown"))
                        is_stu = get_is_studio(source)

                        ww = w_wlbp6_l[idx_u]
                        wd = w_dh2_l[idx_u]
                        wm = w_mel_l[idx_u]
                        cw = c_wlbp6_l[idx_u]
                        cd = c_dh2_l[idx_u]
                        cm = c_mel_l[idx_u]
                        f0_arr, uv_arr = f0_uv_l[idx_u]
                        emb = spk_emb_l[idx_u]
                        wav_i16 = np.clip(np.round(c_wavs[idx_u][: nf * HOP] * 32767.0), -32768, 32767).astype(np.int16)

                        handles["w_wlbp6"].write(ww.tobytes())
                        handles["w_dh2"].write(wd.tobytes())
                        handles["w_mel"].write(wm.tobytes())
                        handles["c_wlbp6"].write(cw.tobytes())
                        handles["c_dh2"].write(cd.tobytes())
                        handles["mel"].write(cm.tobytes())
                        handles["f0"].write(f0_arr.astype(np.float16).tobytes())
                        handles["uv"].write(uv_arr.astype(np.uint8).tobytes())
                        handles["wav"].write(wav_i16.tobytes())

                        if split_name == "train":
                            cm32 = cm.astype(np.float64)
                            mel_sum += cm32.sum(axis=0)
                            mel_sq += (cm32 * cm32).sum(axis=0)
                            mel_cnt += nf

                        vf0 = f0_arr[uv_arr > 0]
                        u_f0_mu = float(np.log(np.clip(vf0, 50.0, 420.0)).mean()) if len(vf0) >= 8 else 5.0
                        u_f0_sd = float(np.clip(np.log(np.clip(vf0, 50.0, 420.0)).std(), 0.10, 0.42)) if len(vf0) >= 8 else 0.20

                        u_idx_global = len(utts_meta)
                        utts_meta.append({
                            "uid": uid,
                            "offset": offset,
                            "length": nf,
                            "speaker_id": spk_id,
                            "source": source,
                            "domain": domain,
                            "language": lang,
                            "is_studio": is_stu,
                            "spk_emb": emb,
                            "u_f0_mu": u_f0_mu,
                            "u_f0_sd": u_f0_sd,
                        })
                        offset += nf

                        sa = spk_acc[spk_id]
                        if len(vf0) > 0:
                            sa["f0_vals"].append(vf0)
                        sa["embs"].append(emb)
                        sa["c_w_sum"] += cw.astype(np.float64).sum(axis=0)
                        sa["c_d_sum"] += cd.astype(np.float64).sum(axis=0)
                        sa["n_frames"] += nf
                        sa["utt_indices"].append(u_idx_global)
                        sa["is_studio"] = max(sa["is_studio"], is_stu)
                        sa["source"] = source
                        sa["language"] = lang
                        sa["domain"] = domain

                        # Track best 3.5-6.5s studio reference utterance per speaker
                        dur = nf * HOP / SR
                        if is_stu >= 1.0 and 3.0 <= dur <= 7.5 and len(vf0) >= 30:
                            score = -abs(dur - 4.8)
                            prev = best_ref_audio.get(spk_id)
                            if prev is None or score > prev[0]:
                                best_ref_audio[spk_id] = (score, uid, c_wavs[idx_u][: nf * HOP].copy(), u_f0_mu, u_f0_sd, emb.copy(), source, lang)

                print(f"  [{split_name}] {b_label}: {len(pairs)} utts, total_frames={offset:,} ({time.time()-t_b:.1f}s)", flush=True)

        for h in handles.values():
            h.close()

        # Finalize speaker table for this split
        spk_table = {}
        for spk_id, sa in spk_acc.items():
            all_f0 = np.concatenate(sa["f0_vals"], axis=0) if sa["f0_vals"] else np.array([150.0], dtype=np.float32)
            lv = np.log(np.clip(all_f0, 50.0, 420.0))
            f0_mu = float(lv.mean())
            f0_sd = float(np.clip(lv.std(), 0.12, 0.42)) if len(lv) >= 16 else 0.20
            m_emb = np.mean(np.stack(sa["embs"], axis=0), axis=0)
            m_emb = (m_emb / (np.linalg.norm(m_emb) + 1e-8)).astype(np.float32)
            nf_s = max(1, sa["n_frames"])
            spk_table[spk_id] = {
                "f0_mu": f0_mu,
                "f0_sd": f0_sd,
                "mean_spk_emb": m_emb,
                "mean_c_wlbp6": (sa["c_w_sum"] / nf_s).astype(np.float32),
                "mean_c_dh2": (sa["c_d_sum"] / nf_s).astype(np.float32),
                "n_frames": sa["n_frames"],
                "utt_indices": sa["utt_indices"],
                "is_studio": sa["is_studio"],
                "source": sa["source"],
                "language": sa["language"],
                "domain": sa["domain"],
            }

        # Populate speaker-level f0 stats onto each utt
        for u in utts_meta:
            st = spk_table[u["speaker_id"]]
            u["f0_mu"] = st["f0_mu"]
            u["f0_sd"] = st["f0_sd"]

        meta_out["splits"][split_name] = {
            "total_frames": offset,
            "num_utts": len(utts_meta),
            "num_speakers": len(spk_table),
            "utts": utts_meta,
            "spk_table": spk_table,
        }
        print(f"=== Split '{split_name}' DONE: {len(utts_meta)} utts, {len(spk_table)} spks, {offset:,} frames ({time.time()-t_sp:.1f}s) ===", flush=True)

    mel_mean = (mel_sum / max(1, mel_cnt)).astype(np.float32)
    mel_var = np.maximum(mel_sq / max(1, mel_cnt) - mel_mean.astype(np.float64) ** 2, 1e-4)
    mel_std = np.sqrt(mel_var).astype(np.float32)
    meta_out["mel_mean"] = mel_mean
    meta_out["mel_std"] = mel_std

    torch.save(meta_out, args.out_dir / "meta.pt")

    # Export curated Studio Reference Voice Bank (diverse real-human male & female speakers from AISHELL-3 + LibriTTS-R + Expresso!)
    train_spks = meta_out["splits"]["train"]["spk_table"]
    studio_candidates = []
    for spk_id, st in train_spks.items():
        if st["is_studio"] >= 1.0 and st["n_frames"] >= 4000 and spk_id in best_ref_audio:
            studio_candidates.append((spk_id, float(np.exp(st["f0_mu"])), st["n_frames"], st["source"], st["language"], st))

    # Pick diverse top speakers across gender/pitch/language buckets
    buckets = {
        "zh_deep_male": [c for c in studio_candidates if c[3] == "MatrixStudio/AISHELL-3" and 90 <= c[1] <= 128],
        "zh_warm_male": [c for c in studio_candidates if c[3] == "MatrixStudio/AISHELL-3" and 128 < c[1] <= 160],
        "zh_warm_female": [c for c in studio_candidates if c[3] == "MatrixStudio/AISHELL-3" and 185 <= c[1] <= 220],
        "zh_bright_female": [c for c in studio_candidates if c[3] == "MatrixStudio/AISHELL-3" and 220 < c[1] <= 265],
        "en_studio_male": [c for c in studio_candidates if c[3] in ("parler-tts/libritts_r_filtered", "ylacombe/expresso") and 85 <= c[1] <= 145],
        "en_studio_female": [c for c in studio_candidates if c[3] in ("parler-tts/libritts_r_filtered", "ylacombe/expresso") and 185 <= c[1] <= 255],
    }
    voice_bank = {}
    for vname, cands in buckets.items():
        if not cands:
            continue
        cands.sort(key=lambda x: x[2], reverse=True)
        spk_id, hz, nf_s, src, lang, st = cands[0]
        _, uid, wav_ref, _, _, _, _, _ = best_ref_audio[spk_id]
        sf.write(str(ref_wav_dir / f"{vname}_{spk_id}.wav"), wav_ref, SR, subtype="PCM_16")
        voice_bank[vname] = {
            "speaker_id": spk_id,
            "source": src,
            "language": lang,
            "f0_hz": round(hz, 1),
            "f0_mu": st["f0_mu"],
            "f0_sd": st["f0_sd"],
            "spk_emb": st["mean_spk_emb"],
            "n_frames": nf_s,
            "ref_uid": uid,
        }
        print(f"  [VoiceBank] {vname:18s} -> {spk_id:14s} ({src}, F0={hz:.1f}Hz, {nf_s:,}f)", flush=True)

    # Also store all studio speaker centroids for Scheme-C auto_match manifold snapping!
    all_studio_embs = []
    all_studio_f0 = []
    for spk_id, st in train_spks.items():
        if st["is_studio"] >= 1.0 and st["n_frames"] >= 1500:
            all_studio_embs.append(st["mean_spk_emb"])
            all_studio_f0.append([st["f0_mu"], st["f0_sd"]])

    torch.save(
        {
            "voices": voice_bank,
            "studio_embs": np.stack(all_studio_embs, axis=0).astype(np.float32) if all_studio_embs else np.zeros((0, 512), dtype=np.float32),
            "studio_f0": np.array(all_studio_f0, dtype=np.float32) if all_studio_f0 else np.zeros((0, 2), dtype=np.float32),
        },
        args.out_dir / "v9_studio_voice_bank.pt",
    )
    print(f"\n[v9-extract] ALL DONE in {(time.time()-t_all)/60:.1f} min! Saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
