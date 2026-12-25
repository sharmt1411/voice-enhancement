"""
True Chunk-by-Chunk Streaming Ablation & Sample Generator for Software Artificial Larynx v7.

Generates exact streaming (`chunk_ms=256`, `L=300ms`, `R=60ms`, 24f left + 4f Hann OLA + 2f lookahead,
`diff = 0 smp`) outputs for head-to-head zero-context blind multimodal evaluation across 5 benchmarks:
  1. `breath_9`     : Real held-out Mandarin whisper (`dataset/audio_breath_9.wav`)
  2. `phone_1041`   : Real unseen phone-mic whisper (`dataset/周六 10点41分.mp3`)
  3. `studio_zh`    : Held-out AISHELL-3 studio Mandarin (`dataset/studio_eval/studio_zh_aishell3_whisper.wav`)
  4. `studio_en`    : Held-out Expresso studio English (`dataset/studio_eval/studio_expr_male_whisper.wav`)
  5. `studio_yue`   : Held-out FLEURS Cantonese (`dataset/studio_eval/studio_yue_fleurs_whisper.wav`)

Candidates compared:
  - `v7a_knn4_twmale_keepreal` : 16.54h+14%real upstream + sharp k=4 studio `tw_male` WavLM-kNN + `WavLMVocosDecoder`
  - `v7a_knn4_twfem_keepreal`  : 16.54h+14%real upstream + sharp k=4 studio `tw_female` WavLM-kNN + `WavLMVocosDecoder`
  - `v7b_knn4_twmale_noreal`   : 100% PURE pseudo_whisper_v1 (0% aidataset!) upstream + sharp k=4 `tw_male` + `WavLMVocosDecoder`
  - `v7c_e2e_twmale_direct`    : ZERO-kNN E2E `CausalStudioTranslator` (`tw_male`) + `WavLMVocosDecoder`
  - `v7c_e2e_twfem_direct`     : ZERO-kNN E2E `CausalStudioTranslator` (`tw_female`) + `WavLMVocosDecoder`
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
import torchaudio
from vocos import Vocos

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from larynx_models import CausalStudioTranslator, SuperCausalMemF0Net, WavLMVocosDecoder
from stream_larynx import HOP, SR, SR_SSL, _TruncatedEncoder, _clean_soft_limit


def load_audio_24k(path: Path) -> np.ndarray:
    try:
        y, sr = sf.read(str(path), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            y = soxr.resample(y, sr, SR).astype(np.float32)
        return y
    except Exception:
        tmp = Path("/tmp/eval_dec.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(path), "-ac", "1", "-ar", str(SR), "-acodec", "pcm_s16le", str(tmp)],
            check=True, capture_output=True,
        )
        y, _ = sf.read(str(tmp), dtype="float32")
        return y


def load_v4_net(path: Path, device: str) -> SuperCausalMemF0Net:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = SuperCausalMemF0Net(
        in_dim=ck["in_dim"], out_dim=ck["out_dim"], hid=ck["hid"],
        dilations=tuple(ck["dilations"]), drop=0.0,
    ).to(device)
    net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    net.eval()
    return net


class V7StreamingRunner:
    """True chunk-by-chunk streaming runner for both v7 k=4 WavLM-kNN and v7 Zero-kNN E2E Direct."""

    def __init__(
        self,
        enc_w: _TruncatedEncoder,
        enc_d: _TruncatedEncoder,
        decoder: WavLMVocosDecoder,
        device: str,
        mode: str,  # "knn4" or "e2e"
        net_w: SuperCausalMemF0Net | None = None,
        net_d: SuperCausalMemF0Net | None = None,
        cb: dict | None = None,
        e2e_net: CausalStudioTranslator | None = None,
        spk_id: int = 0,
        f0_mu: float = 4.9,
        f0_sd: float = 0.22,
        k: int = 4,
        tau: float = 0.045,
        lam_f0: float = 1.2,
        prev_f0_lam: float = 0.25,
        fwd_bonus: float = 0.03,
    ):
        self.enc_w = enc_w
        self.enc_d = enc_d
        self.decoder = decoder
        self.device = device
        self.mode = mode
        self.net_w = net_w
        self.net_d = net_d
        self.e2e_net = e2e_net
        self.spk_id = spk_id
        self.f0_mu = f0_mu
        self.f0_sd = f0_sd
        self.k = k
        self.tau = tau
        self.lam_f0 = lam_f0
        self.prev_f0_lam = prev_f0_lam
        self.fwd_bonus = fwd_bonus

        if cb is not None:
            self.w_raw = cb["w_raw"].float().to(device)
            self.w_norm = cb["w_norm"].float().to(device)
            self.d_norm = cb["d_norm"].float().to(device)
            self.cb_lf0 = cb["lf0"].float().to(device)
            self.cb_uv = cb["uv"].float().to(device)
            self.f0_mu = float(cb["f0_mu"])
            self.f0_sd = float(cb["f0_sd"])

        self.resamp = torchaudio.transforms.Resample(SR, SR_SSL).to(device)
        self.hp_sos = butter(2, 45.0 / (SR * 0.5), btype="highpass", output="sos")
        self.left_ctx_24k = int(round(0.30 * SR))
        self.right_ctx_24k = int(round(0.06 * SR))
        self.vocos_left_f = 24
        self.vocos_ola_f = 4
        self.vocos_rla_f = 2
        self.hann = np.hanning(2 * self.vocos_ola_f * HOP).astype(np.float32)
        self.fade_in = self.hann[: self.vocos_ola_f * HOP]
        self.fade_out = self.hann[self.vocos_ola_f * HOP :]

    @torch.no_grad()
    def stream_file(self, wav_24k: np.ndarray, chunk_ms: int = 256) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        n_total = len(wav_24k)
        chunk_s = max(HOP, int(round(chunk_ms * SR / 1000.0)))

        raw_buf = np.zeros(0, dtype=np.float32)
        buf_base = 0
        proc_pos = 0
        # Vocos streaming buffers
        feat_hist = np.zeros((0, 768), dtype=np.float32)
        lf0_hist = np.zeros((0,), dtype=np.float32)
        uv_hist = np.zeros((0,), dtype=np.float32)
        vocos_emitted = 0
        prev_tail = None
        hp_zi = np.zeros((self.hp_sos.shape[0], 2), dtype=np.float64)
        rms_smooth = 0.0
        st_w = self.net_w.init_state() if self.net_w is not None else None
        st_d = self.net_d.init_state() if self.net_d is not None else None
        st_e2e = self.e2e_net.init_state() if self.e2e_net is not None else None
        last_lf0 = self.f0_mu
        last_idx = -1
        out_chunks = []

        def decode_new(new_feat: np.ndarray, new_lf0: np.ndarray, new_uv: np.ndarray, is_flush: bool):
            nonlocal feat_hist, lf0_hist, uv_hist, vocos_emitted, prev_tail, hp_zi
            feat_hist = np.concatenate([feat_hist, new_feat], axis=0)
            lf0_hist = np.concatenate([lf0_hist, new_lf0], axis=0)
            uv_hist = np.concatenate([uv_hist, new_uv], axis=0)

            tot_f = len(feat_hist)
            target_emit = tot_f if is_flush else max(vocos_emitted, tot_f - self.vocos_rla_f)
            if target_emit <= vocos_emitted:
                return np.zeros(0, dtype=np.float32)

            s_win = max(0, vocos_emitted - self.vocos_left_f)
            # Vocos outputs (T-1)*HOP samples; append 1 edge-pad frame when flushing to match exact length!
            fw = feat_hist[s_win:tot_f]
            lw = lf0_hist[s_win:tot_f]
            uw = uv_hist[s_win:tot_f]
            if is_flush:
                fw = np.concatenate([fw, fw[-1:]], axis=0)
                lw = np.concatenate([lw, lw[-1:]], axis=0)
                uw = np.concatenate([uw, uw[-1:]], axis=0)
            elif len(fw) < (target_emit - s_win) + 1:
                fw = np.concatenate([fw, fw[-1:]], axis=0)
                lw = np.concatenate([lw, lw[-1:]], axis=0)
                uw = np.concatenate([uw, uw[-1:]], axis=0)

            wav_t = self.decoder(
                torch.from_numpy(fw).unsqueeze(0).to(self.device),
                torch.from_numpy(lw).unsqueeze(0).to(self.device),
                torch.from_numpy(uw).unsqueeze(0).to(self.device),
            ).squeeze(0).cpu().numpy().astype(np.float32)

            rel_start = (vocos_emitted - s_win) * HOP
            rel_end = (target_emit - s_win) * HOP
            ola_n = self.vocos_ola_f * HOP

            if prev_tail is not None and rel_start >= ola_n:
                cur_in = wav_t[rel_start - ola_n : rel_start]
                blended = prev_tail * self.fade_out + cur_in * self.fade_in
                body = wav_t[rel_start:rel_end]
                piece = np.concatenate([blended, body], axis=0)
            else:
                piece = wav_t[rel_start:rel_end].copy()

            if not is_flush:
                if len(piece) >= ola_n:
                    emit = piece[:-ola_n]
                    prev_tail = piece[-ola_n:].copy()
                else:
                    emit = np.zeros(0, dtype=np.float32)
                    prev_tail = piece.copy()
            else:
                emit = piece
                prev_tail = None

            vocos_emitted = target_emit
            # Trim history
            keep_from = max(0, vocos_emitted - self.vocos_left_f - 4)
            if keep_from > 0:
                feat_hist = feat_hist[keep_from:]
                lf0_hist = lf0_hist[keep_from:]
                uv_hist = uv_hist[keep_from:]
                vocos_emitted -= keep_from

            if len(emit) > 0:
                emit, hp_zi = sosfilt(self.hp_sos, emit.astype(np.float64), zi=hp_zi)
                emit = _clean_soft_limit(emit.astype(np.float32))
            return emit

        def step_frames(n_new: int, is_flush: bool):
            nonlocal proc_pos, st_w, st_d, st_e2e, last_lf0, last_idx, rms_smooth
            cur = proc_pos - buf_base
            l_start = max(0, cur - self.left_ctx_24k)
            r_end = len(raw_buf) if is_flush else min(len(raw_buf), cur + n_new * HOP + self.right_ctx_24k)
            win = raw_buf[l_start:r_end]
            l_off_16 = int(round((cur - l_start) * SR_SSL / SR))
            w16 = self.resamp(torch.from_numpy(win).float().unsqueeze(0).to(self.device))

            xw = self.enc_w.extract_frames(w16, l_off_16, n_new)  # [1, n_new, 768]
            xd = self.enc_d.extract_frames(w16, l_off_16, n_new)  # [1, n_new, 768]

            if self.mode == "knn4":
                qw, lw, uw, _, st_w = self.net_w.forward_step(xw, st_w)
                qd, ld, ud, _, st_d = self.net_d.forward_step(xd, st_d)
                qw = F.normalize(qw.squeeze(0).float(), p=2, dim=-1)
                qd = F.normalize(qd.squeeze(0).float(), p=2, dim=-1)
                lf0_raw = (0.5 * (lw + ld).squeeze(0).float() * self.f0_sd + self.f0_mu).clamp(3.8, 6.1)
                uv_raw = 0.5 * (torch.sigmoid(uw) + torch.sigmoid(ud)).squeeze(0).float()

                # Cascade prefilter with dh2 -> top 1536 -> exact wlbp6 rescore
                sim_d = torch.matmul(qd, self.d_norm.t())  # [n_new, N_cb]
                cand_k = min(1536, self.w_norm.shape[0])
                _, c_idx = torch.topk(sim_d, k=cand_k, dim=-1)
                uniq = torch.unique(c_idx)
                sim_sub = 0.55 * torch.matmul(qw, self.w_norm[uniq].t()) + 0.45 * torch.matmul(qd, self.d_norm[uniq].t())
                sub_lf0 = self.cb_lf0[uniq]
                sub_uv = self.cb_uv[uniq]

                out_feat = torch.empty((n_new, 768), device=self.device, dtype=torch.float32)
                out_lf0 = np.empty(n_new, dtype=np.float32)
                out_uv = uv_raw.cpu().numpy()
                for t in range(n_new):
                    s_row = sim_sub[t]
                    if out_uv[t] > 0.5:
                        d1 = torch.clamp((lf0_raw[t] - sub_lf0) ** 2, max=0.5)
                        d2 = torch.clamp((last_lf0 - sub_lf0) ** 2, max=0.5)
                        s_row = s_row - sub_uv * (self.lam_f0 * d1 + self.prev_f0_lam * d2)
                    if last_idx >= 0 and self.fwd_bonus > 0:
                        nxt = (uniq == (last_idx + 1))
                        if nxt.any():
                            s_row = s_row + self.fwd_bonus * nxt.float()
                    ts, ti = torch.topk(s_row, k=self.k)
                    w = F.softmax(ts / self.tau, dim=-1)
                    g_idx = uniq[ti]
                    out_feat[t] = torch.sum(self.w_raw[g_idx] * w.unsqueeze(-1), dim=0)
                    # Use smooth target-matched F0 blending predicted contour + retrieved F0
                    ret_lf0 = float((self.cb_lf0[g_idx] * w).sum().item())
                    blended_lf0 = 0.65 * float(lf0_raw[t].item()) + 0.35 * ret_lf0
                    out_lf0[t] = blended_lf0
                    if out_uv[t] > 0.5:
                        last_lf0 = 0.65 * blended_lf0 + 0.35 * last_lf0
                    last_idx = int(g_idx[0].item())
                feat_np = out_feat.cpu().numpy()
            else:
                xcat = torch.cat([xw, xd], dim=-1)
                sid_t = torch.tensor([self.spk_id], dtype=torch.long, device=self.device)
                w_pr, lf0_z, uv_l, _, st_e2e = self.e2e_net.forward_step(xcat, sid_t, st_e2e)
                feat_np = w_pr.squeeze(0).float().cpu().numpy()
                out_lf0 = (lf0_z.squeeze(0).float() * self.f0_sd + self.f0_mu).clamp(3.8, 6.1).cpu().numpy()
                out_uv = torch.sigmoid(uv_l.squeeze(0).float()).cpu().numpy()

            # Gentle silence gate on near-zero input frames
            new_raw = raw_buf[cur : cur + n_new * HOP]
            emit = decode_new(feat_np, out_lf0, out_uv, is_flush)
            # Apply instant-attack / slow-release input-energy silence gate (NEVER clips soft onset like "喂")
            if len(emit) > 0 and len(new_raw) > 0:
                rms = float(np.sqrt(np.mean(new_raw ** 2) + 1e-12))
                rms_smooth = max(rms, 0.72 * rms_smooth)
                if rms_smooth < 0.0012:
                    gain = max(0.0, (rms_smooth - 0.0004) / 0.0008)
                    emit = emit * gain

            proc_pos += n_new * HOP
            return emit

        for s0 in range(0, n_total, chunk_s):
            ch = wav_24k[s0 : s0 + chunk_s]
            raw_buf = np.concatenate([raw_buf, ch])
            avail = buf_base + len(raw_buf) - proc_pos - self.right_ctx_24k
            n_new = avail // HOP
            if n_new > 0:
                em = step_frames(n_new, False)
                if len(em) > 0:
                    out_chunks.append(em)
            # Trim old raw audio
            keep_from = max(0, (proc_pos - buf_base) - self.left_ctx_24k - HOP)
            if keep_from > 0:
                raw_buf = raw_buf[keep_from:]
                buf_base += keep_from

        # Flush remaining
        rem_s = (buf_base + len(raw_buf)) - proc_pos
        n_rem = (rem_s + HOP - 1) // HOP
        if n_rem > 0:
            pad_need = n_rem * HOP - rem_s
            if pad_need > 0:
                raw_buf = np.concatenate([raw_buf, np.zeros(pad_need, dtype=np.float32)])
            em = step_frames(n_rem, True)
            if len(em) > 0:
                out_chunks.append(em)

        full = np.concatenate(out_chunks) if out_chunks else np.zeros(n_total, dtype=np.float32)
        if len(full) > n_total:
            full = full[:n_total]
        elif len(full) < n_total:
            full = np.pad(full, (0, n_total - len(full)))
        peak = float(np.max(np.abs(full)))
        if peak > 1e-4:
            full = full * (0.90 / max(peak, 0.90))
        wall = time.perf_counter() - t0
        return full.astype(np.float32), wall / max(n_total / SR, 1e-4)


def load_decoder(ckpt_path: Path, device: str) -> WavLMVocosDecoder:
    vocos_base = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device)
    ck_v = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_v = ck_v["cfg"]
    decoder = WavLMVocosDecoder(
        vocos_base, wavlm_dim=cfg_v["wavlm_dim"], hid=cfg_v["hid"],
        mel_dim=cfg_v["mel_dim"], vocos_dim=cfg_v["vocos_dim"], dilations=tuple(cfg_v["dilations"]), drop=0.0,
    ).to(device)
    decoder.load_state_dict({k: v.float() for k, v in ck_v["state"].items()})
    decoder.eval()
    return decoder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work_dir", default="/content/work")
    p.add_argument("--v7_dir", default="/content/v7_ckpts")
    p.add_argument("--out_dir", default="/content/v7_eval_wavs")
    p.add_argument("--round2", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work_dir, v7_dir, out_dir = Path(args.work_dir), Path(args.v7_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    enc_w = _TruncatedEncoder("wlbp6", device)
    enc_d = _TruncatedEncoder("dh2", device)
    net_w_keep = load_v4_net(work_dir / "checkpoints" / "larynx_v4_knn_wlbp6.pt", device)
    net_d_keep = load_v4_net(work_dir / "checkpoints" / "larynx_v4_univ_dh2.pt", device)

    if args.round2:
        dec_v71 = load_decoder(v7_dir / "larynx_v7_wavlm_vocos.pt", device)
        dec_v72 = load_decoder(v7_dir / "larynx_v72_wavlm_vocos.pt", device)
        cb_dir = v7_dir / "real_studio_codebooks"
        cb_m_cn = torch.load(cb_dir / "v7_cb_studio_male_cn.pt", map_location="cpu", weights_only=False)
        cb_m_br = torch.load(cb_dir / "v7_cb_studio_male_bright.pt", map_location="cpu", weights_only=False)
        cb_f_cn = torch.load(cb_dir / "v7_cb_studio_female_cn.pt", map_location="cpu", weights_only=False)
        cb_m_en = torch.load(cb_dir / "v7_cb_studio_male_en.pt", map_location="cpu", weights_only=False)
        runners = {
            "v72_male_cn": V7StreamingRunner(enc_w, enc_d, dec_v72, device, "knn4", net_w_keep, net_d_keep, cb_m_cn, k=4),
            "v72_male_bright": V7StreamingRunner(enc_w, enc_d, dec_v72, device, "knn4", net_w_keep, net_d_keep, cb_m_br, k=4),
            "v72_female_cn": V7StreamingRunner(enc_w, enc_d, dec_v72, device, "knn4", net_w_keep, net_d_keep, cb_f_cn, k=4),
            "v72_male_en": V7StreamingRunner(enc_w, enc_d, dec_v72, device, "knn4", net_w_keep, net_d_keep, cb_m_en, k=4),
            "v71_male_cn": V7StreamingRunner(enc_w, enc_d, dec_v71, device, "knn4", net_w_keep, net_d_keep, cb_m_cn, k=4),
            "v71_female_cn": V7StreamingRunner(enc_w, enc_d, dec_v71, device, "knn4", net_w_keep, net_d_keep, cb_f_cn, k=4),
        }
    else:
        decoder = load_decoder(v7_dir / "larynx_v7_wavlm_vocos.pt", device)
        cb_tw_m = torch.load(v7_dir / "studio_codebooks" / "v7_cb_studio_tw_male.pt", map_location="cpu", weights_only=False)
        cb_tw_f = torch.load(v7_dir / "studio_codebooks" / "v7_cb_studio_tw_female.pt", map_location="cpu", weights_only=False)
        cb_cn = torch.load(v7_dir / "studio_codebooks" / "v7_cb_studio_cn_aishell.pt", map_location="cpu", weights_only=False)
        runners = {
            "v7a_knn4_twmale_keepreal": V7StreamingRunner(enc_w, enc_d, decoder, device, "knn4", net_w_keep, net_d_keep, cb_tw_m, k=4),
            "v7a_knn4_twfem_keepreal": V7StreamingRunner(enc_w, enc_d, decoder, device, "knn4", net_w_keep, net_d_keep, cb_tw_f, k=4),
            "v7a_knn4_cn_keepreal": V7StreamingRunner(enc_w, enc_d, decoder, device, "knn4", net_w_keep, net_d_keep, cb_cn, k=4),
        }

    benchmarks = {
        "breath_9": work_dir / "dataset" / "audio_breath_9.wav",
        "phone_1041": work_dir / "dataset" / "周六 10点41分.mp3",
        "studio_zh": work_dir / "dataset" / "studio_eval" / "studio_zh_aishell3_whisper.wav",
        "studio_en": work_dir / "dataset" / "studio_eval" / "studio_expr_male_whisper.wav",
        "studio_yue": work_dir / "dataset" / "studio_eval" / "studio_yue_fleurs_whisper.wav",
    }

    for bname, bpath in benchmarks.items():
        if not bpath.exists():
            continue
        wav = load_audio_24k(bpath)
        for rname, runner in runners.items():
            out, rtf = runner.stream_file(wav, chunk_ms=256)
            dst = out_dir / f"{bname}__{rname}.wav"
            sf.write(str(dst), out, SR, subtype="PCM_16")
            print(f"[{bname:10s}] {rname:26s} -> {dst.name} (dur={len(out)/SR:.2f}s, gpu_rtf={rtf:.3f})", flush=True)


if __name__ == "__main__":
    main()
