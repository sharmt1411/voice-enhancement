"""
True Chunk-by-Chunk Streaming Evaluator for Software Artificial Larynx v8 (Studio-v6++):
  100% Frozen Vocos + Perceptual-WavLM CausalKNNMelRefiner + Real-Human AISHELL-3 Studio Voices.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from vocos import Vocos

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from larynx_models import CausalKNNMelRefiner, SuperCausalMemF0Net
from stream_larynx import HOP, SR, SR_SSL, _TruncatedEncoder, _clean_soft_limit, _high_shelf_sos
from eval_v7_ablation import load_audio_24k, load_v4_net


class V8StreamingRunner:
    def __init__(
        self,
        enc_w: _TruncatedEncoder,
        enc_d: _TruncatedEncoder,
        net_w: SuperCausalMemF0Net,
        net_d: SuperCausalMemF0Net,
        cb_path: Path,
        refiner_path: Path,
        vocos: Vocos,
        device: str,
        k: int = 16,
        tau: float = 0.055,
        lam_f0: float = 2.0,
        prev_f0_lam: float = 0.45,
        fwd_bonus: float = 0.04,
        air_eq_db: float = 0.8,
    ):
        self.enc_w = enc_w
        self.enc_d = enc_d
        self.net_w = net_w
        self.net_d = net_d
        self.vocos = vocos
        self.device = device
        self.k = k
        self.tau = tau
        self.lam_f0 = lam_f0
        self.prev_f0_lam = prev_f0_lam
        self.fwd_bonus = fwd_bonus

        cb = torch.load(cb_path, map_location="cpu", weights_only=False)
        self.w_norm = cb["w_norm"].float().to(device)
        self.d_norm = cb["d_norm"].float().to(device)
        self.cb_mels = cb["mels"].float().to(device)
        self.cb_lf0 = cb["lf0"].float().to(device)
        self.cb_uv = cb["uv"].float().to(device)
        self.f0_mu = float(cb["f0_mu"])
        self.f0_sd = float(cb["f0_sd"])

        ck_r = torch.load(refiner_path, map_location="cpu", weights_only=False)
        mc = ck_r["model_cfg"]
        self.refiner = CausalKNNMelRefiner(
            ssl_dim=mc["ssl_dim"], mel_dim=mc["mel_dim"], ssl_proj_dim=mc["ssl_proj_dim"],
            hid=mc["hid"], dilations=tuple(mc["dilations"]), drop=0.0,
        ).to(device)
        self.refiner.load_state_dict({k_: v.float() for k_, v in ck_r["state"].items()})
        self.refiner.eval()

        self.resamp = torchaudio.transforms.Resample(SR, SR_SSL).to(device)
        self.hp_sos = butter(2, 45.0 / (SR * 0.5), btype="highpass", output="sos")
        self.eq_sos = _high_shelf_sos(SR, 3000.0, air_eq_db) if abs(air_eq_db) > 0.05 else None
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
        mel_hist = np.zeros((0, 100), dtype=np.float32)
        vocos_emitted = 0
        prev_tail = None
        hp_zi = np.zeros((self.hp_sos.shape[0], 2), dtype=np.float64)
        eq_zi = np.zeros((self.eq_sos.shape[0], 2), dtype=np.float64) if self.eq_sos is not None else None
        rms_smooth = 0.0
        st_w = self.net_w.init_state()
        st_d = self.net_d.init_state()
        st_r = self.refiner.init_state()
        last_lf0 = self.f0_mu
        last_idx = -1
        out_chunks = []

        def decode_new(new_mel: np.ndarray, is_flush: bool):
            nonlocal mel_hist, vocos_emitted, prev_tail, hp_zi, eq_zi
            mel_hist = np.concatenate([mel_hist, new_mel], axis=0)
            tot_f = len(mel_hist)
            target_emit = tot_f if is_flush else max(vocos_emitted, tot_f - self.vocos_rla_f)
            if target_emit <= vocos_emitted:
                return np.zeros(0, dtype=np.float32)

            s_win = max(0, vocos_emitted - self.vocos_left_f)
            mw = mel_hist[s_win:tot_f]
            if is_flush or len(mw) < (target_emit - s_win) + 1:
                mw = np.concatenate([mw, mw[-1:]], axis=0)

            mel_t = torch.from_numpy(mw).unsqueeze(0).transpose(1, 2).to(self.device)
            wav_t = self.vocos.decode(mel_t).squeeze(0).cpu().numpy().astype(np.float32)

            rel_start = (vocos_emitted - s_win) * HOP
            rel_end = (target_emit - s_win) * HOP
            ola_n = self.vocos_ola_f * HOP

            if prev_tail is not None and rel_start >= ola_n:
                cur_in = wav_t[rel_start - ola_n : rel_start]
                blended = prev_tail * self.fade_out + cur_in * self.fade_in
                piece = np.concatenate([blended, wav_t[rel_start:rel_end]], axis=0)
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
            keep_from = max(0, vocos_emitted - self.vocos_left_f - 4)
            if keep_from > 0:
                mel_hist = mel_hist[keep_from:]
                vocos_emitted -= keep_from

            if len(emit) > 0:
                emit, hp_zi = sosfilt(self.hp_sos, emit.astype(np.float64), zi=hp_zi)
                if self.eq_sos is not None:
                    emit, eq_zi = sosfilt(self.eq_sos, emit, zi=eq_zi)
                emit = _clean_soft_limit(emit.astype(np.float32))
            return emit

        def step_frames(n_new: int, is_flush: bool):
            nonlocal proc_pos, st_w, st_d, st_r, last_lf0, last_idx, rms_smooth
            cur = proc_pos - buf_base
            l_start = max(0, cur - self.left_ctx_24k)
            r_end = len(raw_buf) if is_flush else min(len(raw_buf), cur + n_new * HOP + self.right_ctx_24k)
            win = raw_buf[l_start:r_end]
            l_off_16 = int(round((cur - l_start) * SR_SSL / SR))
            w16 = self.resamp(torch.from_numpy(win).float().unsqueeze(0).to(self.device))

            xw = self.enc_w.extract_frames(w16, l_off_16, n_new)
            xd = self.enc_d.extract_frames(w16, l_off_16, n_new)

            qw, lw, uw, _, st_w = self.net_w.forward_step(xw, st_w)
            qd, ld, ud, _, st_d = self.net_d.forward_step(xd, st_d)
            qw = F.normalize(qw.squeeze(0).float(), p=2, dim=-1)
            qd = F.normalize(qd.squeeze(0).float(), p=2, dim=-1)
            lf0_t = (0.5 * (lw + ld).squeeze(0).float() * self.f0_sd + self.f0_mu).clamp(3.8, 6.1)
            uv_t = 0.5 * (torch.sigmoid(uw) + torch.sigmoid(ud)).squeeze(0).float()

            sim_d = torch.matmul(qd, self.d_norm.t())
            cand_k = min(1536, self.w_norm.shape[0])
            _, c_idx = torch.topk(sim_d, k=cand_k, dim=-1)
            uniq = torch.unique(c_idx)
            sim_sub = 0.55 * torch.matmul(qw, self.w_norm[uniq].t()) + 0.45 * torch.matmul(qd, self.d_norm[uniq].t())
            sub_lf0 = self.cb_lf0[uniq]
            sub_uv = self.cb_uv[uniq]

            m_knn = torch.empty((n_new, 100), device=self.device, dtype=torch.float32)
            for t in range(n_new):
                s_row = sim_sub[t]
                if float(uv_t[t].item()) > 0.5:
                    d1 = torch.clamp((lf0_t[t] - sub_lf0) ** 2, max=0.5)
                    d2 = torch.clamp((last_lf0 - sub_lf0) ** 2, max=0.5)
                    s_row = s_row - sub_uv * (self.lam_f0 * d1 + self.prev_f0_lam * d2)
                if last_idx >= 0 and self.fwd_bonus > 0:
                    nxt = (uniq == (last_idx + 1))
                    if nxt.any():
                        s_row = s_row + self.fwd_bonus * nxt.float()
                ts, ti = torch.topk(s_row, k=self.k)
                w = F.softmax(ts / self.tau, dim=-1)
                g_idx = uniq[ti]
                m_knn[t] = torch.sum(self.cb_mels[g_idx] * w.unsqueeze(-1), dim=0)
                if float(uv_t[t].item()) > 0.5:
                    ret_lf0 = float((self.cb_lf0[g_idx] * w).sum().item())
                    last_lf0 = 0.60 * ret_lf0 + 0.40 * last_lf0
                last_idx = int(g_idx[0].item())

            w_cat = torch.cat([xw, xd], dim=-1)
            mel_ref, st_r = self.refiner.forward_step(
                m_knn.unsqueeze(0), w_cat, lf0_t.unsqueeze(0), uv_t.unsqueeze(0), st_r
            )
            emit = decode_new(mel_ref.squeeze(0).cpu().numpy(), is_flush)

            # Instant-attack, slow-release silence gate (NEVER clips soft onset!)
            new_raw = raw_buf[cur : cur + n_new * HOP]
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
            keep_from = max(0, (proc_pos - buf_base) - self.left_ctx_24k - HOP)
            if keep_from > 0:
                raw_buf = raw_buf[keep_from:]
                buf_base += keep_from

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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work_dir", default="/content/work")
    p.add_argument("--v8_dir", default="/content/v8_ckpts")
    p.add_argument("--out_dir", default="/content/v8_eval_wavs")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work_dir, v8_dir, out_dir = Path(args.work_dir), Path(args.v8_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    enc_w = _TruncatedEncoder("wlbp6", device)
    enc_d = _TruncatedEncoder("dh2", device)
    net_w = load_v4_net(work_dir / "checkpoints" / "larynx_v4_knn_wlbp6.pt", device)
    net_d = load_v4_net(work_dir / "checkpoints" / "larynx_v4_univ_dh2.pt", device)
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device).eval()

    runners = {}
    for preset in ["studio_male_cn", "studio_female_cn"]:
        cb_p = v8_dir / f"larynx_v8_cb_{preset}.pt"
        ref_p = v8_dir / f"larynx_v8_refiner_{preset}.pt"
        if not ref_p.exists():
            ref_p = v8_dir / f"larynx_v8_refiner_{preset}_latest.pt"
        if cb_p.exists() and ref_p.exists():
            runners[f"v8_{preset}"] = V8StreamingRunner(enc_w, enc_d, net_w, net_d, cb_p, ref_p, vocos, device)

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
            print(f"[{bname:10s}] {rname:22s} -> {dst.name} (dur={len(out)/SR:.2f}s, gpu_rtf={rtf:.3f})", flush=True)


if __name__ == "__main__":
    main()
