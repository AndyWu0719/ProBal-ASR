"""One frozen waveform intervention for CV-FAMO, independent of training RNG.

This module owns neither model forward mode nor optimizer state.  Callers cache
the returned B waveform for both feedback forwards and replay the corresponding
A-forward RNG/buffer snapshot around each additional B forward.
"""

import hashlib
import json
import math

import torch


VIEW_VERSION = "stage06a_wave_gaussian_20db_sha256_v1"
MIN_SIGNAL_RMS = 1e-12


def noise_seed(experiment_seed, global_step, group_id, utt_id):
    """Stable seed; independent of Python's process-randomized hash and order."""
    payload = json.dumps(
        [VIEW_VERSION, int(experiment_seed), int(global_step), str(group_id), str(utt_id)],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1)


@torch.no_grad()
def make_noise_view(speech, lengths, rows, *, experiment_seed, global_step,
                    snr_db=20.0, min_signal_rms=MIN_SIGNAL_RMS, group_id=None):
    """Return detached B speech and measured per-utterance SNR diagnostics.

    ``speech`` is the inherited padded BxT waveform immediately before the ASR
    frontend, after any common waveform processing.  ``rows`` supplies utt_id
    and group_id; a single group_id keyword can provide the latter when omitted
    from rows.  The finite sample Gaussian draw is centered before RMS scaling.
    CPU FP64 independent generators make the draw independent of GPU assignment.
    The final addition retains input dtype/device.  Padding is copied exactly.

    Zero/very-low-energy input (RMS <= 1e-12 by default), or a noise draw with
    zero RMS after centering, is left unchanged and reported.  No clipping,
    amplitude renormalization, sampling, model calls or global RNG draw occurs.
    """
    if speech.ndim != 2 or speech.dtype not in (torch.float32, torch.float64):
        raise ValueError("speech must be a FP32/FP64 padded BxT tensor")
    if len(rows) != speech.shape[0] or lengths.numel() != speech.shape[0]:
        raise ValueError("speech, lengths and row identities must agree")
    if not math.isfinite(snr_db) or not math.isfinite(min_signal_rms) or min_signal_rms < 0:
        raise ValueError("SNR and nonnegative low-energy threshold must be finite")
    lengths_cpu = lengths.detach().cpu().tolist()
    if any(int(n) != n or not 0 < int(n) <= speech.shape[1] for n in lengths_cpu):
        raise ValueError("Each effective waveform length must be a positive integer <= T")
    result = speech.detach().clone()
    diagnostics = []
    for i, (n, row) in enumerate(zip(lengths_cpu, rows)):
        n = int(n)
        if "utt_id" not in row or ("group_id" not in row and group_id is None):
            raise ValueError("Stable utterance and group identity are required")
        gid = row.get("group_id", group_id)
        if group_id is not None and gid != group_id:
            raise ValueError("Row group and supplied logical group disagree")
        x = speech[i, :n].detach().to(dtype=torch.float64)
        if not bool(torch.isfinite(x).all()):
            raise ValueError(f"Nonfinite waveform: {row['utt_id']}")
        signal_rms = float(x.square().mean().sqrt())
        seed = noise_seed(experiment_seed, global_step, gid, row["utt_id"])
        diagnostic = dict(
            utt_id=row["utt_id"], group_id=gid, valid_samples=n,
            experiment_seed=int(experiment_seed), global_step=int(global_step),
            noise_seed=seed, requested_snr_db=float(snr_db), signal_rms=signal_rms,
            view_version=VIEW_VERSION, degenerate=False, degenerate_reason=None,
        )
        if signal_rms <= min_signal_rms:
            diagnostic.update(degenerate=True, degenerate_reason="low_signal_energy",
                              applied_noise_rms=0.0, applied_noise_mean=0.0,
                              measured_snr_db=None)
        else:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed)
            noise = torch.randn(n, generator=generator, dtype=torch.float64, device="cpu")
            noise -= noise.mean()
            noise_rms = float(noise.square().mean().sqrt())
            if noise_rms == 0:
                diagnostic.update(degenerate=True, degenerate_reason="zero_centered_noise_energy",
                                  applied_noise_rms=0.0, applied_noise_mean=0.0,
                                  measured_snr_db=None)
            else:
                scale = signal_rms / (noise_rms * 10.0 ** (snr_db / 20.0))
                increment = (noise * scale).to(device=speech.device, dtype=speech.dtype)
                result[i, :n] += increment
                # Measure the actual stored difference, including FP32 rounding.
                applied = result[i, :n].to(torch.float64) - x
                applied_rms = float(applied.square().mean().sqrt())
                if not applied_rms > 0:
                    raise FloatingPointError("Nonzero signal produced a numerically zero B intervention")
                diagnostic.update(applied_noise_rms=applied_rms,
                                  applied_noise_mean=float(applied.mean()),
                                  measured_snr_db=20.0 * math.log10(signal_rms / applied_rms))
        diagnostics.append(diagnostic)
    return result, diagnostics
