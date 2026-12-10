import os
import sys
import math
import shutil
import argparse
import torch
import torchaudio
from tqdm import tqdm


def get_valid_wav_files(folder):
    """Returns a sorted list of valid .wav files, ignoring hidden metadata files."""
    files = []
    for f in os.listdir(folder):
        if f.startswith("._") or f.startswith("."):
            continue
        full_path = os.path.join(folder, f)
        if os.path.isfile(full_path) and f.lower().endswith(".wav"):
            files.append(f)
    return sorted(files)


def time_stretch_preserve_pitch(wav: torch.Tensor, rate: float, n_fft: int = 1024, hop_length: int = 256) -> torch.Tensor:
    """
    Pitch-preserving time-stretching (YouTube-style playback speed) via phase vocoder.
      - rate > 1.0 speeds up playback (shorter duration, same pitch)
      - rate < 1.0 slows down playback (longer duration, same pitch)
    """
    device = wav.device
    window = torch.hann_window(n_fft, device=device, dtype=wav.dtype)

    spec = torch.stft(
        wav,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        return_complex=True,
    )

    n_freq = spec.shape[-2]
    phase_advance = torch.linspace(0, math.pi * hop_length, n_freq, device=device, dtype=wav.dtype)[..., None]

    stretched_spec = torchaudio.functional.phase_vocoder(spec, rate=rate, phase_advance=phase_advance)

    target_length = max(1, int(round(wav.shape[-1] / rate)))
    wav_out = torch.istft(
        stretched_spec,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        length=target_length,
    )
    return wav_out


def time_stretch_resample(wav: torch.Tensor, sr: int, rate: float) -> torch.Tensor:
    """
    Simple resampling speed change (changes both speed and pitch proportionally).
    """
    wav_out, _ = torchaudio.functional.speed(wav, orig_freq=sr, factor=rate)
    return wav_out


def main():
    parser = argparse.ArgumentParser(
        description="Speed up or slow down all WAV files in a dataset by a multiplier (YouTube-style pitch-preserving time stretch by default)."
    )
    parser.add_argument(
        "-i", "--input_dir",
        required=True,
        help="Path to the input dataset directory (or a single WAV file)"
    )
    parser.add_argument(
        "-o", "--output_dir",
        required=True,
        help="Path to the output directory where stretched WAV files will be saved"
    )
    parser.add_argument(
        "-m", "--multiplier",
        type=float,
        required=True,
        help="Playback speed multiplier (> 1.0 = faster/shorter e.g. 1.5, 2.0; < 1.0 = slower/longer e.g. 0.5; 1.0 = direct copy)"
    )
    parser.add_argument(
        "--mode",
        choices=["preserve_pitch", "resample"],
        default="preserve_pitch",
        help="Time-stretch mode: 'preserve_pitch' (YouTube-style phase vocoder, default) or 'resample' (changes pitch with speed)"
    )
    parser.add_argument(
        "--n_fft",
        type=int,
        default=1024,
        help="FFT size for phase vocoder (default: 1024)"
    )
    parser.add_argument(
        "--hop_length",
        type=int,
        default=256,
        help="Hop length for phase vocoder (default: 256)"
    )

    args = parser.parse_args()

    if args.multiplier <= 0:
        print(f"[ERROR] multiplier must be > 0, got {args.multiplier}.")
        sys.exit(1)

    if not os.path.exists(args.input_dir):
        print(f"[ERROR] Input path not found: {args.input_dir}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    if os.path.isfile(args.input_dir):
        input_base = os.path.dirname(args.input_dir)
        files = [os.path.basename(args.input_dir)]
    else:
        input_base = args.input_dir
        files = get_valid_wav_files(args.input_dir)

    if not files:
        print(f"[ERROR] No valid .wav files found in: {args.input_dir}")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Stretching {len(files)} file(s) with multiplier = {args.multiplier}x (mode={args.mode}, device={device})...")

    for fname in tqdm(files, desc=f"Time-Stretch ({args.multiplier}x)"):
        in_path = os.path.join(input_base, fname)
        out_path = os.path.join(args.output_dir, fname)

        if args.multiplier == 1.0:
            shutil.copy2(in_path, out_path)
            continue

        info = torchaudio.info(in_path)
        wav, sr = torchaudio.load(in_path)

        if args.mode == "preserve_pitch":
            wav_stretched = time_stretch_preserve_pitch(
                wav.to(device),
                rate=args.multiplier,
                n_fft=args.n_fft,
                hop_length=args.hop_length,
            ).cpu()
        else:
            wav_stretched = time_stretch_resample(wav, sr=sr, rate=args.multiplier)

        save_kwargs = {}
        if info.encoding and info.encoding != "UNKNOWN":
            save_kwargs["encoding"] = info.encoding
            if info.encoding in ("PCM_S", "PCM_U"):
                wav_stretched = torch.clamp(wav_stretched, -1.0, 1.0)
        if info.bits_per_sample and info.bits_per_sample > 0:
            save_kwargs["bits_per_sample"] = info.bits_per_sample

        torchaudio.save(out_path, wav_stretched, sr, **save_kwargs)

    print(f"[DONE] Saved {len(files)} stretched WAV file(s) to '{args.output_dir}'.")


if __name__ == "__main__":
    main()
