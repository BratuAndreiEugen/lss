import os
import sys
import math
import random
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


def save_wav_preserving_metadata(in_path, out_path, wav_tensor, sr):
    """Saves a waveform tensor to WAV, preserving source encoding metadata when supported."""
    save_kwargs = {}
    if hasattr(torchaudio, "info"):
        info = torchaudio.info(in_path)
        if info.encoding and info.encoding != "UNKNOWN":
            save_kwargs["encoding"] = info.encoding
        if info.bits_per_sample and info.bits_per_sample > 0:
            save_kwargs["bits_per_sample"] = info.bits_per_sample

    torchaudio.save(out_path, wav_tensor.cpu(), sr, **save_kwargs)


def main():
    parser = argparse.ArgumentParser(
        description="Pitch-shift WAV files by a frequency multiplier while preserving duration."
    )
    parser.add_argument(
        "-i", "--input_dir",
        required=True,
        help="Path to the input watermarked dataset directory (or a single WAV file)"
    )
    parser.add_argument(
        "-o", "--output_dir",
        required=True,
        help="Path to the output directory where pitch-shifted WAV files will be saved"
    )
    parser.add_argument(
        "-m", "--multiplier",
        type=float,
        required=True,
        help="Frequency multiplier factor (e.g. 0.25, 0.5, 1.0, 1.5, 2.0; must be > 0)"
    )
    parser.add_argument(
        "--n_fft",
        type=int,
        default=512,
        help="FFT size for the STFT phase vocoder used in pitch shifting (default: 512)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducibility"
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device to run pitch shifting on ('cuda' or 'cpu'; defaults to CUDA if available)"
    )

    args = parser.parse_args()

    if args.multiplier <= 0:
        print(f"[ERROR] multiplier must be > 0, got {args.multiplier}.")
        sys.exit(1)

    if not os.path.exists(args.input_dir):
        print(f"[ERROR] Input path not found: {args.input_dir}")
        sys.exit(1)

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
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

    n_steps = 12.0 * math.log2(args.multiplier)
    print(
        f"[INFO] Pitch-shifting {len(files)} file(s) by frequency multiplier = {args.multiplier} "
        f"({n_steps:+.4f} semitones) on {device}..."
    )

    for fname in tqdm(files, desc=f"Pitch Shifting (x{args.multiplier})"):
        in_path = os.path.join(input_base, fname)
        out_path = os.path.join(args.output_dir, fname)

        if args.multiplier == 1.0:
            shutil.copy2(in_path, out_path)
            continue

        wav, sr = torchaudio.load(in_path)
        wav = wav.to(device)
        wav_shifted = torchaudio.functional.pitch_shift(
            wav,
            sample_rate=sr,
            n_steps=n_steps,
            bins_per_octave=12,
            n_fft=args.n_fft,
        )
        wav_shifted = torch.clamp(wav_shifted, -1.0, 1.0)
        save_wav_preserving_metadata(in_path, out_path, wav_shifted, sr)

    print(f"[DONE] Saved {len(files)} pitch-shifted WAV file(s) to '{args.output_dir}'.")


if __name__ == "__main__":
    main()
