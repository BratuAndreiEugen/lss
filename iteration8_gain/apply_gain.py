import os
import sys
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
        description="Apply gain modification (in dB) to all WAV files in a watermarked dataset."
    )
    parser.add_argument(
        "-i", "--input_dir",
        required=True,
        help="Path to the input watermarked dataset directory (or a single WAV file)"
    )
    parser.add_argument(
        "-o", "--output_dir",
        required=True,
        help="Path to the output directory where gain-modified WAV files will be saved"
    )
    parser.add_argument(
        "-g", "--gain_db",
        type=float,
        required=True,
        help="Gain modification in decibels (e.g. -10, -6, -3, 3, 6, 10)"
    )
    parser.add_argument(
        "--no_clamp",
        action="store_true",
        help="Disable clamping of the gain-modified waveform to [-1.0, 1.0] before saving"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducibility"
    )

    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        print(f"[ERROR] Input path not found: {args.input_dir}")
        sys.exit(1)

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)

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

    amplitude_multiplier = 10.0 ** (args.gain_db / 20.0)
    print(
        f"[INFO] Applying gain = {args.gain_db:+.2f} dB "
        f"(linear multiplier = {amplitude_multiplier:.6f}) to {len(files)} file(s)..."
    )

    for fname in tqdm(files, desc=f"Applying Gain ({args.gain_db:g} dB)"):
        in_path = os.path.join(input_base, fname)
        out_path = os.path.join(args.output_dir, fname)

        if args.gain_db == 0.0:
            shutil.copy2(in_path, out_path)
            continue

        wav, sr = torchaudio.load(in_path)
        wav_gained = wav * amplitude_multiplier

        if not args.no_clamp:
            wav_gained = torch.clamp(wav_gained, -1.0, 1.0)

        save_wav_preserving_metadata(in_path, out_path, wav_gained, sr)

    print(f"[DONE] Saved {len(files)} gain-modified WAV file(s) to '{args.output_dir}'.")


if __name__ == "__main__":
    main()
