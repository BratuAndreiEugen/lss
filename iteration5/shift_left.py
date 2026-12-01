import os
import sys
import shutil
import argparse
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


def main():
    parser = argparse.ArgumentParser(
        description="Shift WAV signals to the left by cutting the first delta milliseconds and saving the untouched remainder."
    )
    parser.add_argument(
        "-i", "--input_dir",
        required=True,
        help="Path to the input watermarked dataset directory (or a single WAV file)"
    )
    parser.add_argument(
        "-o", "--output_dir",
        required=True,
        help="Path to the output directory where left-shifted WAV files will be saved"
    )
    parser.add_argument(
        "-d", "--delta",
        type=float,
        required=True,
        help="Number of milliseconds to cut from the beginning of each file (must be >= 0)"
    )

    args = parser.parse_args()

    if args.delta < 0:
        print(f"[ERROR] delta must be >= 0 ms, got {args.delta}.")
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

    print(f"[INFO] Left-shifting {len(files)} file(s) by cutting the first {args.delta} ms...")

    for fname in tqdm(files, desc=f"Shifting Left ({args.delta} ms)"):
        in_path = os.path.join(input_base, fname)
        out_path = os.path.join(args.output_dir, fname)

        if args.delta == 0.0:
            shutil.copy2(in_path, out_path)
            continue

        info = torchaudio.info(in_path)
        wav, sr = torchaudio.load(in_path)

        cut_samples = int(round((args.delta / 1000.0) * sr))
        total_samples = wav.shape[-1]

        if cut_samples >= total_samples:
            duration_ms = (total_samples / sr) * 1000.0
            raise ValueError(
                f"Cannot cut {args.delta} ms ({cut_samples} samples) from '{fname}': "
                f"file is only {duration_ms:.2f} ms ({total_samples} samples) long."
            )

        wav_shifted = wav[:, cut_samples:]

        save_kwargs = {}
        if info.encoding and info.encoding != "UNKNOWN":
            save_kwargs["encoding"] = info.encoding
        if info.bits_per_sample and info.bits_per_sample > 0:
            save_kwargs["bits_per_sample"] = info.bits_per_sample

        torchaudio.save(out_path, wav_shifted, sr, **save_kwargs)

    print(f"[DONE] Saved {len(files)} left-shifted WAV file(s) to '{args.output_dir}'.")


if __name__ == "__main__":
    main()
