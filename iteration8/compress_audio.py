import os
import sys
import shutil
import tempfile
import argparse
import subprocess
import torchaudio
from tqdm import tqdm


CODEC_CONFIG = {
    "mp3": {
        "encoder": "libmp3lame",
        "ext": ".mp3",
        "extra_enc_args": [],
    },
    "aac": {
        "encoder": "aac",
        "ext": ".m4a",  # MP4/M4A container preserves priming delay metadata for aligned decoding
        "extra_enc_args": [],
    },
    "opus": {
        "encoder": "libopus",
        "ext": ".opus",
        "extra_enc_args": ["-vbr", "on"],
    },
}


def find_ffmpeg(explicit_path=None):
    """Locates ffmpeg via explicit CLI path, system PATH, or bundled imageio-ffmpeg."""
    if explicit_path:
        if os.path.isfile(explicit_path) or shutil.which(explicit_path):
            return explicit_path
        raise FileNotFoundError(f"Specified --ffmpeg_path not found: {explicit_path}")

    path_ffmpeg = shutil.which("ffmpeg")
    if path_ffmpeg:
        return path_ffmpeg

    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass

    raise RuntimeError(
        "ffmpeg executable not found.\n"
        "Install it easily in your .venv with:\n"
        "    pip install imageio-ffmpeg\n"
        "OR install system FFmpeg (e.g. `winget install Gyan.FFmpeg`) and add it to PATH, "
        "or pass --ffmpeg_path <path_to_ffmpeg.exe>."
    )


def get_valid_wav_files(folder):
    """Returns a sorted list of valid audio files, ignoring hidden metadata files."""
    valid_exts = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".opus"}
    files = []
    for f in os.listdir(folder):
        if f.startswith("._") or f.startswith("."):
            continue
        full_path = os.path.join(folder, f)
        if os.path.isfile(full_path) and os.path.splitext(f)[1].lower() in valid_exts:
            files.append(f)
    return sorted(files)


def compress_single_file(
    ffmpeg_exe,
    in_path,
    out_dir,
    fname,
    algorithm,
    bitrate_kbps,
    output_format="wav",
    keep_compressed_dir=None,
):
    cfg = CODEC_CONFIG[algorithm]
    stem = os.path.splitext(fname)[0]
    ext = cfg["ext"]

    # Read original sample rate & channel count so decoded WAV matches the input audio format
    info = torchaudio.info(in_path)
    orig_sr = info.sample_rate
    orig_channels = info.num_channels

    if output_format == "raw":
        out_compressed_path = os.path.join(out_dir, f"{stem}{ext}")
        cmd_enc = [
            ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
            "-i", in_path,
            "-c:a", cfg["encoder"],
            "-b:a", f"{bitrate_kbps}k",
            *cfg["extra_enc_args"],
            out_compressed_path,
        ]
        subprocess.run(cmd_enc, check=True)
        return out_compressed_path

    # Round-trip mode ('wav'): encode at target bitrate via ffmpeg, then decode back to WAV
    # This ensures LSS_detection.py (torchaudio/soundfile) can load MP3, AAC, and OPUS seamlessly
    out_wav_path = os.path.join(out_dir, f"{stem}.wav")

    with tempfile.TemporaryDirectory(prefix=f"lss_{algorithm}_{bitrate_kbps}k_") as tmp_dir:
        tmp_compressed = os.path.join(tmp_dir, f"{stem}{ext}")

        # 1. Compress with chosen codec & bitrate
        cmd_enc = [
            ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
            "-i", in_path,
            "-c:a", cfg["encoder"],
            "-b:a", f"{bitrate_kbps}k",
            *cfg["extra_enc_args"],
            tmp_compressed,
        ]
        subprocess.run(cmd_enc, check=True)

        # Optionally archive the raw compressed bitstream (.mp3 / .m4a / .opus)
        if keep_compressed_dir:
            os.makedirs(keep_compressed_dir, exist_ok=True)
            shutil.copy2(tmp_compressed, os.path.join(keep_compressed_dir, f"{stem}{ext}"))

        # 2. Decode back to WAV at the original sample rate & channel count
        pcm_codec = "pcm_f32le" if info.encoding == "PCM_F" else "pcm_s16le"
        cmd_dec = [
            ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
            "-i", tmp_compressed,
            "-ar", str(orig_sr),
            "-ac", str(orig_channels),
            "-c:a", pcm_codec,
            out_wav_path,
        ]
        subprocess.run(cmd_dec, check=True)

    return out_wav_path


def main():
    parser = argparse.ArgumentParser(
        description="Apply lossy audio compression (MP3, AAC, or OPUS via FFmpeg) at a specified bitrate to all files in a dataset."
    )
    parser.add_argument(
        "-i", "--input_dir",
        required=True,
        help="Path to the input dataset directory (or a single audio file)"
    )
    parser.add_argument(
        "-o", "--output_dir",
        required=True,
        help="Path to the output directory where compressed files will be saved"
    )
    parser.add_argument(
        "-a", "--algorithm",
        required=True,
        type=str.lower,
        choices=["mp3", "aac", "opus"],
        help="Compression algorithm: 'mp3', 'aac', or 'opus'"
    )
    parser.add_argument(
        "-b", "--bitrate",
        type=int,
        required=True,
        help="Target compression bitrate in kbps (e.g. 64 or 128 for mp3/aac; 24 or 28 for opus)"
    )
    parser.add_argument(
        "--output_format",
        choices=["wav", "raw"],
        default="wav",
        help=(
            "'wav' (default): encode to codec@bitrate then decode back to .wav so LSS_detection.py can load MP3/AAC/OPUS seamlessly; "
            "'raw': save only the raw compressed file (.mp3/.m4a/.opus)"
        )
    )
    parser.add_argument(
        "--keep_compressed_dir",
        default=None,
        help="Optional directory to also save the raw compressed files (.mp3/.m4a/.opus) when --output_format wav is used"
    )
    parser.add_argument(
        "--ffmpeg_path",
        default=None,
        help="Optional explicit path to ffmpeg.exe (otherwise uses PATH or imageio-ffmpeg)"
    )

    args = parser.parse_args()

    if args.bitrate <= 0:
        print(f"[ERROR] Bitrate must be > 0 kbps, got {args.bitrate}.")
        sys.exit(1)

    if not os.path.exists(args.input_dir):
        print(f"[ERROR] Input path not found: {args.input_dir}")
        sys.exit(1)

    try:
        ffmpeg_exe = find_ffmpeg(args.ffmpeg_path)
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    if os.path.isfile(args.input_dir):
        input_base = os.path.dirname(args.input_dir)
        files = [os.path.basename(args.input_dir)]
    else:
        input_base = args.input_dir
        files = get_valid_wav_files(args.input_dir)

    if not files:
        print(f"[ERROR] No valid audio files found in: {args.input_dir}")
        sys.exit(1)

    print(
        f"[INFO] Compressing {len(files)} file(s) using {args.algorithm.upper()} @ {args.bitrate} kbps "
        f"(output_format={args.output_format}, ffmpeg={ffmpeg_exe})..."
    )

    for fname in tqdm(files, desc=f"{args.algorithm.upper()} {args.bitrate}kbps"):
        in_path = os.path.join(input_base, fname)
        compress_single_file(
            ffmpeg_exe=ffmpeg_exe,
            in_path=in_path,
            out_dir=args.output_dir,
            fname=fname,
            algorithm=args.algorithm,
            bitrate_kbps=args.bitrate,
            output_format=args.output_format,
            keep_compressed_dir=args.keep_compressed_dir,
        )

    print(f"[DONE] Saved {len(files)} {args.algorithm.upper()}@{args.bitrate}kbps file(s) to '{args.output_dir}'.")


if __name__ == "__main__":
    main()
