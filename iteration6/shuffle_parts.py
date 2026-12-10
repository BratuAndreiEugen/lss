import os
import sys
import json
import random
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


def resolve_json_path(path_str):
    if path_str and os.path.isdir(path_str):
        return os.path.join(path_str, "subchunk_scores.json")
    return path_str


def load_chunk_map_from_json(json_path):
    """
    Loads granular detection JSON (subchunk_scores.json) and extracts ordered chunk frame
    boundaries for each file:
        file_id -> [{"chunk_idx": c, "start_frame": sf, "end_frame": ef}, ...]
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunk_map = {}
    for entry in data.get("files", []):
        fid = entry["file_id"]
        subchunks = entry.get("subchunks_pos") or entry.get("subchunks_neg") or []
        if not subchunks:
            continue

        by_chunk = {}
        for sc in subchunks:
            c_idx = int(sc["chunk_idx"])
            sf = int(sc["start_frame"])
            ef = int(sc["end_frame"])
            if c_idx not in by_chunk:
                by_chunk[c_idx] = [sf, ef]
            else:
                by_chunk[c_idx][0] = min(by_chunk[c_idx][0], sf)
                by_chunk[c_idx][1] = max(by_chunk[c_idx][1], ef)

        ordered_chunks = [
            {"chunk_idx": c_idx, "start_frame": bounds[0], "end_frame": bounds[1]}
            for c_idx, bounds in sorted(by_chunk.items(), key=lambda x: x[0])
        ]
        chunk_map[fid] = ordered_chunks

    return chunk_map


def chunks_to_sample_bounds(chunks, sr, total_samples, frames_per_sec=75.0):
    """Converts chunk frame coordinates into sample coordinates clamped to [0, total_samples]."""
    sample_chunks = []
    for ch in chunks:
        s_samp = max(0, min(total_samples, int(round(ch["start_frame"] * sr / frames_per_sec))))
        e_samp = max(0, min(total_samples, int(round(ch["end_frame"] * sr / frames_per_sec))))
        sample_chunks.append({
            "chunk_idx": ch["chunk_idx"],
            "start_frame": ch["start_frame"],
            "end_frame": ch["end_frame"],
            "start_sample": s_samp,
            "end_sample": e_samp,
        })
    return sample_chunks


def split_equal_samples(effective_samples, k):
    """Splits [0, effective_samples) into k parts differing by at most 1 sample."""
    if effective_samples < k:
        raise ValueError(f"Cannot split {effective_samples} samples into {k} non-empty parts.")
    base, rem = divmod(effective_samples, k)
    parts = []
    pos = 0
    for i in range(k):
        length = base + (1 if i < rem else 0)
        parts.append({
            "part_idx": i,
            "start_sample": pos,
            "end_sample": pos + length,
            "chunk_indices": None,
        })
        pos += length
    return parts


def split_respecting_chunks(sample_chunks, k):
    """
    Partitions ordered chunks into k contiguous non-empty parts whose durations are
    as close as possible to equal (exact DP minimizing sum of squared deviations from target length).
    """
    n_chunks = len(sample_chunks)
    if k > n_chunks:
        raise ValueError(
            f"Cannot split {n_chunks} chunk(s) into k={k} parts while respecting chunk borders (need k <= {n_chunks})."
        )

    chunk_lengths = [ch["end_sample"] - ch["start_sample"] for ch in sample_chunks]
    prefix = [0]
    for length in chunk_lengths:
        prefix.append(prefix[-1] + length)

    total_len = prefix[-1]
    target = total_len / k

    # dp[p][i] = min cost to split first i chunks into p parts
    INF = float("inf")
    dp = [[INF] * (n_chunks + 1) for _ in range(k + 1)]
    parent = [[-1] * (n_chunks + 1) for _ in range(k + 1)]
    dp[0][0] = 0.0

    for p in range(1, k + 1):
        for i in range(p, n_chunks - (k - p) + 1):
            for j in range(p - 1, i):
                if dp[p - 1][j] == INF:
                    continue
                seg_len = prefix[i] - prefix[j]
                cost = dp[p - 1][j] + (seg_len - target) ** 2
                if cost < dp[p][i]:
                    dp[p][i] = cost
                    parent[p][i] = j

    # Reconstruct chunk index ranges [j, i) for each part
    ranges = []
    cur = n_chunks
    for p in range(k, 0, -1):
        prev = parent[p][cur]
        ranges.append((prev, cur))
        cur = prev
    ranges.reverse()

    parts = []
    for part_idx, (c_start, c_end) in enumerate(ranges):
        group = sample_chunks[c_start:c_end]
        parts.append({
            "part_idx": part_idx,
            "start_sample": group[0]["start_sample"],
            "end_sample": group[-1]["end_sample"],
            "chunk_indices": [ch["chunk_idx"] for ch in group],
        })
    return parts


def random_non_identity_permutation(k):
    """Returns a random permutation of [0, ..., k-1] guaranteed not to equal the original order."""
    identity = list(range(k))
    perm = identity.copy()
    while perm == identity:
        random.shuffle(perm)
    return perm


def main():
    parser = argparse.ArgumentParser(
        description="Split audio files into k parts (optionally respecting chunk borders and/or ignoring the last chunk) and randomly reorder them."
    )
    parser.add_argument(
        "-i", "--input_dir",
        required=True,
        help="Path to the input folder containing audio files of equal length"
    )
    parser.add_argument(
        "-o", "--output_dir",
        required=True,
        help="Path to the output folder to save the reordered audio files"
    )
    parser.add_argument(
        "-k", "--part_count",
        type=int,
        required=True,
        help="Number of parts k to split each file into (must be >= 2)"
    )
    parser.add_argument(
        "--respect_chunks",
        action="store_true",
        help="Split only on chunk boundaries (requires --json_path from granular detection)"
    )
    parser.add_argument(
        "-j", "--json_path",
        default=None,
        help="Path to granular detection subchunk_scores.json (required when --respect_chunks is set; optional for --ignore_last_chunk)"
    )
    parser.add_argument(
        "--ignore_last_chunk",
        action="store_true",
        help="Trim each file before the start of the last chunk before splitting and reordering (output files will be shorter)"
    )
    parser.add_argument(
        "--m_frames",
        type=int,
        default=32,
        help="Chunk size in latent frames used as fallback when --ignore_last_chunk is set without --json_path (default: 32)"
    )
    parser.add_argument(
        "--frames_per_sec",
        type=float,
        default=75.0,
        help="Codec latent frame rate in Hz (default: 75.0 for 24 kHz EnCodec)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducibility"
    )
    parser.add_argument(
        "--metadata_path",
        default=None,
        help="Optional path to save reordering metadata JSON (defaults to '<output_dir>/reorder_metadata.json')"
    )

    args = parser.parse_args()

    if args.part_count < 2:
        print(f"[ERROR] part_count (k) must be >= 2 to produce a non-identity reordering, got {args.part_count}.")
        sys.exit(1)

    if not os.path.isdir(args.input_dir):
        print(f"[ERROR] Input directory not found: {args.input_dir}")
        sys.exit(1)

    json_path = resolve_json_path(args.json_path) if args.json_path else None
    if args.respect_chunks:
        if not json_path or not os.path.isfile(json_path):
            print("[ERROR] --respect_chunks requires a valid --json_path pointing to subchunk_scores.json.")
            sys.exit(1)

    chunk_map = None
    if json_path:
        if not os.path.isfile(json_path):
            print(f"[ERROR] JSON file not found: {json_path}")
            sys.exit(1)
        chunk_map = load_chunk_map_from_json(json_path)

    seed_used = args.seed if args.seed is not None else random.randrange(sys.maxsize)
    random.seed(seed_used)

    files = get_valid_wav_files(args.input_dir)
    if not files:
        print(f"[ERROR] No valid .wav files found in: {args.input_dir}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[INFO] Seed: {seed_used}")
    print(f"[INFO] Files: {len(files)} | k={args.part_count} | respect_chunks={args.respect_chunks} | ignore_last_chunk={args.ignore_last_chunk}")

    records = []
    expected_length = None

    for fname in tqdm(files, desc=f"Splitting & Reordering (k={args.part_count})"):
        in_path = os.path.join(args.input_dir, fname)
        out_path = os.path.join(args.output_dir, fname)

        info = torchaudio.info(in_path)
        wav, sr = torchaudio.load(in_path)
        total_samples = wav.shape[-1]

        if expected_length is None:
            expected_length = total_samples
        elif total_samples != expected_length:
            print(f"[WARN] File '{fname}' has {total_samples} samples (expected {expected_length}). Proceeding with its own length.")

        # Determine chunk boundaries if JSON is available
        sample_chunks = None
        if chunk_map is not None:
            if fname not in chunk_map:
                raise KeyError(f"File '{fname}' not found in granular detection JSON '{json_path}'.")
            sample_chunks = chunks_to_sample_bounds(
                chunk_map[fname], sr=sr, total_samples=total_samples, frames_per_sec=args.frames_per_sec
            )

        # Compute split parts according to mode + ignore_last_chunk
        if args.respect_chunks:
            active_chunks = sample_chunks[:-1] if args.ignore_last_chunk else sample_chunks
            if not active_chunks:
                raise ValueError(f"No chunks left for '{fname}' after ignoring the last chunk.")
            effective_samples = active_chunks[-1]["end_sample"]
            parts = split_respecting_chunks(active_chunks, args.part_count)
        else:
            if args.ignore_last_chunk:
                if sample_chunks is not None:
                    if len(sample_chunks) <= 1:
                        raise ValueError(f"Not enough chunks in JSON for '{fname}' to ignore the last chunk.")
                    # End of file is right before the start of the last chunk
                    effective_samples = sample_chunks[-1]["start_sample"]
                else:
                    # Analytical fallback using EnCodec chunk size (m_frames / frames_per_sec)
                    chunk_samples = int(round(args.m_frames * sr / args.frames_per_sec))
                    full_chunks, rem = divmod(total_samples, chunk_samples)
                    if rem > 0:
                        effective_samples = full_chunks * chunk_samples
                    else:
                        effective_samples = max(0, (full_chunks - 1) * chunk_samples)
                if effective_samples <= 0:
                    raise ValueError(f"Effective length for '{fname}' after ignoring last chunk is {effective_samples}.")
            else:
                effective_samples = total_samples

            parts = split_equal_samples(effective_samples, args.part_count)

        # Randomly reorder parts (guaranteed != original order)
        perm = random_non_identity_permutation(args.part_count)
        reordered_segments = [wav[:, parts[p_idx]["start_sample"]:parts[p_idx]["end_sample"]] for p_idx in perm]
        reordered_wav = torch.cat(reordered_segments, dim=-1)

        save_kwargs = {}
        if info.encoding and info.encoding != "UNKNOWN":
            save_kwargs["encoding"] = info.encoding
        if info.bits_per_sample and info.bits_per_sample > 0:
            save_kwargs["bits_per_sample"] = info.bits_per_sample

        torchaudio.save(out_path, reordered_wav, sr, **save_kwargs)

        records.append({
            "file_id": fname,
            "sample_rate": sr,
            "original_samples": total_samples,
            "effective_samples": effective_samples,
            "output_samples": int(reordered_wav.shape[-1]),
            "new_order": perm,
            "original_parts": [
                {
                    "part_idx": pt["part_idx"],
                    "start_sample": pt["start_sample"],
                    "end_sample": pt["end_sample"],
                    "start_sec": round(pt["start_sample"] / sr, 6),
                    "end_sec": round(pt["end_sample"] / sr, 6),
                    "duration_sec": round((pt["end_sample"] - pt["start_sample"]) / sr, 6),
                    "chunk_indices": pt["chunk_indices"],
                }
                for pt in parts
            ],
        })

    metadata_out = args.metadata_path or os.path.join(args.output_dir, "reorder_metadata.json")
    os.makedirs(os.path.dirname(os.path.abspath(metadata_out)), exist_ok=True)
    with open(metadata_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": seed_used,
                "part_count": args.part_count,
                "respect_chunks": args.respect_chunks,
                "ignore_last_chunk": args.ignore_last_chunk,
                "json_path": json_path,
                "total_files": len(records),
                "files": records,
            },
            f,
            indent=4,
        )

    print(f"[DONE] Saved {len(records)} reordered WAV file(s) to '{args.output_dir}'.")
    print(f"[DONE] Reordering metadata written to '{metadata_out}'.")


if __name__ == "__main__":
    main()
