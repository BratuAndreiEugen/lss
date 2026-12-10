import os
import re
import sys
import csv
import json
import yaml
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm


DEFAULT_THETAS = [0.18, 0.36]
DEFAULT_CODECS = ["mp3", "aac", "opus"]
PERCENTILES = [5, 10, 15, 20, 25, 50, 75, 80, 85, 90, 95]


def moving_average(values, window):
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def filter_subchunks(subchunks, ignore_last_chunk=False):
    if not subchunks:
        return []
    if ignore_last_chunk:
        last_chunk = max(sc["chunk_idx"] for sc in subchunks)
        return [sc for sc in subchunks if sc["chunk_idx"] < last_chunk]
    return subchunks


def compute_stats_dict(scores):
    if scores is None or len(scores) == 0:
        res = {f"p{p}": None for p in PERCENTILES}
        res["mean"] = None
        res["std"] = None
        return res
    pct_vals = np.percentile(scores, PERCENTILES)
    res = {f"p{p}": round(float(val), 6) for p, val in zip(PERCENTILES, pct_vals)}
    res["mean"] = round(float(np.mean(scores)), 6)
    res["std"] = round(float(np.std(scores)), 6)
    return res


def resolve_baseline_json(baseline_input, theta_str):
    """
    Optionally resolves an uncompressed baseline subchunk_scores.json for a given theta.
    Supports direct file, '<dir>/subchunk_scores.json', '<dir>/<theta>/subchunk_scores.json',
    '<dir>/<theta>/0ms/subchunk_scores.json', or '<dir>/<theta>_*/subchunk_scores.json'.
    """
    if not baseline_input:
        return None
    if os.path.isfile(baseline_input):
        return baseline_input
    if not os.path.isdir(baseline_input):
        return None

    direct = os.path.join(baseline_input, "subchunk_scores.json")
    if os.path.isfile(direct):
        return direct

    for cand in [
        os.path.join(baseline_input, theta_str, "subchunk_scores.json"),
        os.path.join(baseline_input, theta_str, "0ms", "subchunk_scores.json"),
        os.path.join(baseline_input, theta_str, "1.0", "subchunk_scores.json"),
        os.path.join(baseline_input, theta_str, "1", "subchunk_scores.json"),
    ]:
        if os.path.isfile(cand):
            return cand

    for entry in sorted(os.listdir(baseline_input)):
        if entry.startswith(f"{theta_str}_") or entry.startswith(f"{theta_str}-"):
            cand = os.path.join(baseline_input, entry, "subchunk_scores.json")
            if os.path.isfile(cand):
                return cand

    return None


def load_json_file_scores(json_path, field_name="subchunks_pos", ignore_last_chunk=False):
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    threshold = float(raw.get("threshold", 0.0))
    files_map = {}
    file_ids = []

    for entry in raw.get("files", []):
        fid = entry["file_id"]
        file_ids.append(fid)
        subchunks = entry.get(field_name)
        if not subchunks:
            fallback = "subchunks_neg" if field_name == "subchunks_pos" else "subchunks_pos"
            subchunks = entry.get(fallback) or []
        subchunks = filter_subchunks(subchunks, ignore_last_chunk=ignore_last_chunk)

        t_arr = np.array([(sc["start_sec"] + sc["end_sec"]) / 2.0 for sc in subchunks], dtype=float)
        y_arr = np.array([sc["score"] for sc in subchunks], dtype=float)
        files_map[fid] = {
            "t": t_arr,
            "y": y_arr,
            "mean": float(np.mean(y_arr)) if len(y_arr) > 0 else 0.0,
            "stats": compute_stats_dict(y_arr),
        }

    return threshold, files_map, file_ids


def discover_compression_grid(detection_root, thetas=None, codec_bitrates_cfg=None):
    """
    Discovers all available (theta, codec, bitrate_kbps) subchunk_scores.json files under:
      <detection_root>/<theta>/<codec>/<br>kbps/subchunk_scores.json
    """
    grid = {}  # (theta_str, codec, bitrate_int) -> info dict
    found_thetas = []
    found_codecs = []
    bitrates_by_codec = {}

    if thetas is None:
        theta_candidates = [
            d for d in sorted(os.listdir(detection_root))
            if os.path.isdir(os.path.join(detection_root, d))
        ]
    else:
        theta_candidates = [str(t) for t in thetas]

    for t_str in theta_candidates:
        t_dir = os.path.join(detection_root, t_str)
        if not os.path.isdir(t_dir):
            continue

        codecs_to_scan = (
            list(codec_bitrates_cfg.keys())
            if codec_bitrates_cfg
            else [c for c in DEFAULT_CODECS if os.path.isdir(os.path.join(t_dir, c))]
        )
        # Also pick up any extra codec subdirectories not in DEFAULT_CODECS
        for entry in sorted(os.listdir(t_dir)):
            if os.path.isdir(os.path.join(t_dir, entry)) and entry not in codecs_to_scan:
                codecs_to_scan.append(entry)

        for codec in codecs_to_scan:
            c_dir = os.path.join(t_dir, codec)
            if not os.path.isdir(c_dir):
                continue

            allowed_br = set(int(b) for b in codec_bitrates_cfg[codec]) if (codec_bitrates_cfg and codec in codec_bitrates_cfg) else None

            for br_entry in sorted(os.listdir(c_dir)):
                br_dir = os.path.join(c_dir, br_entry)
                if not os.path.isdir(br_dir):
                    continue
                m = re.match(r"^(\d+)(?:kbps|k)?$", br_entry, re.IGNORECASE)
                if not m:
                    continue
                br_val = int(m.group(1))
                if allowed_br is not None and br_val not in allowed_br:
                    continue

                json_path = os.path.join(br_dir, "subchunk_scores.json")
                if not os.path.isfile(json_path):
                    continue

                if t_str not in found_thetas:
                    found_thetas.append(t_str)
                if codec not in found_codecs:
                    found_codecs.append(codec)
                bitrates_by_codec.setdefault(codec, set()).add(br_val)

                grid[(t_str, codec, br_val)] = {
                    "theta": float(t_str),
                    "theta_str": t_str,
                    "codec": codec,
                    "bitrate": br_val,
                    "json_path": json_path,
                }

    found_thetas.sort(key=lambda x: float(x))
    ordered_codecs = [c for c in DEFAULT_CODECS if c in found_codecs]
    ordered_codecs.extend(sorted(c for c in found_codecs if c not in ordered_codecs))
    sorted_bitrates_by_codec = {c: sorted(bitrates_by_codec[c]) for c in ordered_codecs}

    return grid, found_thetas, ordered_codecs, sorted_bitrates_by_codec


def load_all_data(grid, baseline_paths, thetas, ignore_last_chunk=False, baseline_field="subchunks_pos"):
    all_file_ids = []
    baselines = {}

    for t_str in thetas:
        b_path = baseline_paths.get(t_str)
        if b_path and os.path.isfile(b_path):
            thr, files_map, fids = load_json_file_scores(
                b_path, field_name=baseline_field, ignore_last_chunk=ignore_last_chunk
            )
            baselines[t_str] = {"json_path": b_path, "threshold": thr, "files": files_map}
            for fid in fids:
                if fid not in all_file_ids:
                    all_file_ids.append(fid)
            print(f"[INFO] Loaded uncompressed baseline for θ={t_str}: {b_path} ({len(files_map)} files)")

    for key, info in grid.items():
        thr, files_map, fids = load_json_file_scores(
            info["json_path"], field_name="subchunks_pos", ignore_last_chunk=ignore_last_chunk
        )
        info["threshold"] = thr
        info["files"] = files_map
        for fid in fids:
            if fid not in all_file_ids:
                all_file_ids.append(fid)

    return all_file_ids, baselines


def export_statistics_csvs(grid, baselines, thetas, codecs, bitrates_by_codec, all_file_ids, out_dir):
    """
    Exports:
      1. distribution_stats_theta_<theta>.csv — per-file stats (p5..p95, mean, std) across all (codec, bitrate)
      2. distribution_stats_all.csv           — combined master CSV across all thetas and codecs
      3. dataset_summary_by_compression.csv   — compact dataset-level summary per (theta, codec, bitrate_kbps)
    """
    stat_keys = [f"p{p}" for p in PERCENTILES] + ["mean", "std"]
    master_header = ["file_id"]
    master_cases = []
    summary_rows = []

    for t_str in thetas:
        t_clean = t_str.replace(".", "_")
        theta_header = ["file_id"]
        theta_cases = []

        if t_str in baselines:
            prefix = f"theta_{t_clean}_uncompressed"
            master_cases.append(("baseline", t_str, None, None, prefix))
            theta_cases.append(("baseline", t_str, None, None, prefix))
            for sk in stat_keys:
                master_header.append(f"{prefix}_{sk}")
                theta_header.append(f"{prefix}_{sk}")

            b_files = baselines[t_str]["files"]
            b_means = [b_files[fid]["mean"] for fid in all_file_ids if fid in b_files]
            if b_means:
                arr = np.array(b_means, dtype=float)
                p5, p50, p95 = np.percentile(arr, [5, 50, 95])
                summary_rows.append([
                    t_str, "uncompressed", "baseline", len(arr),
                    round(float(np.mean(arr)), 6), round(float(np.std(arr)), 6),
                    round(float(p5), 6), round(float(p50), 6), round(float(p95), 6),
                ])

        for codec in codecs:
            for br in bitrates_by_codec[codec]:
                if (t_str, codec, br) not in grid:
                    continue
                prefix = f"theta_{t_clean}_{codec}_{br}kbps"
                master_cases.append(("attack", t_str, codec, br, prefix))
                theta_cases.append(("attack", t_str, codec, br, prefix))
                for sk in stat_keys:
                    master_header.append(f"{prefix}_{sk}")
                    theta_header.append(f"{prefix}_{sk}")

                info = grid[(t_str, codec, br)]
                f_means = [info["files"][fid]["mean"] for fid in all_file_ids if fid in info["files"]]
                if f_means:
                    arr = np.array(f_means, dtype=float)
                    p5, p50, p95 = np.percentile(arr, [5, 50, 95])
                    summary_rows.append([
                        t_str, codec, br, len(arr),
                        round(float(np.mean(arr)), 6), round(float(np.std(arr)), 6),
                        round(float(p5), 6), round(float(p50), 6), round(float(p95), 6),
                    ])

        theta_csv_path = os.path.join(out_dir, f"distribution_stats_theta_{t_clean}.csv")
        with open(theta_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(theta_header)
            for fid in all_file_ids:
                row = [fid]
                for (kind, ts, codec, br, _) in theta_cases:
                    f_data = baselines[ts]["files"].get(fid) if kind == "baseline" else grid[(ts, codec, br)]["files"].get(fid)
                    stats = f_data["stats"] if f_data else {sk: None for sk in stat_keys}
                    row.extend([stats[sk] for sk in stat_keys])
                writer.writerow(row)
        print(f"[CSV] Saved θ={t_str} statistics CSV -> {theta_csv_path}")

    master_csv_path = os.path.join(out_dir, "distribution_stats_all.csv")
    with open(master_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(master_header)
        for fid in all_file_ids:
            row = [fid]
            for (kind, ts, codec, br, _) in master_cases:
                f_data = baselines[ts]["files"].get(fid) if kind == "baseline" else grid[(ts, codec, br)]["files"].get(fid)
                stats = f_data["stats"] if f_data else {sk: None for sk in stat_keys}
                row.extend([stats[sk] for sk in stat_keys])
            writer.writerow(row)
    print(f"[CSV] Saved master statistics CSV -> {master_csv_path}")

    summary_csv_path = os.path.join(out_dir, "dataset_summary_by_compression.csv")
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "theta", "codec", "bitrate_kbps", "num_files",
            "dataset_mean", "dataset_std", "p5_of_means", "median_of_means", "p95_of_means"
        ])
        writer.writerows(summary_rows)
    print(f"[CSV] Saved dataset summary CSV -> {summary_csv_path}")


def plot_global_compression_dependency(grid, baselines, thetas, codecs, bitrates_by_codec, all_file_ids, out_dir):
    """
    Creates:
      1. One plot per codec (mp3, aac, opus) showing Bitrate (kbps) vs. Dataset Average Score for BOTH thetas.
      2. Separate per-theta overview bar/error plots across all (codec, bitrate) pairs.
      3. One multi-panel overview comparing MP3, AAC, and OPUS side-by-side for both thetas.
    """
    theta_colors = {"0.18": "#1f77b4", "0.36": "#2ca02c"}

    # 1. Per-codec plots (both thetas on the same graph)
    for codec in codecs:
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        br_list = bitrates_by_codec[codec]

        for idx_t, t_str in enumerate(thetas):
            xs = []
            means = []
            stds = []
            for br in br_list:
                if (t_str, codec, br) not in grid:
                    continue
                info = grid[(t_str, codec, br)]
                f_means = [info["files"][fid]["mean"] for fid in all_file_ids if fid in info["files"]]
                if not f_means:
                    continue
                xs.append(br)
                means.append(float(np.mean(f_means)))
                stds.append(float(np.std(f_means)))

            if not xs:
                continue

            x_arr = np.array(xs, dtype=float)
            m_arr = np.array(means, dtype=float)
            s_arr = np.array(stds, dtype=float)
            color = theta_colors.get(t_str, f"C{idx_t}")

            ax.plot(x_arr, m_arr, marker="o", color=color, linewidth=2.4, label=f"θ = {t_str} ({codec.upper()} Mean)")
            ax.fill_between(x_arr, m_arr - s_arr, m_arr + s_arr, color=color, alpha=0.16, label=f"θ = {t_str} (±1σ)")

            for x_v, y_v in zip(x_arr, m_arr):
                offset_y = 8 if idx_t % 2 == 0 else -14
                ax.annotate(f"{y_v:.4f}", (x_v, y_v), textcoords="offset points", xytext=(0, offset_y), ha="center", fontsize=8.5, color=color)

            # Optional uncompressed baseline horizontal line
            if t_str in baselines:
                b_files = baselines[t_str]["files"]
                b_vals = [b_files[fid]["mean"] for fid in all_file_ids if fid in b_files]
                if b_vals:
                    b_mean = float(np.mean(b_vals))
                    ax.axhline(b_mean, color=color, linestyle="--", linewidth=1.3, alpha=0.75, label=f"θ = {t_str} Uncompressed ({b_mean:.4f})")

        ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.set_title(f"Whole-Dataset Average Watermark Score vs. {codec.upper()} Bitrate", fontsize=11.5, fontweight="bold")
        ax.set_xlabel(f"{codec.upper()} Bitrate (kbps)", fontsize=10.5)
        ax.set_ylabel("Dataset Average Score", fontsize=10.5)
        ax.set_xticks(br_list)
        ax.set_xticklabels([f"{br} kbps" for br in br_list])
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=8.5)
        fig.tight_layout()

        out_path = os.path.join(out_dir, f"dataset_avg_score_vs_bitrate_{codec}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[PLOT] Saved global {codec.upper()} plot -> {out_path}")

    # 2. Per-theta grouped bar chart across ALL compression algorithms & bitrates
    all_labels = []
    all_keys = []
    for codec in codecs:
        for br in bitrates_by_codec[codec]:
            all_labels.append(f"{codec.upper()}\n{br} kbps")
            all_keys.append((codec, br))

    if all_keys:
        for idx_t, t_str in enumerate(thetas):
            t_clean = t_str.replace(".", "_")
            color = theta_colors.get(t_str, f"C{idx_t}")
            labels = []
            means = []
            stds = []
            bar_colors = []

            if t_str in baselines:
                b_files = baselines[t_str]["files"]
                b_vals = [b_files[fid]["mean"] for fid in all_file_ids if fid in b_files]
                if b_vals:
                    labels.append("Uncompressed\n(Baseline)")
                    means.append(float(np.mean(b_vals)))
                    stds.append(float(np.std(b_vals)))
                    bar_colors.append("#555555")

            codec_palette = {"mp3": "#1f77b4", "aac": "#ff7f0e", "opus": "#2ca02c"}
            for (codec, br), lbl in zip(all_keys, all_labels):
                if (t_str, codec, br) not in grid:
                    continue
                info = grid[(t_str, codec, br)]
                f_means = [info["files"][fid]["mean"] for fid in all_file_ids if fid in info["files"]]
                if not f_means:
                    continue
                labels.append(lbl)
                means.append(float(np.mean(f_means)))
                stds.append(float(np.std(f_means)))
                bar_colors.append(codec_palette.get(codec, color))

            if not labels:
                continue

            fig, ax = plt.subplots(figsize=(max(8.5, len(labels) * 1.3), 5.4))
            x_pos = np.arange(len(labels))
            bars = ax.bar(x_pos, means, yerr=stds, capsize=5, color=bar_colors, alpha=0.85, edgecolor="black", linewidth=0.7)
            for bar, m_v, s_v in zip(bars, means, stds):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    m_v + s_v + 0.002,
                    f"{m_v:.4f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold"
                )

            ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
            ax.set_title(f"Whole-Dataset Average Watermark Score Across All Compressions (θ = {t_str})", fontsize=11.5, fontweight="bold")
            ax.set_ylabel("Dataset Average Score (±1σ)", fontsize=10.5)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, fontsize=9.5)
            ax.grid(True, axis="y", linestyle="--", alpha=0.4)
            fig.tight_layout()

            out_path = os.path.join(out_dir, f"dataset_avg_score_all_compressions_theta_{t_clean}.png")
            fig.savefig(out_path, dpi=150)
            plt.close(fig)
            print(f"[PLOT] Saved global overview bar plot (θ={t_str}) -> {out_path}")

        # 3. Side-by-side subplots across all codecs comparing both thetas
        n_codecs = len(codecs)
        fig, axes = plt.subplots(1, n_codecs, figsize=(5.2 * n_codecs, 4.8), sharey=True)
        if n_codecs == 1:
            axes = [axes]

        for ax, codec in zip(axes, codecs):
            br_list = bitrates_by_codec[codec]
            for idx_t, t_str in enumerate(thetas):
                xs, means, stds = [], [], []
                for br in br_list:
                    if (t_str, codec, br) not in grid:
                        continue
                    info = grid[(t_str, codec, br)]
                    f_means = [info["files"][fid]["mean"] for fid in all_file_ids if fid in info["files"]]
                    if f_means:
                        xs.append(br)
                        means.append(float(np.mean(f_means)))
                        stds.append(float(np.std(f_means)))
                if xs:
                    c = theta_colors.get(t_str, f"C{idx_t}")
                    ax.plot(xs, means, marker="o", color=c, linewidth=2.2, label=f"θ = {t_str}")
                    ax.fill_between(xs, np.array(means) - np.array(stds), np.array(means) + np.array(stds), color=c, alpha=0.14)
                    if t_str in baselines:
                        b_vals = [baselines[t_str]["files"][fid]["mean"] for fid in all_file_ids if fid in baselines[t_str]["files"]]
                        if b_vals:
                            ax.axhline(float(np.mean(b_vals)), color=c, linestyle="--", linewidth=1.1, alpha=0.7)
            ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
            ax.set_title(f"{codec.upper()}", fontsize=11, fontweight="bold")
            ax.set_xlabel("Bitrate (kbps)", fontsize=9.5)
            ax.set_xticks(br_list)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(loc="best", fontsize=8.5)

        axes[0].set_ylabel("Dataset Average Score", fontsize=10)
        fig.suptitle("Whole-Dataset Average Watermark Score vs. Compression Parameters (All Codecs & θ)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        comp_out = os.path.join(out_dir, "dataset_avg_score_all_codecs_comparison.png")
        fig.savefig(comp_out, dpi=150)
        plt.close(fig)
        print(f"[PLOT] Saved side-by-side codecs comparison plot -> {comp_out}")


def plot_per_file_stacked(grid, baselines, thetas, codecs, bitrates_by_codec, files_to_plot, out_dir, smooth_window=8):
    """
    For each audio file, creates a single vertically-stacked PNG containing:
      1. Time-series subchunk score plots for ALL compression outputs (every theta x codec x bitrate),
         with optional uncompressed baseline overlaid in grey dash-dot.
      2. One summary panel per compression codec (mp3, aac, opus) showing Bitrate (Ox) vs. File Average Score (Oy)
         for BOTH thetas.
    """
    per_file_dir = os.path.join(out_dir, "per_file_plots")
    os.makedirs(per_file_dir, exist_ok=True)

    attack_panels = []
    for t_str in thetas:
        for codec in codecs:
            for br in bitrates_by_codec[codec]:
                if (t_str, codec, br) in grid:
                    attack_panels.append((t_str, codec, br))

    n_attack_panels = len(attack_panels)
    n_summary_panels = len(codecs)
    total_rows = n_attack_panels + n_summary_panels
    if total_rows == 0:
        return

    theta_colors = {"0.18": "#1f77b4", "0.36": "#2ca02c"}
    print(
        f"[PLOT] Generating {len(files_to_plot)} per-file stacked plots "
        f"({n_attack_panels} compression panels + {n_summary_panels} codec summary panels each)..."
    )

    for fid in tqdm(files_to_plot, desc="Per-File Stacked Plots"):
        stem = os.path.splitext(fid)[0]

        fig_height = n_attack_panels * 2.25 + n_summary_panels * 3.2 + 0.8
        fig, axes = plt.subplots(
            nrows=total_rows,
            ncols=1,
            figsize=(13, fig_height),
            gridspec_kw={"height_ratios": [1.0] * n_attack_panels + [1.4] * n_summary_panels},
        )
        if total_rows == 1:
            axes = [axes]

        # --- 1. Time-series panels for every (theta, codec, bitrate) ---
        for idx_p, (t_str, codec, br) in enumerate(attack_panels):
            ax = axes[idx_p]
            info = grid[(t_str, codec, br)]
            f_data = info["files"].get(fid)
            b_data = baselines[t_str]["files"].get(fid) if t_str in baselines else None
            main_color = theta_colors.get(t_str, "#1f77b4")

            if b_data and len(b_data["t"]) > 0:
                if smooth_window > 1 and len(b_data["y"]) >= smooth_window:
                    ax.plot(b_data["t"], b_data["y"], color="#7f7f7f", alpha=0.20, linewidth=0.8)
                    ax.plot(
                        b_data["t"], moving_average(b_data["y"], smooth_window),
                        color="#555555", linestyle="-.", linewidth=1.5,
                        label=f"Uncompressed Smoothed (mean={b_data['mean']:.4f})"
                    )
                else:
                    ax.plot(
                        b_data["t"], b_data["y"], color="#555555", linestyle="-.", linewidth=1.2,
                        label=f"Uncompressed (mean={b_data['mean']:.4f})"
                    )

            max_t = 10.0
            if f_data and len(f_data["t"]) > 0:
                max_t = max(float(f_data["t"][-1]) + 0.1, 10.0)
                if smooth_window > 1 and len(f_data["y"]) >= smooth_window:
                    ax.plot(f_data["t"], f_data["y"], color=main_color, alpha=0.28, linewidth=0.9, label=f"{codec.upper()} {br}k (53ms raw)")
                    ax.plot(
                        f_data["t"], moving_average(f_data["y"], smooth_window),
                        color=main_color, linewidth=2.0,
                        label=f"{codec.upper()} {br}k Smoothed (mean={f_data['mean']:.4f})"
                    )
                else:
                    ax.plot(
                        f_data["t"], f_data["y"], color=main_color, linewidth=1.4,
                        label=f"{codec.upper()} {br}k (mean={f_data['mean']:.4f})"
                    )
            else:
                ax.text(0.5, 0.5, f"No data for θ={t_str}, {codec} {br}kbps", ha="center", va="center")

            ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
            ax.set_title(
                f"[Panel {idx_p + 1}/{n_attack_panels}]  θ = {t_str}  |  {codec.upper()} @ {br} kbps  —  {fid}",
                fontsize=10, fontweight="bold", loc="left"
            )
            ax.set_ylabel("Score", fontsize=9)
            ax.set_xlim(0.0, max_t)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="upper right", fontsize=8, ncol=2)

        if n_attack_panels > 0:
            axes[n_attack_panels - 1].set_xlabel("Time (seconds)", fontsize=9.5)

        # --- 2. One summary panel per codec: Bitrate (Ox) vs. File Average Score (Oy) for BOTH thetas ---
        for idx_c, codec in enumerate(codecs):
            ax_sum = axes[n_attack_panels + idx_c]
            br_list = bitrates_by_codec[codec]

            for idx_t, t_str in enumerate(thetas):
                xs, ys = [], []
                for br in br_list:
                    if (t_str, codec, br) not in grid:
                        continue
                    f_data = grid[(t_str, codec, br)]["files"].get(fid)
                    if f_data:
                        xs.append(br)
                        ys.append(f_data["mean"])

                c = theta_colors.get(t_str, f"C{idx_t}")
                if xs:
                    ax_sum.plot(xs, ys, marker="o", color=c, linewidth=2.3, label=f"θ = {t_str} ({codec.upper()} File Avg)")
                    for x_v, y_v in zip(xs, ys):
                        offset_y = 7 if idx_t % 2 == 0 else -13
                        ax_sum.annotate(f"{y_v:.4f}", (x_v, y_v), textcoords="offset points", xytext=(0, offset_y), ha="center", fontsize=8, color=c)

                if t_str in baselines and fid in baselines[t_str]["files"]:
                    b_mean = baselines[t_str]["files"][fid]["mean"]
                    ax_sum.axhline(b_mean, color=c, linestyle="--", linewidth=1.2, alpha=0.75, label=f"θ = {t_str} Uncompressed ({b_mean:.4f})")

            ax_sum.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
            ax_sum.set_title(
                f"[File Summary — {codec.upper()}] Average Watermark Score vs. Bitrate (Both θ) — {fid}",
                fontsize=10.5, fontweight="bold", loc="left"
            )
            ax_sum.set_xlabel(f"{codec.upper()} Bitrate (kbps)", fontsize=9.5)
            ax_sum.set_ylabel("File Average Score", fontsize=9.5)
            ax_sum.set_xticks(br_list)
            ax_sum.set_xticklabels([f"{br} kbps" for br in br_list])
            ax_sum.grid(True, linestyle="--", alpha=0.4)
            ax_sum.legend(loc="best", fontsize=8.5, ncol=2)

        fig.suptitle(f"Iteration 8 Benign Compression Analysis — {fid}", fontsize=13, fontweight="bold", y=0.999)
        fig.tight_layout(rect=[0, 0, 1, 0.996])

        out_png = os.path.join(per_file_dir, f"{stem}_all_compressions.png")
        fig.savefig(out_png, dpi=130)
        plt.close(fig)

    print(f"[DONE] Saved {len(files_to_plot)} per-file stacked plots -> {per_file_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate Iteration 8 benign compression detection results across MP3, AAC, OPUS bitrates and thetas."
    )
    parser.add_argument(
        "--config", "-c",
        default="../config/iteration8_compression_config.yaml",
        help="Path to iteration8_compression_config.yaml (default: ../config/iteration8_compression_config.yaml)"
    )
    parser.add_argument(
        "--detection_dir", "-d",
        default=None,
        help="Override path to '<general_output_path>/detection' containing '<theta>/<codec>/<br>kbps/subchunk_scores.json'"
    )
    parser.add_argument(
        "--baseline_dir", "-b",
        default=None,
        help="Optional folder containing uncompressed baseline detection JSONs (e.g. '../../iteration5_files/detection' or folder with '<theta>/subchunk_scores.json')"
    )
    parser.add_argument(
        "--baseline_0_18",
        default=None,
        help="Optional explicit path to uncompressed baseline folder/JSON for theta=0.18"
    )
    parser.add_argument(
        "--baseline_0_36",
        default=None,
        help="Optional explicit path to uncompressed baseline folder/JSON for theta=0.36"
    )
    parser.add_argument(
        "--baseline_field",
        choices=["subchunks_pos", "subchunks_neg"],
        default="subchunks_pos",
        help="Subchunk field to read from baseline JSON (default: subchunks_pos)"
    )
    parser.add_argument(
        "--output_dir", "-o",
        default=None,
        help="Directory to save aggregated plots and CSVs (defaults to '<general_output_path>/aggregated_results')"
    )
    parser.add_argument(
        "-w", "--smooth_window",
        type=int,
        default=8,
        help="Moving average window in subchunks for time-series plots (8 subchunks ≈ 0.43s; 1 to disable)"
    )
    parser.add_argument(
        "--ignore_last_chunk",
        action="store_true",
        help="Ignore all subchunks belonging to the last chunk of each file"
    )
    parser.add_argument(
        "--max_file_plots",
        type=int,
        default=None,
        help="Optional limit on the number of per-file stacked plots to generate (default: all files)"
    )

    args = parser.parse_args()

    general_out = None
    codec_bitrates_cfg = {}
    cfg_baseline_dir = None

    if os.path.isfile(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        general_out = cfg.get("general", {}).get("output_path")
        cfg_baseline_dir = cfg.get("general", {}).get("baseline_detection_dir")
        comp_cfg = cfg.get("compression", {})
        for codec in DEFAULT_CODECS:
            if codec in comp_cfg and isinstance(comp_cfg[codec], list):
                codec_bitrates_cfg[codec] = comp_cfg[codec]

    detection_root = args.detection_dir
    if detection_root is None:
        if general_out is None:
            print("[ERROR] Could not resolve detection directory from config. Pass --detection_dir explicitly.")
            sys.exit(1)
        detection_root = os.path.join(general_out, "detection")

    if not os.path.isdir(detection_root):
        print(f"[ERROR] Detection root directory not found: {detection_root}")
        sys.exit(1)

    out_dir = args.output_dir or os.path.join(general_out or os.path.dirname(detection_root), "aggregated_results")
    os.makedirs(out_dir, exist_ok=True)

    grid, thetas, codecs, bitrates_by_codec = discover_compression_grid(
        detection_root, thetas=DEFAULT_THETAS, codec_bitrates_cfg=codec_bitrates_cfg or None
    )
    if not grid:
        print(f"[ERROR] No '<theta>/<codec>/<br>kbps/subchunk_scores.json' files found inside '{detection_root}'.")
        sys.exit(1)

    print(f"[INFO] Found {len(grid)} compression detection runs: θ={thetas}, codecs={bitrates_by_codec}.")
    if args.ignore_last_chunk:
        print("[INFO] --ignore_last_chunk enabled: excluding final chunk from all calculations and plots.")

    # Resolve optional uncompressed baseline JSONs
    baseline_root = args.baseline_dir or cfg_baseline_dir
    explicit_baselines = {"0.18": args.baseline_0_18, "0.36": args.baseline_0_36}
    baseline_paths = {}
    for t_str in thetas:
        src = explicit_baselines.get(t_str) or baseline_root
        baseline_paths[t_str] = resolve_baseline_json(src, t_str)

    all_file_ids, baselines = load_all_data(
        grid, baseline_paths, thetas,
        ignore_last_chunk=args.ignore_last_chunk,
        baseline_field=args.baseline_field,
    )
    print(f"[INFO] Loaded {len(all_file_ids)} unique files across the dataset.")

    # 1. Export statistics CSVs
    export_statistics_csvs(grid, baselines, thetas, codecs, bitrates_by_codec, all_file_ids, out_dir)

    # 2. Global plots: per codec (both thetas), per-theta overview bars, and side-by-side codecs comparison
    plot_global_compression_dependency(grid, baselines, thetas, codecs, bitrates_by_codec, all_file_ids, out_dir)

    # 3. Per-file stacked plots (all compression outputs + per-codec bitrate dependency for both thetas)
    files_to_plot = all_file_ids[:args.max_file_plots] if args.max_file_plots else all_file_ids
    plot_per_file_stacked(
        grid, baselines, thetas, codecs, bitrates_by_codec, files_to_plot, out_dir,
        smooth_window=args.smooth_window
    )


if __name__ == "__main__":
    main()
