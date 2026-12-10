import os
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
DEFAULT_MULTIPLIERS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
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


def format_m_label(m_val):
    fval = float(m_val)
    return str(int(fval)) if fval.is_integer() else str(fval)


def discover_detection_grid(detection_root, thetas=None, multipliers=None):
    """
    Discovers all available (theta, multiplier) subchunk_scores.json files under:
      <detection_root>/<theta>/<m>/subchunk_scores.json
    """
    grid = {}  # (theta_str, m_val) -> info dict
    found_thetas = []
    found_multipliers = []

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

        if multipliers is None:
            m_candidates = []
            for entry in os.listdir(t_dir):
                if os.path.isdir(os.path.join(t_dir, entry)):
                    try:
                        m_candidates.append(float(entry))
                    except ValueError:
                        continue
            m_candidates.sort()
        else:
            m_candidates = [float(m) for m in multipliers]

        for m_val in m_candidates:
            # Check both '1.0' and '1' folder names
            candidates = [str(m_val)]
            if m_val.is_integer():
                candidates.append(str(int(m_val)))
            else:
                candidates.append(f"{m_val:g}")

            json_path = None
            m_label = str(m_val)
            for cand in candidates:
                p = os.path.join(t_dir, cand, "subchunk_scores.json")
                if os.path.isfile(p):
                    json_path = p
                    m_label = cand
                    break

            if json_path is None:
                continue

            if t_str not in found_thetas:
                found_thetas.append(t_str)
            if m_val not in found_multipliers:
                found_multipliers.append(m_val)

            grid[(t_str, m_val)] = {
                "theta": float(t_str),
                "theta_str": t_str,
                "m": m_val,
                "m_label": m_label,
                "json_path": json_path,
            }

    found_thetas.sort(key=lambda x: float(x))
    found_multipliers.sort()
    return grid, found_thetas, found_multipliers


def load_all_data(grid, ignore_last_chunk=False):
    """Loads all subchunk_scores.json files in the grid and indexes them by file_id."""
    all_file_ids = []
    for key, info in grid.items():
        with open(info["json_path"], "r", encoding="utf-8") as f:
            raw = json.load(f)

        info["threshold"] = float(raw.get("threshold", 0.0))
        files_map = {}

        for entry in raw.get("files", []):
            fid = entry["file_id"]
            if fid not in all_file_ids:
                all_file_ids.append(fid)

            sub_pos = filter_subchunks(entry.get("subchunks_pos") or [], ignore_last_chunk=ignore_last_chunk)
            t_pos = np.array([(sc["start_sec"] + sc["end_sec"]) / 2.0 for sc in sub_pos], dtype=float)
            y_pos = np.array([sc["score"] for sc in sub_pos], dtype=float)

            files_map[fid] = {
                "t_pos": t_pos,
                "y_pos": y_pos,
                "mean": float(np.mean(y_pos)) if len(y_pos) > 0 else 0.0,
                "stats": compute_stats_dict(y_pos),
                "pos_global_score_raw": entry.get("pos_global_score"),
            }

        info["files"] = files_map

    return all_file_ids


def export_statistics_csvs(grid, thetas, multipliers, all_file_ids, out_dir):
    """
    Exports:
      1. distribution_stats_theta_<theta>.csv — per-file stats (p5..p95, mean, std) across all multipliers
      2. distribution_stats_all.csv           — combined master CSV across all thetas and multipliers
      3. dataset_summary_by_multiplier.csv    — compact dataset-level summary table per (theta, m)
    """
    stat_keys = [f"p{p}" for p in PERCENTILES] + ["mean", "std"]

    master_header = ["file_id"]
    master_cases = []
    summary_rows = []

    for t_str in thetas:
        t_clean = t_str.replace(".", "_")
        theta_header = ["file_id"]
        theta_cases = []

        for m_val in multipliers:
            if (t_str, m_val) not in grid:
                continue
            m_clean = format_m_label(m_val).replace(".", "_")
            prefix = f"theta_{t_clean}_m_{m_clean}x"
            master_cases.append((t_str, m_val, prefix))
            theta_cases.append((t_str, m_val, prefix))
            for sk in stat_keys:
                master_header.append(f"{prefix}_{sk}")
                theta_header.append(f"{prefix}_{sk}")

            info = grid[(t_str, m_val)]
            file_means = [info["files"][fid]["mean"] for fid in all_file_ids if fid in info["files"]]
            if file_means:
                arr = np.array(file_means, dtype=float)
                p5, p50, p95 = np.percentile(arr, [5, 50, 95])
                summary_rows.append([
                    t_str,
                    m_val,
                    len(arr),
                    round(float(np.mean(arr)), 6),
                    round(float(np.std(arr)), 6),
                    round(float(p5), 6),
                    round(float(p50), 6),
                    round(float(p95), 6),
                ])

        theta_csv_path = os.path.join(out_dir, f"distribution_stats_theta_{t_clean}.csv")
        with open(theta_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(theta_header)
            for fid in all_file_ids:
                row = [fid]
                for (ts, mv, _) in theta_cases:
                    f_data = grid[(ts, mv)]["files"].get(fid)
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
            for (ts, mv, _) in master_cases:
                f_data = grid[(ts, mv)]["files"].get(fid)
                stats = f_data["stats"] if f_data else {sk: None for sk in stat_keys}
                row.extend([stats[sk] for sk in stat_keys])
            writer.writerow(row)
    print(f"[CSV] Saved master statistics CSV -> {master_csv_path}")

    summary_csv_path = os.path.join(out_dir, "dataset_summary_by_multiplier.csv")
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "theta", "multiplier", "num_files",
            "dataset_mean", "dataset_std", "p5_of_means", "median_of_means", "p95_of_means"
        ])
        writer.writerows(summary_rows)
    print(f"[CSV] Saved dataset summary CSV -> {summary_csv_path}")


def plot_dataset_average_vs_multiplier(grid, thetas, multipliers, all_file_ids, out_dir):
    """
    Creates:
      - One separate plot per theta: Speed Multiplier (Ox) vs. Dataset Average Score (Oy)
      - One combined plot comparing all thetas together
    """
    theta_colors = {"0.18": "#1f77b4", "0.36": "#2ca02c"}
    combined_fig, combined_ax = plt.subplots(figsize=(9.5, 5.5))

    for idx_t, t_str in enumerate(thetas):
        m_vals = []
        means = []
        stds = []

        for m_val in multipliers:
            if (t_str, m_val) not in grid:
                continue
            info = grid[(t_str, m_val)]
            file_means = [info["files"][fid]["mean"] for fid in all_file_ids if fid in info["files"]]
            if not file_means:
                continue
            m_vals.append(m_val)
            means.append(float(np.mean(file_means)))
            stds.append(float(np.std(file_means)))

        if not m_vals:
            continue

        m_arr = np.array(m_vals, dtype=float)
        mean_arr = np.array(means, dtype=float)
        std_arr = np.array(stds, dtype=float)
        color = theta_colors.get(t_str, f"C{idx_t}")

        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        ax.plot(m_arr, mean_arr, marker="o", color=color, linewidth=2.4, label=f"Dataset Average Score (θ={t_str})")
        ax.fill_between(m_arr, mean_arr - std_arr, mean_arr + std_arr, color=color, alpha=0.18, label="±1σ across dataset")

        for x_v, y_v in zip(m_arr, mean_arr):
            ax.annotate(f"{y_v:.4f}", (x_v, y_v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=color)

        if 1.0 in m_vals:
            ax.axvline(1.0, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.75, label="Unstretched Baseline (1.0x)")
        ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)

        ax.set_title(f"Whole-Dataset Average Watermark Score vs. Speed Multiplier (θ = {t_str})", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Speed Multiplier (m)", fontsize=10.5)
        ax.set_ylabel("Dataset Average Score", fontsize=10.5)
        ax.set_xticks(m_arr)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=9.5)
        fig.tight_layout()

        t_clean = t_str.replace(".", "_")
        out_path = os.path.join(out_dir, f"dataset_avg_score_vs_multiplier_theta_{t_clean}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[PLOT] Saved global plot (θ={t_str}) -> {out_path}")

        combined_ax.plot(m_arr, mean_arr, marker="o", color=color, linewidth=2.4, label=f"θ = {t_str} (Dataset Mean)")
        combined_ax.fill_between(m_arr, mean_arr - std_arr, mean_arr + std_arr, color=color, alpha=0.14)
        for x_v, y_v in zip(m_arr, mean_arr):
            offset_y = 8 if idx_t % 2 == 0 else -14
            combined_ax.annotate(f"{y_v:.4f}", (x_v, y_v), textcoords="offset points", xytext=(0, offset_y), ha="center", fontsize=8, color=color)

    if 1.0 in multipliers:
        combined_ax.axvline(1.0, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.75, label="Unstretched Baseline (1.0x)")
    combined_ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    combined_ax.set_title("Whole-Dataset Average Watermark Score vs. Speed Multiplier (All θ)", fontsize=11.5, fontweight="bold")
    combined_ax.set_xlabel("Speed Multiplier (m)", fontsize=10.5)
    combined_ax.set_ylabel("Dataset Average Score", fontsize=10.5)
    combined_ax.set_xticks(multipliers)
    combined_ax.grid(True, linestyle="--", alpha=0.4)
    combined_ax.legend(loc="best", fontsize=9.5)
    combined_fig.tight_layout()

    combined_out = os.path.join(out_dir, "dataset_avg_score_vs_multiplier_all_thetas.png")
    combined_fig.savefig(combined_out, dpi=150)
    plt.close(combined_fig)
    print(f"[PLOT] Saved combined global plot -> {combined_out}")


def plot_per_file_stacked(grid, thetas, multipliers, all_file_ids, out_dir, smooth_window=8):
    """
    For each file, generates a single vertically-stacked PNG containing:
      1. One time-series subchunk score plot for every (theta, multiplier) combination
         (overlaying that theta's m=1.0 baseline in grey dash-dot for visual comparison).
      2. One bottom summary plot: Speed Multiplier (Ox) vs. File Average Score (Oy) for both thetas.
    """
    per_file_dir = os.path.join(out_dir, "per_file_plots")
    os.makedirs(per_file_dir, exist_ok=True)

    panels = []
    for t_str in thetas:
        for m_val in multipliers:
            if (t_str, m_val) in grid:
                panels.append((t_str, m_val))

    n_time_panels = len(panels)
    if n_time_panels == 0:
        return

    total_rows = n_time_panels + 1
    theta_colors = {"0.18": "#1f77b4", "0.36": "#2ca02c"}

    print(f"[PLOT] Generating {len(all_file_ids)} per-file stacked plots ({n_time_panels} time panels + 1 summary panel each)...")

    for fid in tqdm(all_file_ids, desc="Per-File Stacked Plots"):
        stem = os.path.splitext(fid)[0]

        fig_height = n_time_panels * 2.25 + 3.8
        fig, axes = plt.subplots(
            nrows=total_rows,
            ncols=1,
            figsize=(13, fig_height),
            gridspec_kw={"height_ratios": [1.0] * n_time_panels + [1.5]},
        )
        if total_rows == 1:
            axes = [axes]

        # --- 1. Time-series panels for each (theta, multiplier) ---
        for idx_p, (t_str, m_val) in enumerate(panels):
            ax = axes[idx_p]
            info = grid[(t_str, m_val)]
            f_data = info["files"].get(fid)
            main_color = theta_colors.get(t_str, "#1f77b4")
            m_lbl = format_m_label(m_val)

            # Overlay unstretched baseline (m = 1.0) on stretched panels for reference
            if m_val != 1.0 and (t_str, 1.0) in grid:
                b_data = grid[(t_str, 1.0)]["files"].get(fid)
                if b_data and len(b_data["t_pos"]) > 0:
                    if smooth_window > 1 and len(b_data["y_pos"]) >= smooth_window:
                        ax.plot(b_data["t_pos"], b_data["y_pos"], color="#7f7f7f", alpha=0.20, linewidth=0.8)
                        ax.plot(
                            b_data["t_pos"], moving_average(b_data["y_pos"], smooth_window),
                            color="#555555", linestyle="-.", linewidth=1.5,
                            label=f"Baseline 1.0x Smoothed (mean={b_data['mean']:.4f})"
                        )
                    else:
                        ax.plot(
                            b_data["t_pos"], b_data["y_pos"], color="#555555", linestyle="-.", linewidth=1.2,
                            label=f"Baseline 1.0x (mean={b_data['mean']:.4f})"
                        )

            max_t = 10.0
            if f_data and len(f_data["t_pos"]) > 0:
                t_pos, y_pos = f_data["t_pos"], f_data["y_pos"]
                max_t = max(float(t_pos[-1]) + 0.1, 10.0)
                if smooth_window > 1 and len(y_pos) >= smooth_window:
                    ax.plot(t_pos, y_pos, color=main_color, alpha=0.28, linewidth=0.9, label=f"{m_lbl}x (53ms raw)")
                    ax.plot(
                        t_pos, moving_average(y_pos, smooth_window),
                        color=main_color, linewidth=2.0,
                        label=f"{m_lbl}x Smoothed (mean={f_data['mean']:.4f})"
                    )
                else:
                    ax.plot(t_pos, y_pos, color=main_color, linewidth=1.4, label=f"{m_lbl}x (mean={f_data['mean']:.4f})")
            else:
                ax.text(0.5, 0.5, f"No data for θ={t_str}, m={m_lbl}x", ha="center", va="center")

            ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
            ax.set_title(
                f"[Panel {idx_p + 1}/{n_time_panels}]  θ = {t_str}  |  Speed Multiplier m = {m_lbl}x  —  {fid}",
                fontsize=10, fontweight="bold", loc="left"
            )
            ax.set_ylabel("Score", fontsize=9)
            ax.set_xlim(0.0, max_t)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="upper right", fontsize=8, ncol=2)

        axes[n_time_panels - 1].set_xlabel("Time (seconds)", fontsize=9.5)

        # --- 2. Bottom summary panel: Multiplier (Ox) vs. File Average Score (Oy) for both thetas ---
        ax_sum = axes[-1]
        all_m_ticks = set()

        for idx_t, t_str in enumerate(thetas):
            xs = []
            ys = []
            for m_val in multipliers:
                if (t_str, m_val) not in grid:
                    continue
                f_data = grid[(t_str, m_val)]["files"].get(fid)
                if not f_data:
                    continue
                xs.append(m_val)
                ys.append(f_data["mean"])
                all_m_ticks.add(m_val)

            if xs:
                c = theta_colors.get(t_str, f"C{idx_t}")
                ax_sum.plot(xs, ys, marker="o", color=c, linewidth=2.3, label=f"θ = {t_str} (File Avg Score)")
                for x_v, y_v in zip(xs, ys):
                    offset_y = 7 if idx_t % 2 == 0 else -13
                    ax_sum.annotate(f"{y_v:.4f}", (x_v, y_v), textcoords="offset points", xytext=(0, offset_y), ha="center", fontsize=8, color=c)

        if 1.0 in all_m_ticks:
            ax_sum.axvline(1.0, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.75, label="Baseline (1.0x)")
        ax_sum.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
        ax_sum.set_title(f"[File Summary] Average Watermark Score vs. Speed Multiplier (Both θ) — {fid}", fontsize=10.5, fontweight="bold", loc="left")
        ax_sum.set_xlabel("Speed Multiplier (m)", fontsize=10)
        ax_sum.set_ylabel("File Average Score", fontsize=9.5)
        if all_m_ticks:
            ax_sum.set_xticks(sorted(all_m_ticks))
        ax_sum.grid(True, linestyle="--", alpha=0.4)
        ax_sum.legend(loc="best", fontsize=8.5)

        fig.suptitle(f"Iteration 7 Time-Stretch (Speed Multiplier) Analysis — {fid}", fontsize=13, fontweight="bold", y=0.999)
        fig.tight_layout(rect=[0, 0, 1, 0.996])

        out_png = os.path.join(per_file_dir, f"{stem}_all_stretch_multipliers.png")
        fig.savefig(out_png, dpi=130)
        plt.close(fig)

    print(f"[DONE] Saved {len(all_file_ids)} per-file stacked plots -> {per_file_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate Iteration 7 time-stretch (speed multiplier) detection results across all multipliers and thetas."
    )
    parser.add_argument(
        "--config", "-c",
        default="../config/iteration7_stretch_config.yaml",
        help="Path to iteration7_stretch_config.yaml (default: ../config/iteration7_stretch_config.yaml)"
    )
    parser.add_argument(
        "--detection_dir", "-d",
        default=None,
        help="Override path to '<general_output_path>/detection' containing '<theta>/<m>/subchunk_scores.json'"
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
    cfg_multipliers = None
    if os.path.isfile(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        general_out = cfg.get("general", {}).get("output_path")
        cfg_multipliers = cfg.get("stretch_attack", {}).get("multipliers")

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

    grid, thetas, multipliers = discover_detection_grid(
        detection_root, thetas=DEFAULT_THETAS, multipliers=cfg_multipliers
    )
    if not grid:
        print(f"[ERROR] No '<theta>/<m>/subchunk_scores.json' files found inside '{detection_root}'.")
        sys.exit(1)

    print(f"[INFO] Found {len(grid)} (θ, m) detection runs across θ={thetas} and m={multipliers}.")
    if args.ignore_last_chunk:
        print("[INFO] --ignore_last_chunk enabled: excluding final chunk from all calculations and plots.")

    all_file_ids = load_all_data(grid, ignore_last_chunk=args.ignore_last_chunk)
    print(f"[INFO] Loaded {len(all_file_ids)} unique files across the dataset.")

    # 1. Export statistics CSVs
    export_statistics_csvs(grid, thetas, multipliers, all_file_ids, out_dir)

    # 2. Global plots: Average Score vs. Speed Multiplier (per theta + combined)
    plot_dataset_average_vs_multiplier(grid, thetas, multipliers, all_file_ids, out_dir)

    # 3. Per-file stacked plots (all multipliers + file avg score vs. multiplier)
    files_to_plot = all_file_ids[:args.max_file_plots] if args.max_file_plots else all_file_ids
    plot_per_file_stacked(grid, thetas, multipliers, files_to_plot, out_dir, smooth_window=args.smooth_window)


if __name__ == "__main__":
    main()
