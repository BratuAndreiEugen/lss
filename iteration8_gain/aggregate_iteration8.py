import os
import re
import sys
import csv
import json
import yaml
import argparse
import numpy as np
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm


DEFAULT_THETAS = [0.18, 0.36]
DEFAULT_GAINS = [-10, -6, -3, 3, 6, 10]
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


def format_gain_label(gain_val):
    """Formats numeric gain cleanly: -6.0 -> '-6', 3.5 -> '3.5'."""
    fval = float(gain_val)
    return str(int(fval)) if fval.is_integer() else str(fval)


def resolve_baseline_json(baseline_input, theta_str):
    """Resolves an optional pre-attack (0 dB) subchunk_scores.json for a given theta."""
    if not baseline_input:
        return None
    if os.path.isfile(baseline_input):
        return baseline_input
    if not os.path.isdir(baseline_input):
        return None

    direct = os.path.join(baseline_input, "subchunk_scores.json")
    if os.path.isfile(direct):
        return direct

    t_candidates = [
        os.path.join(baseline_input, theta_str, "subchunk_scores.json"),
        os.path.join(baseline_input, theta_str, "0dB", "subchunk_scores.json"),
        os.path.join(baseline_input, theta_str, "0ms", "subchunk_scores.json"),
        os.path.join(baseline_input, theta_str, "1.0", "subchunk_scores.json"),
    ]
    for cand in t_candidates:
        if os.path.isfile(cand):
            return cand

    return None


def discover_detection_grid(detection_root, thetas=None, gains=None):
    """
    Discovers all available (theta, gain_db) subchunk_scores.json files under:
      <detection_root>/<theta>/<gain>dB/subchunk_scores.json
    """
    grid = {}
    found_thetas = []
    found_gains = []

    if thetas is None:
        thetas = [
            d for d in sorted(os.listdir(detection_root))
            if os.path.isdir(os.path.join(detection_root, d))
        ]
    else:
        thetas = [str(t) for t in thetas]

    for t_str in thetas:
        t_dir = os.path.join(detection_root, t_str)
        if not os.path.isdir(t_dir):
            continue

        if gains is None:
            gain_candidates = []
            for entry in os.listdir(t_dir):
                m = re.match(r"^(-?[0-9]+(?:\.[0-9]+)?)(?:dB)?$", entry)
                if m and os.path.isdir(os.path.join(t_dir, entry)):
                    gain_candidates.append(float(m.group(1)))
            gain_candidates.sort()
        else:
            gain_candidates = [float(g) for g in gains]

        for g_val in gain_candidates:
            g_label = format_gain_label(g_val)
            candidates = [f"{g_label}dB", f"{g_val}dB", g_label, str(g_val)]

            json_path = None
            for folder_name in dict.fromkeys(candidates):
                p = os.path.join(t_dir, folder_name, "subchunk_scores.json")
                if os.path.isfile(p):
                    json_path = p
                    break

            if json_path is None:
                continue

            if t_str not in found_thetas:
                found_thetas.append(t_str)
            if g_val not in found_gains:
                found_gains.append(g_val)

            grid[(t_str, g_val)] = {
                "theta": float(t_str),
                "theta_str": t_str,
                "gain_db": g_val,
                "gain_label": g_label,
                "json_path": json_path,
            }

    found_thetas.sort(key=lambda x: float(x))
    found_gains.sort()
    return grid, found_thetas, found_gains


def load_all_data(grid, baseline_paths, thetas, gains, ignore_last_chunk=False):
    """
    Loads all subchunk_scores.json files in the grid (plus optional 0 dB baselines)
    and indexes them by file_id.
    """
    all_file_ids = []

    for t_str in thetas:
        if (t_str, 0.0) in grid:
            continue
        b_path = baseline_paths.get(t_str)
        if b_path and os.path.isfile(b_path):
            grid[(t_str, 0.0)] = {
                "theta": float(t_str),
                "theta_str": t_str,
                "gain_db": 0.0,
                "gain_label": "0",
                "json_path": b_path,
            }
            if 0.0 not in gains:
                gains.append(0.0)

    gains.sort()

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


def export_statistics_csvs(grid, thetas, gains, all_file_ids, out_dir):
    """
    Exports:
      1. distribution_stats_theta_<theta>.csv — per-file stats (p5..p95, mean, std) across all gains
      2. distribution_stats_all.csv           — combined master CSV across all thetas and gains
      3. dataset_summary_by_gain.csv          — compact whole-dataset summary table per (theta, gain_db)
    """
    stat_keys = [f"p{p}" for p in PERCENTILES] + ["mean", "std"]

    master_header = ["file_id"]
    master_cases = []
    summary_rows = []

    for t_str in thetas:
        t_clean = t_str.replace(".", "_")
        theta_header = ["file_id"]
        theta_cases = []

        for g_val in gains:
            if (t_str, g_val) not in grid:
                continue
            g_label = format_gain_label(g_val).replace("-", "neg").replace(".", "_")
            prefix = f"theta_{t_clean}_gain_{g_label}dB"
            master_cases.append((t_str, g_val, prefix))
            theta_cases.append((t_str, g_val, prefix))
            for sk in stat_keys:
                master_header.append(f"{prefix}_{sk}")
                theta_header.append(f"{prefix}_{sk}")

            info = grid[(t_str, g_val)]
            file_means = [info["files"][fid]["mean"] for fid in all_file_ids if fid in info["files"]]
            if file_means:
                arr = np.array(file_means, dtype=float)
                p5, p50, p95 = np.percentile(arr, [5, 50, 95])
                summary_rows.append([
                    t_str,
                    g_val,
                    round(10.0 ** (g_val / 20.0), 6),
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
                for (ts, gv, _) in theta_cases:
                    f_data = grid[(ts, gv)]["files"].get(fid)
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
            for (ts, gv, _) in master_cases:
                f_data = grid[(ts, gv)]["files"].get(fid)
                stats = f_data["stats"] if f_data else {sk: None for sk in stat_keys}
                row.extend([stats[sk] for sk in stat_keys])
            writer.writerow(row)
    print(f"[CSV] Saved master statistics CSV -> {master_csv_path}")

    summary_csv_path = os.path.join(out_dir, "dataset_summary_by_gain.csv")
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "theta", "gain_db", "linear_multiplier", "num_files",
            "dataset_mean", "dataset_std", "p5_of_means", "median_of_means", "p95_of_means"
        ])
        writer.writerows(summary_rows)
    print(f"[CSV] Saved dataset summary CSV -> {summary_csv_path}")


def plot_dataset_average_vs_gain(grid, thetas, gains, all_file_ids, out_dir):
    """
    Creates:
      - One separate plot per theta: Gain (dB) on Ox vs. Dataset Average Score on Oy
      - One combined plot comparing all thetas together
    """
    theta_colors = {"0.18": "#1f77b4", "0.36": "#2ca02c"}
    combined_fig, combined_ax = plt.subplots(figsize=(10, 5.5))

    for idx_t, t_str in enumerate(thetas):
        g_vals = []
        means = []
        stds = []

        for g_val in gains:
            if (t_str, g_val) not in grid:
                continue
            info = grid[(t_str, g_val)]
            file_means = [info["files"][fid]["mean"] for fid in all_file_ids if fid in info["files"]]
            if not file_means:
                continue
            g_vals.append(g_val)
            means.append(float(np.mean(file_means)))
            stds.append(float(np.std(file_means)))

        if not g_vals:
            continue

        x_arr = np.array(g_vals, dtype=float)
        m_arr = np.array(means, dtype=float)
        s_arr = np.array(stds, dtype=float)
        color = theta_colors.get(t_str, f"C{idx_t}")

        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.plot(x_arr, m_arr, marker="o", color=color, linewidth=2.4, label=f"Dataset Average Score (θ={t_str})")
        ax.fill_between(x_arr, m_arr - s_arr, m_arr + s_arr, color=color, alpha=0.18, label="±1σ across dataset")

        for x, y in zip(x_arr, m_arr):
            ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

        ax.axvline(0.0, color="#d62728", linestyle="--", linewidth=1.1, alpha=0.75, label="0 dB Reference")
        ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.set_title(f"Whole-Dataset Average Watermark Score vs. Gain (θ = {t_str})", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Gain (dB)", fontsize=10.5)
        ax.set_ylabel("Dataset Average Score", fontsize=10.5)
        ax.set_xticks(x_arr)
        ax.set_xticklabels([f"{format_gain_label(v)} dB" for v in x_arr])
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=9.5)
        fig.tight_layout()

        t_clean = t_str.replace(".", "_")
        out_path = os.path.join(out_dir, f"dataset_avg_score_vs_gain_theta_{t_clean}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[PLOT] Saved dataset average vs. gain plot (θ={t_str}) -> {out_path}")

        combined_ax.plot(x_arr, m_arr, marker="o", color=color, linewidth=2.4, label=f"θ = {t_str}")
        combined_ax.fill_between(x_arr, m_arr - s_arr, m_arr + s_arr, color=color, alpha=0.14)

    combined_ax.axvline(0.0, color="#d62728", linestyle="--", linewidth=1.1, alpha=0.75, label="0 dB Reference")
    combined_ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    combined_ax.set_title("Whole-Dataset Average Watermark Score vs. Gain (All θ)", fontsize=11.5, fontweight="bold")
    combined_ax.set_xlabel("Gain (dB)", fontsize=10.5)
    combined_ax.set_ylabel("Dataset Average Score", fontsize=10.5)
    combined_ax.set_xticks(gains)
    combined_ax.set_xticklabels([f"{format_gain_label(v)} dB" for v in gains])
    combined_ax.grid(True, linestyle="--", alpha=0.4)
    combined_ax.legend(loc="best", fontsize=9.5)
    combined_fig.tight_layout()
    combined_out = os.path.join(out_dir, "dataset_avg_score_vs_gain_all_thetas.png")
    combined_fig.savefig(combined_out, dpi=150)
    plt.close(combined_fig)
    print(f"[PLOT] Saved combined dataset average vs. gain plot -> {combined_out}")


def plot_per_file_stacked(grid, thetas, gains, all_file_ids, out_dir, smooth_window=8):
    """
    For each theta and each file, creates a vertically-stacked PNG containing:
      1. One time-series panel per gain level (with 0 dB baseline overlaid when available).
      2. One panel with Gain (dB) on Ox vs. this file's Average Score on Oy.
      3. One bottom panel showing the KDE score distribution for all gain levels overlaid.
    """
    theta_colors = {"0.18": "#1f77b4", "0.36": "#2ca02c"}

    for t_str in thetas:
        t_clean = t_str.replace(".", "_")
        per_file_dir = os.path.join(out_dir, "per_file_plots", f"theta_{t_clean}")
        os.makedirs(per_file_dir, exist_ok=True)

        available_gains = [g for g in gains if (t_str, g) in grid]
        if not available_gains:
            continue

        n_time_panels = len(available_gains)
        total_rows = n_time_panels + 2
        main_color = theta_colors.get(t_str, "#1f77b4")
        cmap = plt.get_cmap("viridis")

        print(f"[PLOT] Generating {len(all_file_ids)} per-file stacked plots for θ={t_str} ({total_rows} panels each)...")

        for fid in tqdm(all_file_ids, desc=f"Per-File Stacked (θ={t_str})"):
            stem = os.path.splitext(fid)[0]

            ref_data = grid[(t_str, 0.0)]["files"].get(fid) if (t_str, 0.0) in grid else None
            ref_end_sec = float(ref_data["t_pos"][-1]) if (ref_data and len(ref_data["t_pos"]) > 0) else 10.0

            fig_height = n_time_panels * 2.3 + 3.4 + 4.2
            fig, axes = plt.subplots(
                nrows=total_rows,
                ncols=1,
                figsize=(13, fig_height),
                gridspec_kw={"height_ratios": [1.0] * n_time_panels + [1.35, 1.7]},
            )

            for idx_g, g_val in enumerate(available_gains):
                ax = axes[idx_g]
                g_label = format_gain_label(g_val)
                f_data = grid[(t_str, g_val)]["files"].get(fid)

                if ref_data is not None and len(ref_data["t_pos"]) > 0 and g_val != 0.0:
                    t_ref = ref_data["t_pos"]
                    y_ref = ref_data["y_pos"]
                    if smooth_window > 1 and len(y_ref) >= smooth_window:
                        ax.plot(t_ref, y_ref, color="#7f7f7f", alpha=0.22, linewidth=0.9)
                        ax.plot(
                            t_ref, moving_average(y_ref, smooth_window),
                            color="#555555", linestyle="-.", linewidth=1.6,
                            label=f"Baseline 0 dB Smoothed (mean={ref_data['mean']:.4f})"
                        )
                    else:
                        ax.plot(
                            t_ref, y_ref, color="#555555", linestyle="-.", linewidth=1.2,
                            label=f"Baseline 0 dB (mean={ref_data['mean']:.4f})"
                        )

                if f_data is not None and len(f_data["t_pos"]) > 0:
                    t_plot = f_data["t_pos"]
                    y_plot = f_data["y_pos"]
                    if smooth_window > 1 and len(y_plot) >= smooth_window:
                        ax.plot(t_plot, y_plot, color=main_color, alpha=0.28, linewidth=0.9, label=f"{g_label} dB (53ms raw)")
                        ax.plot(
                            t_plot, moving_average(y_plot, smooth_window),
                            color=main_color, linewidth=2.1,
                            label=f"{g_label} dB Smoothed (mean={f_data['mean']:.4f})"
                        )
                    else:
                        ax.plot(
                            t_plot, y_plot, color=main_color, linewidth=1.5,
                            label=f"{g_label} dB (mean={f_data['mean']:.4f})"
                        )

                ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
                ax.set_title(
                    f"[Panel {idx_g + 1}/{n_time_panels}]  θ = {t_str}  |  Gain = {g_label} dB  —  {fid}",
                    fontsize=10, fontweight="bold", loc="left"
                )
                ax.set_ylabel("Score", fontsize=9)
                ax.set_xlim(0.0, max(ref_end_sec + 0.1, 10.0))
                ax.grid(True, linestyle="--", alpha=0.35)
                ax.legend(loc="upper right", fontsize=8, ncol=2)

            axes[n_time_panels - 1].set_xlabel("Time (seconds)", fontsize=9.5)

            ax_avg = axes[n_time_panels]
            file_g_vals = []
            file_means = []
            for g_val in available_gains:
                f_data = grid[(t_str, g_val)]["files"].get(fid)
                if f_data:
                    file_g_vals.append(g_val)
                    file_means.append(f_data["mean"])

            if file_g_vals:
                ax_avg.plot(file_g_vals, file_means, marker="o", color=main_color, linewidth=2.3, label=f"File Average Score (θ={t_str})")
                for x, y in zip(file_g_vals, file_means):
                    ax_avg.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
                ax_avg.set_xticks(file_g_vals)
                ax_avg.set_xticklabels([f"{format_gain_label(v)} dB" for v in file_g_vals])
                ax_avg.axvline(0.0, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.75, label="0 dB Reference")

            ax_avg.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
            ax_avg.set_title(f"[File Summary] Average Watermark Score vs. Gain (θ = {t_str}) — {fid}", fontsize=10.5, fontweight="bold", loc="left")
            ax_avg.set_xlabel("Gain (dB)", fontsize=9.5)
            ax_avg.set_ylabel("File Average Score", fontsize=9.5)
            ax_avg.grid(True, linestyle="--", alpha=0.4)
            ax_avg.legend(loc="best", fontsize=8.5)

            ax_dist = axes[n_time_panels + 1]
            valid_series = []
            for idx_g, g_val in enumerate(available_gains):
                f_data = grid[(t_str, g_val)]["files"].get(fid)
                if f_data and len(f_data["y_pos"]) > 1:
                    valid_series.append((idx_g, g_val, f_data["y_pos"]))

            if valid_series:
                all_vals = np.concatenate([s[2] for s in valid_series])
                x_min, x_max = np.percentile(all_vals, 0.5), np.percentile(all_vals, 99.5)
                margin = 0.15 * (x_max - x_min + 1e-6)
                x_grid = np.linspace(x_min - margin, x_max + margin, 500)

                n_ser = max(1, len(valid_series) - 1)
                for s_i, (_, g_val, scores) in enumerate(valid_series):
                    g_label = format_gain_label(g_val)
                    is_baseline = (g_val == 0.0)
                    color = "#000000" if is_baseline else cmap(s_i / n_ser)
                    lw = 2.6 if is_baseline else 1.8
                    ls = "-" if is_baseline else ("--" if s_i % 2 == 1 else "-")
                    mean_v = float(np.mean(scores))
                    std_v = float(np.std(scores))
                    lbl = f"{g_label} dB (μ={mean_v:.4f}, σ={std_v:.4f})"

                    try:
                        kde = gaussian_kde(scores)
                        y_kde = kde(x_grid)
                        ax_dist.plot(x_grid, y_kde, color=color, linestyle=ls, linewidth=lw, label=lbl)
                        if is_baseline:
                            ax_dist.fill_between(x_grid, 0, y_kde, color=color, alpha=0.08)
                    except Exception:
                        ax_dist.hist(scores, bins=25, density=True, histtype="step", color=color, linewidth=lw, label=lbl)

                ax_dist.set_xlim(x_min - margin, x_max + margin)

            ax_dist.axvline(0.0, color="black", linestyle=":", linewidth=1.0, alpha=0.6)
            ax_dist.set_title(f"[Distributions] Subchunk Watermark Score Distributions Across All Gains (θ = {t_str}) — {fid}", fontsize=10.5, fontweight="bold", loc="left")
            ax_dist.set_xlabel("Subchunk Watermark Score", fontsize=9.5)
            ax_dist.set_ylabel("Probability Density", fontsize=9.5)
            ax_dist.grid(True, linestyle="--", alpha=0.35)
            ax_dist.legend(loc="upper right", fontsize=8, ncol=2, framealpha=0.9)

            fig.suptitle(f"Iteration 8 Gain Modification Analysis — θ = {t_str} — {fid}", fontsize=13, fontweight="bold", y=0.999)
            fig.tight_layout(rect=[0, 0, 1, 0.996])

            out_png = os.path.join(per_file_dir, f"{stem}_theta_{t_clean}_all_gains.png")
            fig.savefig(out_png, dpi=130)
            plt.close(fig)

        print(f"[DONE] Saved {len(all_file_ids)} per-file stacked plots for θ={t_str} -> {per_file_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate Iteration 8 gain modification detection results across all dB levels and thetas."
    )
    parser.add_argument(
        "--config", "-c",
        default="../config/iteration8_config_gain.yaml",
        help="Path to iteration8_config_gain.yaml (default: ../config/iteration8_config_gain.yaml)"
    )
    parser.add_argument(
        "--detection_dir", "-d",
        default=None,
        help="Override path to '<general_output_path>/detection' containing '<theta>/<gain>dB/subchunk_scores.json'"
    )
    parser.add_argument(
        "--baseline_dir", "-b",
        default=None,
        help="Optional folder containing pre-attack (0 dB) detection output JSON(s)"
    )
    parser.add_argument(
        "--baseline_0_18",
        default=None,
        help="Optional explicit path to the 0 dB baseline detection folder/JSON for theta=0.18"
    )
    parser.add_argument(
        "--baseline_0_36",
        default=None,
        help="Optional explicit path to the 0 dB baseline detection folder/JSON for theta=0.36"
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
        help="Optional limit on the number of per-file stacked plots to generate per theta (default: all files)"
    )

    args = parser.parse_args()

    general_out = None
    cfg_gains = None
    cfg_baseline_dir = None
    if os.path.isfile(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        general_out = cfg.get("general", {}).get("output_path")
        cfg_gains = cfg.get("gain_attack", {}).get("gain_modifiers")
        cfg_baseline_dir = cfg.get("general", {}).get("baseline_detection_dir")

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

    grid, thetas, gains = discover_detection_grid(
        detection_root, thetas=DEFAULT_THETAS, gains=cfg_gains
    )
    if not grid:
        print(f"[ERROR] No '<theta>/<gain>dB/subchunk_scores.json' files found inside '{detection_root}'.")
        sys.exit(1)

    baseline_root = args.baseline_dir or cfg_baseline_dir
    explicit_baselines = {
        "0.18": args.baseline_0_18,
        "0.36": args.baseline_0_36,
    }
    baseline_paths = {}
    for t_str in thetas:
        src = explicit_baselines.get(t_str) or baseline_root
        baseline_paths[t_str] = resolve_baseline_json(src, t_str)

    all_file_ids = load_all_data(
        grid, baseline_paths, thetas, gains, ignore_last_chunk=args.ignore_last_chunk
    )
    print(
        f"[INFO] Found {len(grid)} (θ, gain) detection runs across θ={thetas} and "
        f"gains={[format_gain_label(g) + 'dB' for g in gains]}."
    )
    if args.ignore_last_chunk:
        print("[INFO] --ignore_last_chunk enabled: excluding final chunk from all calculations and plots.")
    print(f"[INFO] Loaded {len(all_file_ids)} unique files across the dataset.")

    export_statistics_csvs(grid, thetas, gains, all_file_ids, out_dir)
    plot_dataset_average_vs_gain(grid, thetas, gains, all_file_ids, out_dir)

    files_to_plot = all_file_ids[:args.max_file_plots] if args.max_file_plots else all_file_ids
    plot_per_file_stacked(grid, thetas, gains, files_to_plot, out_dir, smooth_window=args.smooth_window)


if __name__ == "__main__":
    main()
