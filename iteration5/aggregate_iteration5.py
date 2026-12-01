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
DEFAULT_DELTAS = [0, 36, 54, 107, 214, 427, 854, 1000, 2000]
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


def format_delta_label(delta_val):
    """Formats numeric delta cleanly: 0 -> '0', 36.0 -> '36', 36.5 -> '36.5'."""
    fval = float(delta_val)
    return str(int(fval)) if fval.is_integer() else str(fval)


def discover_detection_grid(detection_root, thetas=None, deltas=None):
    """
    Discovers all available (theta, delta) subchunk_scores.json files under:
      <detection_root>/<theta>/<delta>ms/subchunk_scores.json
    """
    grid = {}
    found_thetas = []
    found_deltas = []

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

        if deltas is None:
            # Auto-discover '<num>ms' folders inside t_dir
            delta_candidates = []
            for entry in os.listdir(t_dir):
                m = re.match(r"^([0-9.]+)ms$", entry)
                if m and os.path.isdir(os.path.join(t_dir, entry)):
                    delta_candidates.append(float(m.group(1)))
            delta_candidates.sort()
        else:
            delta_candidates = [float(d) for d in deltas]

        for d_val in delta_candidates:
            d_label = format_delta_label(d_val)
            folder_candidates = [f"{d_label}ms", f"{d_val}ms", d_label]

            json_path = None
            for folder_name in folder_candidates:
                p = os.path.join(t_dir, folder_name, "subchunk_scores.json")
                if os.path.isfile(p):
                    json_path = p
                    break

            if json_path is None:
                continue

            if t_str not in found_thetas:
                found_thetas.append(t_str)
            if d_val not in found_deltas:
                found_deltas.append(d_val)

            grid[(t_str, d_val)] = {
                "theta": float(t_str),
                "theta_str": t_str,
                "delta": d_val,
                "delta_label": d_label,
                "json_path": json_path,
            }

    found_thetas.sort(key=lambda x: float(x))
    found_deltas.sort()
    return grid, found_thetas, found_deltas


def load_all_data(grid, thetas, deltas, ignore_last_chunk=False, keep_padded_tail=False):
    """
    Loads all subchunk_scores.json files in the grid and indexes them by file_id.
    Note: LSS_detection.py circularly pads audio shorter than 10s back up to 10s.
    Unless keep_padded_tail=True, for delta > 0 we trim the circularly-padded tail
    (t_raw > orig_duration - delta_sec) so the shifted curve represents only the real
    (original_length - delta) signal when aligned to [delta_sec, orig_duration].
    """
    all_file_ids = []

    # Load raw subchunks first
    raw_loaded = {}
    for key, info in grid.items():
        with open(info["json_path"], "r", encoding="utf-8") as f:
            raw = json.load(f)
        info["threshold"] = float(raw.get("threshold", 0.0))
        raw_loaded[key] = raw.get("files", [])
        for entry in raw_loaded[key]:
            fid = entry["file_id"]
            if fid not in all_file_ids:
                all_file_ids.append(fid)

    # Determine each file's reference end_sec (from delta == 0 if present, else 10.0s)
    ref_end_by_theta_file = {}
    for t_str in thetas:
        if (t_str, 0.0) in raw_loaded:
            for entry in raw_loaded[(t_str, 0.0)]:
                fid = entry["file_id"]
                sub_0 = filter_subchunks(entry.get("subchunks_pos") or [], ignore_last_chunk=ignore_last_chunk)
                if sub_0:
                    ref_end_by_theta_file[(t_str, fid)] = float(sub_0[-1]["end_sec"])

    # Populate processed arrays & stats for every (theta, delta, file_id)
    for (t_str, d_val), info in grid.items():
        delta_sec = d_val / 1000.0
        files_map = {}

        for entry in raw_loaded[(t_str, d_val)]:
            fid = entry["file_id"]
            sub_pos = filter_subchunks(entry.get("subchunks_pos") or [], ignore_last_chunk=ignore_last_chunk)
            ref_end_sec = ref_end_by_theta_file.get((t_str, fid), 10.0)

            # Exclude circularly-padded tail added by LSS_detection.py when delta > 0
            if d_val > 0.0 and not keep_padded_tail and sub_pos:
                valid_raw_end = max(0.0, ref_end_sec - delta_sec)
                trimmed = [sc for sc in sub_pos if ((sc["start_sec"] + sc["end_sec"]) / 2.0) <= valid_raw_end + 1e-6]
                if trimmed:
                    sub_pos = trimmed

            t_raw = np.array([(sc["start_sec"] + sc["end_sec"]) / 2.0 for sc in sub_pos], dtype=float)
            # Shift right by +delta_sec so every time point aligns with the original (delta=0) reference
            t_aligned = t_raw + delta_sec
            y_pos = np.array([sc["score"] for sc in sub_pos], dtype=float)

            files_map[fid] = {
                "t_raw": t_raw,
                "t_aligned": t_aligned,
                "y_pos": y_pos,
                "mean": float(np.mean(y_pos)) if len(y_pos) > 0 else 0.0,
                "stats": compute_stats_dict(y_pos),
                "pos_global_score_raw": entry.get("pos_global_score"),
            }

        info["files"] = files_map

    return all_file_ids


def export_statistics_csvs(grid, thetas, deltas, all_file_ids, out_dir):
    """
    Exports:
      1. distribution_stats_theta_<theta>.csv — per-file stats (p5..p95, mean, std) across all deltas
      2. distribution_stats_all.csv           — combined master CSV across all thetas and deltas
      3. dataset_summary_by_delta.csv         — compact whole-dataset summary table per (theta, delta)
    """
    stat_keys = [f"p{p}" for p in PERCENTILES] + ["mean", "std"]

    master_header = ["file_id"]
    master_cases = []
    summary_rows = []

    for t_str in thetas:
        t_clean = t_str.replace(".", "_")
        theta_header = ["file_id"]
        theta_cases = []

        for d_val in deltas:
            if (t_str, d_val) not in grid:
                continue
            d_label = format_delta_label(d_val).replace(".", "_")
            prefix = f"theta_{t_clean}_delta_{d_label}ms"
            master_cases.append((t_str, d_val, prefix))
            theta_cases.append((t_str, d_val, prefix))
            for sk in stat_keys:
                master_header.append(f"{prefix}_{sk}")
                theta_header.append(f"{prefix}_{sk}")

            # Whole-dataset summary row for this (theta, delta)
            info = grid[(t_str, d_val)]
            file_means = [info["files"][fid]["mean"] for fid in all_file_ids if fid in info["files"]]
            if file_means:
                arr = np.array(file_means, dtype=float)
                p5, p50, p95 = np.percentile(arr, [5, 50, 95])
                summary_rows.append([
                    t_str,
                    d_val,
                    len(arr),
                    round(float(np.mean(arr)), 6),
                    round(float(np.std(arr)), 6),
                    round(float(p5), 6),
                    round(float(p50), 6),
                    round(float(p95), 6),
                ])

        # Per-theta CSV
        theta_csv_path = os.path.join(out_dir, f"distribution_stats_theta_{t_clean}.csv")
        with open(theta_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(theta_header)
            for fid in all_file_ids:
                row = [fid]
                for (ts, dv, _) in theta_cases:
                    f_data = grid[(ts, dv)]["files"].get(fid)
                    stats = f_data["stats"] if f_data else {sk: None for sk in stat_keys}
                    row.extend([stats[sk] for sk in stat_keys])
                writer.writerow(row)
        print(f"[CSV] Saved θ={t_str} statistics CSV -> {theta_csv_path}")

    # Master CSV
    master_csv_path = os.path.join(out_dir, "distribution_stats_all.csv")
    with open(master_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(master_header)
        for fid in all_file_ids:
            row = [fid]
            for (ts, dv, _) in master_cases:
                f_data = grid[(ts, dv)]["files"].get(fid)
                stats = f_data["stats"] if f_data else {sk: None for sk in stat_keys}
                row.extend([stats[sk] for sk in stat_keys])
            writer.writerow(row)
    print(f"[CSV] Saved master statistics CSV -> {master_csv_path}")

    # Whole-dataset summary CSV
    summary_csv_path = os.path.join(out_dir, "dataset_summary_by_delta.csv")
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["theta", "delta_ms", "num_files", "dataset_mean", "dataset_std", "p5_of_means", "median_of_means", "p95_of_means"])
        writer.writerows(summary_rows)
    print(f"[CSV] Saved dataset summary CSV -> {summary_csv_path}")


def plot_dataset_average_vs_delta(grid, thetas, deltas, all_file_ids, out_dir):
    """
    Creates:
      - One separate plot per theta: Delta (ms) on Ox vs. Dataset Average Score on Oy
      - One combined plot comparing both thetas together
    """
    theta_colors = {"0.18": "#1f77b4", "0.36": "#2ca02c"}
    combined_fig, combined_ax = plt.subplots(figsize=(10, 5.5))

    for idx_t, t_str in enumerate(thetas):
        d_vals = []
        means = []
        stds = []

        for d_val in deltas:
            if (t_str, d_val) not in grid:
                continue
            info = grid[(t_str, d_val)]
            file_means = [info["files"][fid]["mean"] for fid in all_file_ids if fid in info["files"]]
            if not file_means:
                continue
            d_vals.append(d_val)
            means.append(float(np.mean(file_means)))
            stds.append(float(np.std(file_means)))

        if not d_vals:
            continue

        d_arr = np.array(d_vals, dtype=float)
        m_arr = np.array(means, dtype=float)
        s_arr = np.array(stds, dtype=float)
        color = theta_colors.get(t_str, f"C{idx_t}")

        # Separate plot for this theta
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.plot(d_arr, m_arr, marker="o", color=color, linewidth=2.4, label=f"Dataset Average Score (θ={t_str})")
        ax.fill_between(d_arr, m_arr - s_arr, m_arr + s_arr, color=color, alpha=0.18, label="±1σ across dataset")

        for x, y in zip(d_arr, m_arr):
            ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

        ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.set_title(f"Whole-Dataset Average Watermark Score vs. Left-Shift Δ (θ = {t_str})", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Left-Shift Δ (ms)", fontsize=10.5)
        ax.set_ylabel("Dataset Average Score", fontsize=10.5)
        ax.set_xticks(d_arr)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=9.5)
        fig.tight_layout()

        t_clean = t_str.replace(".", "_")
        out_path = os.path.join(out_dir, f"dataset_avg_score_vs_delta_theta_{t_clean}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[PLOT] Saved dataset average vs. delta plot (θ={t_str}) -> {out_path}")

        # Add to combined plot
        combined_ax.plot(d_arr, m_arr, marker="o", color=color, linewidth=2.4, label=f"θ = {t_str}")
        combined_ax.fill_between(d_arr, m_arr - s_arr, m_arr + s_arr, color=color, alpha=0.14)

    combined_ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    combined_ax.set_title("Whole-Dataset Average Watermark Score vs. Left-Shift Δ (All θ)", fontsize=11.5, fontweight="bold")
    combined_ax.set_xlabel("Left-Shift Δ (ms)", fontsize=10.5)
    combined_ax.set_ylabel("Dataset Average Score", fontsize=10.5)
    combined_ax.set_xticks(deltas)
    combined_ax.tick_params(axis="x", rotation=35)
    combined_ax.grid(True, linestyle="--", alpha=0.4)
    combined_ax.legend(loc="best", fontsize=9.5)
    combined_fig.tight_layout()
    combined_out = os.path.join(out_dir, "dataset_avg_score_vs_delta_all_thetas.png")
    combined_fig.savefig(combined_out, dpi=150)
    plt.close(combined_fig)
    print(f"[PLOT] Saved combined dataset average vs. delta plot -> {combined_out}")


def plot_per_file_stacked(grid, thetas, deltas, all_file_ids, out_dir, smooth_window=8):
    """
    For each theta and each file, creates a single vertically-stacked PNG containing:
      1. One time-series panel per delta (plot_subchunks style) with delta=0 as reference,
         and the delta > 0 shifted signal plotted starting at (start_of_reference + delta)
         so every x-coordinate corresponds to the exact same audio time in both signals.
      2. One panel with Delta (ms) on Ox vs. this file's Average Score on Oy.
      3. One bottom panel showing the score distribution (KDE) for all deltas overlaid on the same graph.
    """
    theta_colors = {"0.18": "#1f77b4", "0.36": "#2ca02c"}

    for t_str in thetas:
        t_clean = t_str.replace(".", "_")
        per_file_dir = os.path.join(out_dir, "per_file_plots", f"theta_{t_clean}")
        os.makedirs(per_file_dir, exist_ok=True)

        available_deltas = [d for d in deltas if (t_str, d) in grid]
        if not available_deltas:
            continue

        n_time_panels = len(available_deltas)
        total_rows = n_time_panels + 2  # delta time panels + avg-vs-delta panel + all-deltas distribution panel
        main_color = theta_colors.get(t_str, "#1f77b4")
        cmap = plt.get_cmap("viridis")

        print(f"[PLOT] Generating {len(all_file_ids)} per-file stacked plots for θ={t_str} ({total_rows} panels each)...")

        for fid in tqdm(all_file_ids, desc=f"Per-File Stacked (θ={t_str})"):
            stem = os.path.splitext(fid)[0]

            ref_data = grid[(t_str, 0.0)]["files"].get(fid) if (t_str, 0.0) in grid else None
            ref_start_sec = float(ref_data["t_aligned"][0]) if (ref_data and len(ref_data["t_aligned"]) > 0) else 0.0
            ref_end_sec = float(ref_data["t_aligned"][-1]) if (ref_data and len(ref_data["t_aligned"]) > 0) else 10.0

            fig_height = n_time_panels * 2.3 + 3.4 + 4.2
            fig, axes = plt.subplots(
                nrows=total_rows,
                ncols=1,
                figsize=(13, fig_height),
                gridspec_kw={"height_ratios": [1.0] * n_time_panels + [1.35, 1.7]},
            )

            # --- 1. Stacked time-series panels (one per delta, aligned to reference timeline) ---
            for idx_d, d_val in enumerate(available_deltas):
                ax = axes[idx_d]
                d_label = format_delta_label(d_val)
                delta_sec = d_val / 1000.0
                f_data = grid[(t_str, d_val)]["files"].get(fid)

                # Plot reference (delta = 0) on every panel for direct comparison
                if ref_data is not None and len(ref_data["t_aligned"]) > 0:
                    t_ref = ref_data["t_aligned"]
                    y_ref = ref_data["y_pos"]
                    if d_val > 0.0:
                        if smooth_window > 1 and len(y_ref) >= smooth_window:
                            ax.plot(t_ref, y_ref, color="#7f7f7f", alpha=0.22, linewidth=0.9)
                            ax.plot(
                                t_ref, moving_average(y_ref, smooth_window),
                                color="#555555", linestyle="-.", linewidth=1.6,
                                label=f"Reference Δ=0ms Smoothed (mean={ref_data['mean']:.4f})"
                            )
                        else:
                            ax.plot(
                                t_ref, y_ref, color="#555555", linestyle="-.", linewidth=1.2,
                                label=f"Reference Δ=0ms (mean={ref_data['mean']:.4f})"
                            )

                # Plot this delta's signal (shifted right by +delta_sec so it starts at start_of_ref + delta)
                if f_data is not None and len(f_data["t_aligned"]) > 0:
                    t_plot = f_data["t_aligned"]
                    y_plot = f_data["y_pos"]
                    if smooth_window > 1 and len(y_plot) >= smooth_window:
                        ax.plot(t_plot, y_plot, color=main_color, alpha=0.28, linewidth=0.9, label=f"Δ={d_label}ms (53ms raw)")
                        ax.plot(
                            t_plot, moving_average(y_plot, smooth_window),
                            color=main_color, linewidth=2.1,
                            label=f"Δ={d_label}ms Smoothed (mean={f_data['mean']:.4f})"
                        )
                    else:
                        ax.plot(
                            t_plot, y_plot, color=main_color, linewidth=1.5,
                            label=f"Δ={d_label}ms (mean={f_data['mean']:.4f})"
                        )

                # Shade the cut region [0, delta_sec] for visual clarity when delta > 0
                if d_val > 0.0:
                    ax.axvspan(0.0, delta_sec, color="#ff9896", alpha=0.22, label=f"Cut Region (0–{delta_sec:.3f}s)")
                    ax.axvline(delta_sec, color="#d62728", linestyle="--", linewidth=1.1, alpha=0.8)

                ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
                ax.set_title(
                    f"[Panel {idx_d + 1}/{n_time_panels}]  θ = {t_str}  |  Left-Shift Δ = {d_label} ms (plotted from +{delta_sec:.3f}s)  —  {fid}",
                    fontsize=10, fontweight="bold", loc="left"
                )
                ax.set_ylabel("Score", fontsize=9)
                ax.set_xlim(0.0, max(ref_end_sec + 0.1, 10.0))
                ax.grid(True, linestyle="--", alpha=0.35)
                ax.legend(loc="upper right", fontsize=8, ncol=2)

            axes[n_time_panels - 1].set_xlabel("Aligned Time on Original Reference Timeline (seconds)", fontsize=9.5)

            # --- 2. Per-File Average Score vs. Delta panel ---
            ax_avg = axes[n_time_panels]
            file_d_vals = []
            file_means = []
            for d_val in available_deltas:
                f_data = grid[(t_str, d_val)]["files"].get(fid)
                if f_data:
                    file_d_vals.append(d_val)
                    file_means.append(f_data["mean"])

            if file_d_vals:
                ax_avg.plot(file_d_vals, file_means, marker="o", color=main_color, linewidth=2.3, label=f"File Average Score (θ={t_str})")
                for x, y in zip(file_d_vals, file_means):
                    ax_avg.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
                ax_avg.set_xticks(file_d_vals)
                ax_avg.tick_params(axis="x", rotation=30)

            ax_avg.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
            ax_avg.set_title(f"[File Summary] Average Watermark Score vs. Left-Shift Δ (θ = {t_str}) — {fid}", fontsize=10.5, fontweight="bold", loc="left")
            ax_avg.set_xlabel("Left-Shift Δ (ms)", fontsize=9.5)
            ax_avg.set_ylabel("File Average Score", fontsize=9.5)
            ax_avg.grid(True, linestyle="--", alpha=0.4)
            ax_avg.legend(loc="best", fontsize=8.5)

            # --- 3. Distribution plot (KDE) of subchunk scores for ALL deltas on the same graph ---
            ax_dist = axes[n_time_panels + 1]
            valid_series = []
            for idx_d, d_val in enumerate(available_deltas):
                f_data = grid[(t_str, d_val)]["files"].get(fid)
                if f_data and len(f_data["y_pos"]) > 1:
                    valid_series.append((idx_d, d_val, f_data["y_pos"]))

            if valid_series:
                all_vals = np.concatenate([s[2] for s in valid_series])
                x_min, x_max = np.percentile(all_vals, 0.5), np.percentile(all_vals, 99.5)
                margin = 0.15 * (x_max - x_min + 1e-6)
                x_grid = np.linspace(x_min - margin, x_max + margin, 500)

                n_ser = max(1, len(valid_series) - 1)
                for s_i, (_, d_val, scores) in enumerate(valid_series):
                    d_label = format_delta_label(d_val)
                    color = "#000000" if d_val == 0.0 else cmap(s_i / n_ser)
                    lw = 2.6 if d_val == 0.0 else 1.8
                    ls = "-" if d_val == 0.0 else ("--" if s_i % 2 == 1 else "-")
                    mean_v = float(np.mean(scores))
                    std_v = float(np.std(scores))
                    lbl = f"Δ={d_label}ms (μ={mean_v:.4f}, σ={std_v:.4f})"

                    try:
                        kde = gaussian_kde(scores)
                        y_kde = kde(x_grid)
                        ax_dist.plot(x_grid, y_kde, color=color, linestyle=ls, linewidth=lw, label=lbl)
                        if d_val == 0.0:
                            ax_dist.fill_between(x_grid, 0, y_kde, color=color, alpha=0.08)
                    except Exception:
                        ax_dist.hist(scores, bins=25, density=True, histtype="step", color=color, linewidth=lw, label=lbl)

                ax_dist.set_xlim(x_min - margin, x_max + margin)

            ax_dist.axvline(0.0, color="black", linestyle=":", linewidth=1.0, alpha=0.6)
            ax_dist.set_title(f"[Distributions] Subchunk Watermark Score Distributions Across All Δ (θ = {t_str}) — {fid}", fontsize=10.5, fontweight="bold", loc="left")
            ax_dist.set_xlabel("Subchunk Watermark Score", fontsize=9.5)
            ax_dist.set_ylabel("Probability Density", fontsize=9.5)
            ax_dist.grid(True, linestyle="--", alpha=0.35)
            ax_dist.legend(loc="upper right", fontsize=8, ncol=2, framealpha=0.9)

            fig.suptitle(f"Iteration 5 Time-Shift (Left-Shift) Analysis — θ = {t_str} — {fid}", fontsize=13, fontweight="bold", y=0.999)
            fig.tight_layout(rect=[0, 0, 1, 0.996])

            out_png = os.path.join(per_file_dir, f"{stem}_theta_{t_clean}_all_deltas.png")
            fig.savefig(out_png, dpi=130)
            plt.close(fig)

        print(f"[DONE] Saved {len(all_file_ids)} per-file stacked plots for θ={t_str} -> {per_file_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate Iteration 5 time-shift (left-shift) detection results across all deltas and thetas."
    )
    parser.add_argument(
        "--config", "-c",
        default="../config/iteration5_config.yaml",
        help="Path to iteration5_config.yaml (default: ../config/iteration5_config.yaml)"
    )
    parser.add_argument(
        "--detection_dir", "-d",
        default=None,
        help="Override path to '<general_output_path>/detection' containing '<theta>/<delta>ms/subchunk_scores.json'"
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
        "--keep_padded_tail",
        action="store_true",
        help="Keep circularly-padded subchunks beyond (original_length - delta) created by LSS_detection.py"
    )
    parser.add_argument(
        "--max_file_plots",
        type=int,
        default=None,
        help="Optional limit on the number of per-file stacked plots to generate per theta (default: all files)"
    )

    args = parser.parse_args()

    general_out = None
    cfg_deltas = None
    if os.path.isfile(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        general_out = cfg.get("general", {}).get("output_path")
        cfg_deltas = cfg.get("shifter", {}).get("delta_steps")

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

    grid, thetas, deltas = discover_detection_grid(detection_root, thetas=DEFAULT_THETAS, deltas=cfg_deltas)
    if not grid:
        print(f"[ERROR] No '<theta>/<delta>ms/subchunk_scores.json' files found inside '{detection_root}'.")
        sys.exit(1)

    print(f"[INFO] Found {len(grid)} (θ, Δ) detection runs across θ={thetas} and Δ={[format_delta_label(d) + 'ms' for d in deltas]}.")
    if args.ignore_last_chunk:
        print("[INFO] --ignore_last_chunk enabled: excluding final chunk from all calculations and plots.")
    if not args.keep_padded_tail:
        print("[INFO] Trimming circularly-padded tail beyond (original_length - delta) for accurate time alignment.")

    all_file_ids = load_all_data(
        grid, thetas, deltas,
        ignore_last_chunk=args.ignore_last_chunk,
        keep_padded_tail=args.keep_padded_tail,
    )
    print(f"[INFO] Loaded {len(all_file_ids)} unique files across the dataset.")

    # 1. Export CSV statistics (per-theta, master, and whole-dataset summary)
    export_statistics_csvs(grid, thetas, deltas, all_file_ids, out_dir)

    # 2. Plot whole-dataset Average Score vs. Delta separately for each theta (+ combined)
    plot_dataset_average_vs_delta(grid, thetas, deltas, all_file_ids, out_dir)

    # 3. Plot per-file stacked figures (aligned delta time plots + avg-vs-delta + all-deltas KDE distribution)
    files_to_plot = all_file_ids[:args.max_file_plots] if args.max_file_plots else all_file_ids
    plot_per_file_stacked(grid, thetas, deltas, files_to_plot, out_dir, smooth_window=args.smooth_window)


if __name__ == "__main__":
    main()
