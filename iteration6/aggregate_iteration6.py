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
DEFAULT_SPLIT_TYPES = ["strict", "border"]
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
    Resolves the pre-attack baseline (nr_parts=1) subchunk_scores.json for a given theta.
    Supports:
      - Direct path to a .json file
      - Folder containing subchunk_scores.json directly
      - Root detection folder containing '<theta>/subchunk_scores.json'
      - Iteration 5 detection folder containing '<theta>/0ms/subchunk_scores.json'
      - Folder containing '<theta>_*/subchunk_scores.json' (e.g. '0.18_pre_splice_detection/subchunk_scores.json')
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

    t_candidates = [
        os.path.join(baseline_input, theta_str, "subchunk_scores.json"),
        os.path.join(baseline_input, theta_str, "0ms", "subchunk_scores.json"),
        os.path.join(baseline_input, theta_str, "1", "subchunk_scores.json"),
    ]
    for cand in t_candidates:
        if os.path.isfile(cand):
            return cand

    # Fallback: match subdirectory starting with '<theta>_' or '<theta>-'
    for entry in sorted(os.listdir(baseline_input)):
        if entry.startswith(f"{theta_str}_") or entry.startswith(f"{theta_str}-"):
            cand = os.path.join(baseline_input, entry, "subchunk_scores.json")
            if os.path.isfile(cand):
                return cand

    return None


def discover_attack_grid(detection_root, thetas=None, number_of_parts=None):
    """
    Discovers all available (theta, split_type, nr_parts) subchunk_scores.json files under:
      <detection_root>/<theta>/<nr>-<split_type>/subchunk_scores.json
    """
    grid = {}  # (theta_str, split_type, nr_parts) -> info dict
    found_thetas = []
    found_split_types = []
    found_parts = []

    if thetas is None:
        thetas = [
            d for d in sorted(os.listdir(detection_root))
            if os.path.isdir(os.path.join(detection_root, d))
        ]
    else:
        thetas = [str(t) for t in thetas]

    allowed_parts = set(int(k) for k in number_of_parts) if number_of_parts is not None else None

    for t_str in thetas:
        t_dir = os.path.join(detection_root, t_str)
        if not os.path.isdir(t_dir):
            continue

        for entry in sorted(os.listdir(t_dir)):
            sub_dir = os.path.join(t_dir, entry)
            if not os.path.isdir(sub_dir):
                continue
            m = re.match(r"^(\d+)-([a-zA-Z0-9_]+)$", entry)
            if not m:
                continue
            nr = int(m.group(1))
            split_type = m.group(2)
            if allowed_parts is not None and nr not in allowed_parts:
                continue

            json_path = os.path.join(sub_dir, "subchunk_scores.json")
            if not os.path.isfile(json_path):
                continue

            if t_str not in found_thetas:
                found_thetas.append(t_str)
            if split_type not in found_split_types:
                found_split_types.append(split_type)
            if nr not in found_parts:
                found_parts.append(nr)

            grid[(t_str, split_type, nr)] = {
                "theta": float(t_str),
                "theta_str": t_str,
                "split_type": split_type,
                "nr_parts": nr,
                "json_path": json_path,
            }

    found_thetas.sort(key=lambda x: float(x))
    # Keep canonical order ['strict', 'border'] first if present
    ordered_splits = [s for s in DEFAULT_SPLIT_TYPES if s in found_split_types]
    ordered_splits.extend(sorted(s for s in found_split_types if s not in ordered_splits))
    found_parts.sort()
    return grid, found_thetas, ordered_splits, found_parts


def load_json_file_scores(json_path, field_name="subchunks_pos", ignore_last_chunk=False):
    """Loads a single subchunk_scores.json into {file_id: {t, y, mean, stats}}."""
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


def load_all_data(grid, baseline_paths, thetas, ignore_last_chunk=False, baseline_field="subchunks_pos"):
    """
    Loads both the pre-attack baseline (nr_parts=1) and all attack configurations.
    Returns (all_file_ids, baselines_by_theta).
    """
    all_file_ids = []

    baselines = {}
    for t_str in thetas:
        b_path = baseline_paths.get(t_str)
        if b_path and os.path.isfile(b_path):
            thr, files_map, fids = load_json_file_scores(
                b_path, field_name=baseline_field, ignore_last_chunk=ignore_last_chunk
            )
            baselines[t_str] = {
                "json_path": b_path,
                "threshold": thr,
                "files": files_map,
            }
            for fid in fids:
                if fid not in all_file_ids:
                    all_file_ids.append(fid)
            print(f"[INFO] Loaded baseline (nr_parts=1) for θ={t_str}: {b_path} ({len(files_map)} files)")
        else:
            print(f"[WARN] No pre-attack baseline found for θ={t_str}. Plots will omit nr_parts=1 for θ={t_str}.")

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


def export_statistics_csvs(grid, baselines, thetas, split_types, parts_list, all_file_ids, out_dir):
    """
    Exports:
      1. distribution_stats_theta_<theta>.csv — per-file stats across baseline (k=1) and all (split_type, k)
      2. distribution_stats_all.csv           — combined master CSV across all thetas
      3. dataset_summary_by_parts.csv         — compact dataset-level summary per (theta, split_type, nr_parts)
    """
    stat_keys = [f"p{p}" for p in PERCENTILES] + ["mean", "std"]

    master_header = ["file_id"]
    master_cases = []
    summary_rows = []

    for t_str in thetas:
        t_clean = t_str.replace(".", "_")
        theta_header = ["file_id"]
        theta_cases = []

        # Baseline (nr_parts = 1) columns
        if t_str in baselines:
            prefix = f"theta_{t_clean}_baseline_k1"
            master_cases.append(("baseline", t_str, None, 1, prefix))
            theta_cases.append(("baseline", t_str, None, 1, prefix))
            for sk in stat_keys:
                master_header.append(f"{prefix}_{sk}")
                theta_header.append(f"{prefix}_{sk}")

            b_files = baselines[t_str]["files"]
            b_means = [b_files[fid]["mean"] for fid in all_file_ids if fid in b_files]
            if b_means:
                arr = np.array(b_means, dtype=float)
                p5, p50, p95 = np.percentile(arr, [5, 50, 95])
                for sp in split_types:
                    summary_rows.append([
                        t_str, sp, 1, len(arr),
                        round(float(np.mean(arr)), 6), round(float(np.std(arr)), 6),
                        round(float(p5), 6), round(float(p50), 6), round(float(p95), 6),
                    ])

        # Attack configurations
        for sp in split_types:
            for nr in parts_list:
                if (t_str, sp, nr) not in grid:
                    continue
                prefix = f"theta_{t_clean}_{sp}_k{nr}"
                master_cases.append(("attack", t_str, sp, nr, prefix))
                theta_cases.append(("attack", t_str, sp, nr, prefix))
                for sk in stat_keys:
                    master_header.append(f"{prefix}_{sk}")
                    theta_header.append(f"{prefix}_{sk}")

                info = grid[(t_str, sp, nr)]
                f_means = [info["files"][fid]["mean"] for fid in all_file_ids if fid in info["files"]]
                if f_means:
                    arr = np.array(f_means, dtype=float)
                    p5, p50, p95 = np.percentile(arr, [5, 50, 95])
                    summary_rows.append([
                        t_str, sp, nr, len(arr),
                        round(float(np.mean(arr)), 6), round(float(np.std(arr)), 6),
                        round(float(p5), 6), round(float(p50), 6), round(float(p95), 6),
                    ])

        # Write per-theta CSV
        theta_csv_path = os.path.join(out_dir, f"distribution_stats_theta_{t_clean}.csv")
        with open(theta_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(theta_header)
            for fid in all_file_ids:
                row = [fid]
                for (kind, ts, sp, nr, _) in theta_cases:
                    if kind == "baseline":
                        f_data = baselines[ts]["files"].get(fid)
                    else:
                        f_data = grid[(ts, sp, nr)]["files"].get(fid)
                    stats = f_data["stats"] if f_data else {sk: None for sk in stat_keys}
                    row.extend([stats[sk] for sk in stat_keys])
                writer.writerow(row)
        print(f"[CSV] Saved θ={t_str} statistics CSV -> {theta_csv_path}")

    # Write master CSV
    master_csv_path = os.path.join(out_dir, "distribution_stats_all.csv")
    with open(master_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(master_header)
        for fid in all_file_ids:
            row = [fid]
            for (kind, ts, sp, nr, _) in master_cases:
                if kind == "baseline":
                    f_data = baselines[ts]["files"].get(fid)
                else:
                    f_data = grid[(ts, sp, nr)]["files"].get(fid)
                stats = f_data["stats"] if f_data else {sk: None for sk in stat_keys}
                row.extend([stats[sk] for sk in stat_keys])
            writer.writerow(row)
    print(f"[CSV] Saved master statistics CSV -> {master_csv_path}")

    # Write dataset summary CSV
    summary_csv_path = os.path.join(out_dir, "dataset_summary_by_parts.csv")
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "theta", "split_type", "nr_parts", "num_files",
            "dataset_mean", "dataset_std", "p5_of_means", "median_of_means", "p95_of_means"
        ])
        writer.writerows(summary_rows)
    print(f"[CSV] Saved dataset summary CSV -> {summary_csv_path}")


def plot_dataset_average_vs_parts(grid, baselines, thetas, split_types, parts_list, all_file_ids, out_dir):
    """
    Creates:
      - One plot per split_type (e.g. 'strict', 'border'):
          Ox = Number of Parts (including nr_parts = 1 baseline),
          Oy = Dataset Average Score, plotting BOTH thetas (0.18 & 0.36) on the same graph.
      - One combined plot comparing all (theta, split_type) curves together.
    """
    theta_colors = {"0.18": "#1f77b4", "0.36": "#2ca02c"}
    split_styles = {"strict": "-", "border": "--"}

    combined_fig, combined_ax = plt.subplots(figsize=(9.5, 5.5))
    all_x_ticks = set()

    for sp in split_types:
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        sp_x_ticks = set()

        for idx_t, t_str in enumerate(thetas):
            xs = []
            means = []
            stds = []

            # Pre-attack baseline: nr_parts = 1
            if t_str in baselines:
                b_files = baselines[t_str]["files"]
                b_means = [b_files[fid]["mean"] for fid in all_file_ids if fid in b_files]
                if b_means:
                    xs.append(1)
                    means.append(float(np.mean(b_means)))
                    stds.append(float(np.std(b_means)))
                    sp_x_ticks.add(1)
                    all_x_ticks.add(1)

            # Reorder attacks: nr_parts = k
            for nr in parts_list:
                if (t_str, sp, nr) not in grid:
                    continue
                info = grid[(t_str, sp, nr)]
                f_means = [info["files"][fid]["mean"] for fid in all_file_ids if fid in info["files"]]
                if not f_means:
                    continue
                xs.append(nr)
                means.append(float(np.mean(f_means)))
                stds.append(float(np.std(f_means)))
                sp_x_ticks.add(nr)
                all_x_ticks.add(nr)

            if not xs:
                continue

            x_arr = np.array(xs, dtype=float)
            m_arr = np.array(means, dtype=float)
            s_arr = np.array(stds, dtype=float)
            color = theta_colors.get(t_str, f"C{idx_t}")

            ax.plot(x_arr, m_arr, marker="o", color=color, linewidth=2.4, label=f"θ = {t_str} (Dataset Mean)")
            ax.fill_between(x_arr, m_arr - s_arr, m_arr + s_arr, color=color, alpha=0.16, label=f"θ = {t_str} (±1σ)")

            for x_v, y_v in zip(x_arr, m_arr):
                offset_y = 8 if idx_t % 2 == 0 else -14
                ax.annotate(f"{y_v:.4f}", (x_v, y_v), textcoords="offset points", xytext=(0, offset_y), ha="center", fontsize=8.5, color=color)

            # Also plot on combined comparison graph
            ls = split_styles.get(sp, "-")
            marker = "o" if sp == "strict" else "s"
            combined_ax.plot(
                x_arr, m_arr, marker=marker, linestyle=ls, color=color, linewidth=2.2,
                label=f"θ = {t_str} | {sp}"
            )

        ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.set_title(f"Whole-Dataset Average Watermark Score vs. Number of Parts ({sp.capitalize()} Split)", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Number of Parts (k = 1 is unattacked baseline)", fontsize=10.5)
        ax.set_ylabel("Dataset Average Score", fontsize=10.5)
        if sp_x_ticks:
            ax.set_xticks(sorted(sp_x_ticks))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()

        out_path = os.path.join(out_dir, f"dataset_avg_score_vs_parts_{sp}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[PLOT] Saved global {sp} split plot -> {out_path}")

    combined_ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    combined_ax.set_title("Whole-Dataset Average Watermark Score vs. Number of Parts (All Split Types & θ)", fontsize=11.5, fontweight="bold")
    combined_ax.set_xlabel("Number of Parts (k = 1 is unattacked baseline)", fontsize=10.5)
    combined_ax.set_ylabel("Dataset Average Score", fontsize=10.5)
    if all_x_ticks:
        combined_ax.set_xticks(sorted(all_x_ticks))
    combined_ax.grid(True, linestyle="--", alpha=0.4)
    combined_ax.legend(loc="best", fontsize=9)
    combined_fig.tight_layout()
    combined_out = os.path.join(out_dir, "dataset_avg_score_vs_parts_all.png")
    combined_fig.savefig(combined_out, dpi=150)
    plt.close(combined_fig)
    print(f"[PLOT] Saved combined global plot -> {combined_out}")


def plot_per_file_stacked(grid, baselines, thetas, split_types, parts_list, all_file_ids, out_dir, smooth_window=8):
    """
    For each audio file, creates a single vertically-stacked PNG containing:
      1. Time-series score plots for ALL attack configurations (all thetas x split_types x nr_parts),
         each overlaid with the pre-attack baseline (nr_parts=1) for that theta.
      2. One summary plot per split_type (e.g. strict, border) with:
         Ox = Number of Parts (including nr_parts = 1 baseline),
         Oy = File's Average Score, plotting BOTH thetas (0.18 & 0.36).
    """
    per_file_dir = os.path.join(out_dir, "per_file_plots")
    os.makedirs(per_file_dir, exist_ok=True)

    # Build ordered list of all attack configuration panels
    attack_panels = []
    for t_str in thetas:
        for sp in split_types:
            for nr in parts_list:
                if (t_str, sp, nr) in grid:
                    attack_panels.append((t_str, sp, nr))

    n_attack_panels = len(attack_panels)
    n_summary_panels = len(split_types)
    total_rows = n_attack_panels + n_summary_panels
    if total_rows == 0:
        return

    theta_colors = {"0.18": "#1f77b4", "0.36": "#2ca02c"}
    print(
        f"[PLOT] Generating {len(all_file_ids)} per-file stacked plots "
        f"({n_attack_panels} attack panels + {n_summary_panels} split-type summary panels each)..."
    )

    for fid in tqdm(all_file_ids, desc="Per-File Stacked Plots"):
        stem = os.path.splitext(fid)[0]

        fig_height = n_attack_panels * 2.25 + n_summary_panels * 3.4 + 0.8
        fig, axes = plt.subplots(
            nrows=total_rows,
            ncols=1,
            figsize=(13, fig_height),
            gridspec_kw={"height_ratios": [1.0] * n_attack_panels + [1.45] * n_summary_panels},
        )
        if total_rows == 1:
            axes = [axes]

        # --- 1. Time-series panels for all attack configurations ---
        for idx_p, (t_str, sp, nr) in enumerate(attack_panels):
            ax = axes[idx_p]
            info = grid[(t_str, sp, nr)]
            f_data = info["files"].get(fid)
            b_data = baselines[t_str]["files"].get(fid) if t_str in baselines else None
            main_color = theta_colors.get(t_str, "#1f77b4")

            # Baseline (k=1) reference curve
            if b_data and len(b_data["t"]) > 0:
                if smooth_window > 1 and len(b_data["y"]) >= smooth_window:
                    ax.plot(b_data["t"], b_data["y"], color="#7f7f7f", alpha=0.20, linewidth=0.8)
                    ax.plot(
                        b_data["t"], moving_average(b_data["y"], smooth_window),
                        color="#555555", linestyle="-.", linewidth=1.5,
                        label=f"Baseline k=1 Smoothed (mean={b_data['mean']:.4f})"
                    )
                else:
                    ax.plot(
                        b_data["t"], b_data["y"], color="#555555", linestyle="-.", linewidth=1.2,
                        label=f"Baseline k=1 (mean={b_data['mean']:.4f})"
                    )

            # Attacked (reordered) curve
            max_t = 10.0
            if f_data and len(f_data["t"]) > 0:
                max_t = max(float(f_data["t"][-1]) + 0.1, 9.8)
                if smooth_window > 1 and len(f_data["y"]) >= smooth_window:
                    ax.plot(f_data["t"], f_data["y"], color=main_color, alpha=0.28, linewidth=0.9, label="Reordered (53ms raw)")
                    ax.plot(
                        f_data["t"], moving_average(f_data["y"], smooth_window),
                        color=main_color, linewidth=2.0,
                        label=f"Reordered Smoothed (mean={f_data['mean']:.4f})"
                    )
                else:
                    ax.plot(
                        f_data["t"], f_data["y"], color=main_color, linewidth=1.4,
                        label=f"Reordered (mean={f_data['mean']:.4f})"
                    )

            ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
            ax.set_title(
                f"[Panel {idx_p + 1}/{n_attack_panels}]  θ = {t_str}  |  Split = {sp}  |  k = {nr} parts  —  {fid}",
                fontsize=10, fontweight="bold", loc="left"
            )
            ax.set_ylabel("Score", fontsize=9)
            ax.set_xlim(0.0, max_t)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="upper right", fontsize=8, ncol=2)

        if n_attack_panels > 0:
            axes[n_attack_panels - 1].set_xlabel("Time (seconds)", fontsize=9.5)

        # --- 2. One summary panel per split type (Ox = nr_parts including k=1, Oy = File Avg Score, BOTH thetas) ---
        for idx_s, sp in enumerate(split_types):
            ax_sum = axes[n_attack_panels + idx_s]
            x_ticks = set()

            for idx_t, t_str in enumerate(thetas):
                xs = []
                ys = []

                if t_str in baselines and fid in baselines[t_str]["files"]:
                    xs.append(1)
                    ys.append(baselines[t_str]["files"][fid]["mean"])
                    x_ticks.add(1)

                for nr in parts_list:
                    if (t_str, sp, nr) not in grid:
                        continue
                    f_data = grid[(t_str, sp, nr)]["files"].get(fid)
                    if not f_data:
                        continue
                    xs.append(nr)
                    ys.append(f_data["mean"])
                    x_ticks.add(nr)

                if xs:
                    c = theta_colors.get(t_str, f"C{idx_t}")
                    ax_sum.plot(xs, ys, marker="o", color=c, linewidth=2.3, label=f"θ = {t_str} (File Avg Score)")
                    for x_v, y_v in zip(xs, ys):
                        offset_y = 7 if idx_t % 2 == 0 else -13
                        ax_sum.annotate(f"{y_v:.4f}", (x_v, y_v), textcoords="offset points", xytext=(0, offset_y), ha="center", fontsize=8, color=c)

            ax_sum.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
            ax_sum.set_title(
                f"[File Summary — {sp.capitalize()} Split] Average Score vs. Number of Parts (Both θ) — {fid}",
                fontsize=10.5, fontweight="bold", loc="left"
            )
            ax_sum.set_xlabel("Number of Parts (k = 1 is unattacked baseline)", fontsize=9.5)
            ax_sum.set_ylabel("File Average Score", fontsize=9.5)
            if x_ticks:
                ax_sum.set_xticks(sorted(x_ticks))
            ax_sum.grid(True, linestyle="--", alpha=0.4)
            ax_sum.legend(loc="best", fontsize=8.5)

        fig.suptitle(f"Iteration 6 Segment-Reordering Analysis — {fid}", fontsize=13, fontweight="bold", y=0.999)
        fig.tight_layout(rect=[0, 0, 1, 0.996])

        out_png = os.path.join(per_file_dir, f"{stem}_all_reorder_attacks.png")
        fig.savefig(out_png, dpi=130)
        plt.close(fig)

    print(f"[DONE] Saved {len(all_file_ids)} per-file stacked plots -> {per_file_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate Iteration 6 segment-reordering detection results across all split types, part counts, and thetas."
    )
    parser.add_argument(
        "--config", "-c",
        default="../config/iteration6_config.yaml",
        help="Path to iteration6_config.yaml (default: ../config/iteration6_config.yaml)"
    )
    parser.add_argument(
        "--detection_dir", "-d",
        default=None,
        help="Override path to '<general_output_path>/detection' containing '<theta>/<nr>-<split_type>/subchunk_scores.json'"
    )
    parser.add_argument(
        "--baseline_dir", "-b",
        default=None,
        help="Folder containing the pre-attack (nr_parts=1) detection output JSON(s) (e.g. '../../iteration5_files/detection' or a folder with '<theta>/subchunk_scores.json')"
    )
    parser.add_argument(
        "--baseline_0_18",
        default=None,
        help="Optional explicit path to the pre-attack (nr_parts=1) detection folder/JSON for theta=0.18"
    )
    parser.add_argument(
        "--baseline_0_36",
        default=None,
        help="Optional explicit path to the pre-attack (nr_parts=1) detection folder/JSON for theta=0.36"
    )
    parser.add_argument(
        "--baseline_field",
        choices=["subchunks_pos", "subchunks_neg"],
        default="subchunks_pos",
        help="Which subchunk field to read from the baseline JSON (default: subchunks_pos)"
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
        help="Ignore all subchunks belonging to the last chunk of each file (recommended when shuffle_parts used --ignore_last_chunk)"
    )
    parser.add_argument(
        "--max_file_plots",
        type=int,
        default=None,
        help="Optional limit on the number of per-file stacked plots to generate (default: all files)"
    )

    args = parser.parse_args()

    general_out = None
    cfg_parts = None
    cfg_baseline_dir = None
    if os.path.isfile(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        general_out = cfg.get("general", {}).get("output_path")
        cfg_parts = cfg.get("reorder_attack", {}).get("number_of_parts")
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

    grid, thetas, split_types, parts_list = discover_attack_grid(
        detection_root, thetas=DEFAULT_THETAS, number_of_parts=cfg_parts
    )
    if not grid:
        print(f"[ERROR] No '<theta>/<nr>-<split_type>/subchunk_scores.json' files found inside '{detection_root}'.")
        sys.exit(1)

    print(f"[INFO] Found {len(grid)} attack detection runs: θ={thetas}, split_types={split_types}, k={parts_list}.")
    if args.ignore_last_chunk:
        print("[INFO] --ignore_last_chunk enabled: excluding final chunk from all calculations and plots.")

    # Resolve pre-attack baseline (nr_parts = 1) JSONs for each theta
    baseline_root = args.baseline_dir or cfg_baseline_dir
    explicit_baselines = {
        "0.18": args.baseline_0_18,
        "0.36": args.baseline_0_36,
    }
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

    # 1. Export CSV statistics
    export_statistics_csvs(grid, baselines, thetas, split_types, parts_list, all_file_ids, out_dir)

    # 2. Global plots: one per split type (Ox = nr_parts including k=1, Oy = dataset avg score, both thetas)
    plot_dataset_average_vs_parts(grid, baselines, thetas, split_types, parts_list, all_file_ids, out_dir)

    # 3. Per-file stacked plots (all attack configs + one avg-vs-parts plot per split type for both thetas)
    files_to_plot = all_file_ids[:args.max_file_plots] if args.max_file_plots else all_file_ids
    plot_per_file_stacked(
        grid, baselines, thetas, split_types, parts_list, files_to_plot, out_dir,
        smooth_window=args.smooth_window
    )


if __name__ == "__main__":
    main()
