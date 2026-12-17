"""AIE425 - Intelligent Recommender Systems
Section 3 Part 3 - File 2: Runtime Benchmark (Offline vs Online)
(Covers Tasks 5, 6, and 10)

Author: Moamen Yehia
Student ID: 222101702

Purpose:
    1. Measure offline preprocessing time (feature extraction + Z-score + K-means).
    2. Measure online similarity-search time and prediction time across multiple
       runs (1 warm-up + REPEATS timed runs) for global, strict, and relaxed CF.
    3. Compare theoretical comparison-count reduction (%) with measured
       execution-time reduction (%) side-by-side (Task 6).
    4. Calculate break-even query batches to offset offline overhead (Task 10).
"""

from math import fsum
from time import perf_counter

import numpy as np
import pandas as pd

from utils.splitter import get_project_root, build_sparse_dicts
from ..kmeans import user_features, kmeans
from ..collaborative_filtering.final_cf import rank_neighbors, predict_clipped


K = 10
TOP_K = 40
BETA = 10
LIMIT = 5
REPEATS = 5
TAG = "K10_k40_beta10_test"


def run_online_once(method, targets, requests, ratings, means, cl, pools, x_dict, centers):
    """Run one online pass: (1) neighbor search, (2) rating prediction."""
    chosen = {}
    comparisons = 0

    t0 = perf_counter()
    for u in targets:
        if method == "global":
            comparisons += len(ratings) - 1
            chosen[u] = rank_neighbors(u, ratings, ratings, means, TOP_K, BETA)

        elif method == "strict":
            own = cl[u]
            comparisons += len(pools[own]) - 1
            chosen[u] = rank_neighbors(u, pools[own], ratings, means, TOP_K, BETA)

        elif method == "relaxed":
            own = cl[u]
            comparisons += len(pools[own]) - 1
            local = rank_neighbors(u, pools[own], ratings, means, TOP_K, BETA)

            distances = {
                c: fsum((a - b) ** 2 for a, b in zip(x_dict[u], center))
                for c, center in centers.items()
                if c != own
            }
            other = min(distances, key=lambda c: (distances[c], c))

            comparisons += len(pools[other])
            extra = rank_neighbors(u, pools[other], ratings, means, LIMIT, BETA)

            chosen[u] = sorted(local + extra, key=lambda r: -r[1])[:TOP_K]
    search_s = perf_counter() - t0

    t1 = perf_counter()
    for u, i in requests:
        predict_clipped(u, i, chosen[u], ratings, means)
    prediction_s = perf_counter() - t1

    return comparisons, search_s, prediction_s, search_s + prediction_s


def main():
    root = get_project_root()
    out = root / "results"
    z_cols = user_features.Z_COLUMNS

    train = pd.read_csv(root / "dataset" / "train_full.csv", usecols=["user_id", "book_id", "rating"])
    ratings, _ = build_sparse_dicts(train)
    means = {u: fsum(r.values()) / len(r) for u, r in ratings.items()}

    cl = pd.read_csv(out / "s3_assignments_train_full.csv").set_index("user_id")["cluster_k10"].to_dict()
    x_dict = pd.read_csv(out / "s3_user_features_train_full.csv").set_index("user_id")[z_cols].T.to_dict("list")
    centers = pd.read_csv(out / "s3_centroids_train_full.csv").set_index("cluster")[z_cols].T.to_dict("list")

    pools = {c: [] for c in centers}
    for u, c in cl.items():
        pools[c].append(u)

    pairs = pd.read_csv(out / f"s3_compare_{TAG}_pairs.csv")
    targets = sorted(pairs["user_id"].unique())
    requests = list(pairs[["user_id", "book_id"]].itertuples(index=False, name=None))

    raw_rows = []

    # --- Offline preprocessing benchmark (1 warm-up + REPEATS runs) ---
    print(f"Benchmarking offline clustering (K={K}, 1 warm-up + {REPEATS} repeats)...")
    u_warm, _ = user_features.standardize(user_features.extract_features(train))
    kmeans.fit_kmeans(u_warm[z_cols].to_numpy(dtype=float), K)

    for run_id in range(1, REPEATS + 1):
        t0 = perf_counter()
        u_df, _ = user_features.standardize(user_features.extract_features(train))
        feat_s = perf_counter() - t0

        t1 = perf_counter()
        kmeans.fit_kmeans(u_df[z_cols].to_numpy(dtype=float), K)
        fit_s = perf_counter() - t1

        raw_rows.append({
            "phase": "offline",
            "method": f"kmeans_K{K}_10starts",
            "run": run_id,
            "comparisons": np.nan,
            "part1_s": feat_s,
            "part2_s": fit_s,
            "total_s": feat_s + fit_s,
        })

    # --- Online CF benchmark (1 warm-up + REPEATS runs) ---
    for method in ("global", "strict", "relaxed"):
        print(f"Benchmarking online {method} CF (1 warm-up + {REPEATS} repeats)...")
        run_online_once(method, targets, requests, ratings, means, cl, pools, x_dict, centers)

        for run_id in range(1, REPEATS + 1):
            comp, s_t, p_t, tot_t = run_online_once(
                method, targets, requests, ratings, means, cl, pools, x_dict, centers
            )
            raw_rows.append({
                "phase": "online",
                "method": method,
                "run": run_id,
                "comparisons": comp,
                "part1_s": s_t,
                "part2_s": p_t,
                "total_s": tot_t,
            })

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(out / "s3_p3_runtime_raw.csv", index=False)

    summary = (
        raw_df.groupby(["phase", "method"], as_index=False)
        .agg(
            comparisons=("comparisons", "first"),
            median_part1_s=("part1_s", "median"),
            median_part2_s=("part2_s", "median"),
            median_total_s=("total_s", "median"),
            mean_total_s=("total_s", "mean"),
            std_total_s=("total_s", "std"),
        )
    )
    summary.to_csv(out / "s3_p3_runtime_summary.csv", index=False)

    print("\n===== Runtime Summary (Median of Timed Runs, seconds) =====")
    print("(offline: part1=features+scale, part2=kmeans_fit | online: part1=search, part2=predict)")
    print(summary.round(5).to_string(index=False))

    # --- Task 6: Theoretical comparison reduction vs measured time reduction ---
    on = summary.loc[summary["phase"] == "online"].set_index("method")
    off = summary.loc[summary["phase"] == "offline"].iloc[0]
    offline_s = float(off["median_total_s"])

    g_comp = float(on.loc["global", "comparisons"])
    g_search = float(on.loc["global", "median_part1_s"])
    g_total = float(on.loc["global", "median_total_s"])

    # Also load all-users pairwise reduction from File 1 if available
    pw_path = out / "s3_p3_pairwise_comparisons.csv"
    pw_map = {}
    if pw_path.exists():
        pw_df = pd.read_csv(pw_path)
        pw_map = {
            "global": float(pw_df.loc[pw_df["method"] == "global_user_cf", "reduction_pct"].iloc[0]),
            "strict": float(pw_df.loc[pw_df["method"] == f"strict_cluster_K{K}", "reduction_pct"].iloc[0]),
            "relaxed": float(pw_df.loc[pw_df["method"] == f"relaxed_boundary_K{K}_unique_pairs", "reduction_pct"].iloc[0]),
        }

    compare_rows = []
    off_on_rows = []
    for method in ("global", "strict", "relaxed"):
        comp = float(on.loc[method, "comparisons"])
        s_t = float(on.loc[method, "median_part1_s"])
        p_t = float(on.loc[method, "median_part2_s"])
        tot_t = float(on.loc[method, "median_total_s"])
        off_cost = 0.0 if method == "global" else offline_s
        e2e_1batch = off_cost + tot_t

        comp_red = (1.0 - comp / g_comp) * 100.0
        search_red = (1.0 - s_t / g_search) * 100.0
        online_red = (1.0 - tot_t / g_total) * 100.0
        e2e_red = (1.0 - e2e_1batch / g_total) * 100.0

        compare_rows.append({
            "method": method,
            "query_comparisons": int(comp),
            "query_comp_reduction_pct": comp_red,
            "all_users_pair_reduction_pct": pw_map.get(method, np.nan),
            "measured_search_reduction_pct": search_red,
            "measured_online_reduction_pct": online_red,
            "online_speedup_x": g_total / tot_t,
            "e2e_1batch_reduction_pct": e2e_red,
            "search_share_of_online_pct": (s_t / tot_t) * 100.0,
        })

        saved_per_batch = g_total - tot_t
        breakeven_batches = (
            np.nan if (method == "global" or saved_per_batch <= 0)
            else off_cost / saved_per_batch
        )

        off_on_rows.append({
            "method": method,
            "offline_s": off_cost,
            "online_search_s": s_t,
            "online_predict_s": p_t,
            "online_total_s": tot_t,
            "end_to_end_1batch_s": e2e_1batch,
            "online_saved_per_batch_s": saved_per_batch,
            "breakeven_batches_30users": breakeven_batches,
            "breakeven_single_users": (breakeven_batches * len(targets)) if np.isfinite(breakeven_batches) else np.nan,
        })

    df_cmp = pd.DataFrame(compare_rows)
    df_cmp.to_csv(out / "s3_p3_theoretical_vs_measured.csv", index=False)

    df_off_on = pd.DataFrame(off_on_rows)
    df_off_on.to_csv(out / "s3_p3_offline_vs_online.csv", index=False)

    print("\n===== Theoretical Reduction vs Measured Runtime Reduction (Task 6) =====")
    print(df_cmp.round(4).to_string(index=False))

    print("\n===== Offline vs Online Cost & Break-Even Analysis (Task 10) =====")
    print(df_off_on.round(4).to_string(index=False))
    print("\nSaved: s3_p3_runtime_raw.csv, s3_p3_runtime_summary.csv, s3_p3_theoretical_vs_measured.csv, s3_p3_offline_vs_online.csv")


if __name__ == "__main__":
    main()