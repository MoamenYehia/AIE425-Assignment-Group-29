"""AIE425 - Intelligent Recommender Systems
Section 3 Part 3 - File 1: Theoretical Pairwise Comparisons & Imbalance
(Covers Tasks 1, 2, 3, 4, and 8)

Author: Moamen Yehia
Student ID: 222101702

Purpose:
    1. Calculate C_global = m * (m - 1) / 2.
    2. Calculate C_cluster = sum(m_c * (m_c - 1) / 2) for actual K=10 clusters.
    3. Calculate unique cross-cluster pairs for boundary-relaxed CF.
    4. Calculate reduction (%) and reduction factor (C_global / C_cluster).
    5. Analyze how cluster size imbalance changes total comparisons (same K=10).
    6. Cross-check 30-target-user online query counts against Part 1 & Part 2 CSVs.
"""

import json
from math import fsum

import pandas as pd

from utils.splitter import get_project_root


K = 10
Z_COLUMNS = ["z_mean_rating", "z_log_activity", "z_std_rating"]


def count_unique_pairs(sizes):
    """Exact PDF formula: sum of m_c * (m_c - 1) / 2 across all clusters."""
    return sum(s * (s - 1) // 2 for s in sizes)


def find_nearest_other_cluster(user_vec, own_cluster, centroids):
    """Return the cluster ID (not own_cluster) with smallest squared Euclidean distance."""
    best_cluster = None
    best_dist = None
    for c, center in centroids.items():
        if c == own_cluster:
            continue
        dist = fsum((a - b) ** 2 for a, b in zip(user_vec, center))
        if best_dist is None or dist < best_dist or (dist == best_dist and c < best_cluster):
            best_dist = dist
            best_cluster = c
    return best_cluster


def main():
    root = get_project_root()
    out = root / "results"
    out.mkdir(exist_ok=True)

    # Load full-training cluster assignments (K=10), features, and centroids
    assign_df = pd.read_csv(out / "s3_assignments_train_full.csv")
    feat_df = pd.read_csv(out / "s3_user_features_train_full.csv")
    cent_df = pd.read_csv(out / "s3_centroids_train_full.csv")

    cl = assign_df.set_index("user_id")["cluster_k10"].to_dict()
    x_dict = feat_df.set_index("user_id")[Z_COLUMNS].T.to_dict("list")
    centroids = cent_df.set_index("cluster")[Z_COLUMNS].T.to_dict("list")

    # Group users by cluster ID
    pools = {}
    for u, c in cl.items():
        pools.setdefault(c, []).append(u)

    sizes = [len(pools[c]) for c in sorted(pools)]
    m = len(cl)

    # --- Tasks 1, 2, 3, 4: All-users pairwise comparisons ---
    c_global = m * (m - 1) // 2
    c_cluster = count_unique_pairs(sizes)

    # Boundary-relaxed (all users also search their nearest alternative cluster)
    nearest_alt = {
        u: find_nearest_other_cluster(x_dict[u], cl[u], centroids)
        for u in cl
    }

    # Directed lookup count if every user queries own cluster + nearest alternative cluster
    relaxed_directed = sum((len(pools[cl[u]]) - 1) + len(pools[nearest_alt[u]]) for u in cl)

    # Unique undirected pairs: within-cluster pairs + cross-cluster pairs (no double counting)
    cross_pairs = set()
    for u, alt_c in nearest_alt.items():
        for v in pools[alt_c]:
            pair = (u, v) if u < v else (v, u)
            cross_pairs.add(pair)
    c_relaxed_unique = c_cluster + len(cross_pairs)

    pairwise_rows = [
        {
            "method": "global_user_cf",
            "formula": "m*(m-1)/2",
            "unique_pairs": c_global,
            "reduction_pct": 0.0,
            "reduction_factor": 1.0,
        },
        {
            "method": f"strict_cluster_K{K}",
            "formula": "sum(m_c*(m_c-1)/2)",
            "unique_pairs": c_cluster,
            "reduction_pct": (1.0 - c_cluster / c_global) * 100.0,
            "reduction_factor": c_global / c_cluster,
        },
        {
            "method": f"relaxed_boundary_K{K}_unique_pairs",
            "formula": "C_cluster + |unique cross-cluster pairs|",
            "unique_pairs": c_relaxed_unique,
            "reduction_pct": (1.0 - c_relaxed_unique / c_global) * 100.0,
            "reduction_factor": c_global / c_relaxed_unique,
        },
    ]

    df_pairwise = pd.DataFrame(pairwise_rows)
    df_pairwise.to_csv(out / "s3_p3_pairwise_comparisons.csv", index=False)

    print("===== All-Users Pairwise Comparisons (Tasks 1-4) =====")
    print(f"Total users (m): {m} | Clusters (K): {K}")
    print(f"Actual cluster sizes: {sizes}")
    print(df_pairwise.round(4).to_string(index=False))
    print(
        f"\nNote (Relaxed all-users): directed lookups = {relaxed_directed:,} "
        f"(vs global directed m*(m-1) = {m * (m - 1):,}, "
        f"reduction = {(1 - relaxed_directed / (m * (m - 1))) * 100:.4f}%)"
    )

    # --- Task 8: Effect of cluster size imbalance (same m=3000, same K=10) ---
    base_size = m // K
    rem = m % K
    balanced_sizes = [base_size + (1 if i < rem else 0) for i in range(K)]

    # Moderate skew: 50% of users in one cluster, rest spread evenly across 9 clusters
    half = m // 2
    rest = m - half
    mod_sizes = [half] + [rest // (K - 1) + (1 if i < rest % (K - 1) else 0) for i in range(K - 1)]

    # Extreme worst-case skew: 1 giant cluster + (K-1) singleton clusters
    extreme_sizes = [m - (K - 1)] + [1] * (K - 1)

    scenarios = [
        ("balanced_ideal", balanced_sizes),
        ("actual_train_full_K10", sizes),
        ("moderate_skew_50pct_in_1", mod_sizes),
        ("extreme_skew_worst_case", extreme_sizes),
    ]

    c_balanced = count_unique_pairs(balanced_sizes)
    imbalance_rows = []
    for name, s_list in scenarios:
        c_val = count_unique_pairs(s_list)
        imbalance_rows.append({
            "scenario": name,
            "min_size": min(s_list),
            "max_size": max(s_list),
            "size_std": float(pd.Series(s_list).std(ddof=1)),
            "C_cluster": c_val,
            "reduction_vs_global_pct": (1.0 - c_val / c_global) * 100.0,
            "reduction_factor": c_global / c_val,
            "ratio_vs_balanced": c_val / c_balanced,
            "extra_pairs_vs_balanced": c_val - c_balanced,
        })

    df_imb = pd.DataFrame(imbalance_rows)
    df_imb.to_csv(out / "s3_p3_cluster_imbalance_analysis.csv", index=False)

    print("\n===== Cluster Imbalance Analysis (Task 8, K=10) =====")
    print(df_imb.round(4).to_string(index=False))

    # --- Verify 30-target-user online query counts against Part 1 & Part 2 ---
    targets_json = json.loads((out / "target_users.json").read_text(encoding="utf-8"))
    targets = sorted(p["user_id"] for g in targets_json.values() for p in g)
    q = len(targets)

    q_global = q * (m - 1)
    q_strict = sum(len(pools[cl[u]]) - 1 for u in targets)
    q_cross = sum(len(pools[nearest_alt[u]]) for u in targets)
    q_relaxed = q_strict + q_cross
    q_balanced_ideal = q * (m / K - 1)

    cmp_df = pd.read_csv(out / "s3_compare_K10_k40_beta10_test_summary.csv")
    bnd_df = pd.read_csv(out / "s3_boundary_cap5_K10_k40_beta10_test_summary.csv")

    meas_global = int(cmp_df.loc[cmp_df["method"] == "global", "comparisons"].iloc[0])
    meas_strict = int(cmp_df.loc[cmp_df["method"] == "cluster", "comparisons"].iloc[0])
    meas_relaxed = int(bnd_df.loc[bnd_df["method"] == "relaxed", "comparisons"].iloc[0])

    query_rows = [
        {
            "method": "global_user_cf",
            "formula_count": q_global,
            "measured_saved_count": meas_global,
            "exact_match": q_global == meas_global,
            "reduction_pct": 0.0,
            "reduction_factor": 1.0,
        },
        {
            "method": f"strict_cluster_K{K}_balanced_ideal",
            "formula_count": round(q_balanced_ideal, 1),
            "measured_saved_count": meas_strict,
            "exact_match": False,
            "reduction_pct": (1.0 - q_balanced_ideal / q_global) * 100.0,
            "reduction_factor": q_global / q_balanced_ideal,
        },
        {
            "method": f"strict_cluster_K{K}_actual",
            "formula_count": q_strict,
            "measured_saved_count": meas_strict,
            "exact_match": q_strict == meas_strict,
            "reduction_pct": (1.0 - q_strict / q_global) * 100.0,
            "reduction_factor": q_global / q_strict,
        },
        {
            "method": f"relaxed_boundary_K{K}_actual",
            "formula_count": q_relaxed,
            "measured_saved_count": meas_relaxed,
            "exact_match": q_relaxed == meas_relaxed,
            "reduction_pct": (1.0 - q_relaxed / q_global) * 100.0,
            "reduction_factor": q_global / q_relaxed,
        },
    ]

    df_query = pd.DataFrame(query_rows)
    df_query.to_csv(out / "s3_p3_target_query_counts.csv", index=False)

    print("\n===== Online Query Counts Check (30 Target Users) =====")
    print(df_query.round(4).to_string(index=False))
    print("\nSaved: s3_p3_pairwise_comparisons.csv, s3_p3_cluster_imbalance_analysis.csv, s3_p3_target_query_counts.csv")


if __name__ == "__main__":
    main()