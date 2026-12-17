"""AIE425 - Intelligent Recommender Systems
Section 3 Part 3 - File 3: Memory Estimates & Effect of Increasing K
(Covers Tasks 7 and 9)

Author: Moamen Yehia
Student ID: 222101702

Purpose:
    1. Estimate 64-bit float memory for dense global similarity matrix,
       dense cluster-restricted similarity matrices (balanced, actual, skewed),
       and clustering metadata, plus actual sparse ratings dict size.
    2. Show hypothetical formula scaling at 10x users (m = 30,000).
    3. Combine K-means metrics, theoretical C_cluster, memory, runtime,
       accuracy (MAE, RMSE), and coverage across K in {5, 10, 15, 20, 30, 50}.
"""

import json
import sys

import pandas as pd

from utils.splitter import get_project_root, build_sparse_dicts


K_VALUES = (5, 10, 15, 20, 30, 50)
K_MAIN = 10
D = 3               # mean_rating, log_activity, std_rating
FLOAT64_BYTES = 8
MB = 1024 ** 2


def bytes_to_mb(n_bytes):
    return n_bytes / MB


def main():
    root = get_project_root()
    out = root / "results"

    s1 = json.loads((out / "s1_summary_metrics.json").read_text(encoding="utf-8"))
    m = int(s1["m_users"])
    c_global = m * (m - 1) // 2

    # --- Task 7: Memory estimates (float64 = 8 bytes) ---
    assign_full = pd.read_csv(out / "s3_assignments_train_full.csv")
    sizes_k10 = assign_full["cluster_k10"].value_counts().sort_index().tolist()

    global_dense_entries = m * m
    global_sym_entries = m * (m - 1) // 2

    cluster_dense_entries = sum(s * s for s in sizes_k10)
    cluster_sym_entries = sum(s * (s - 1) // 2 for s in sizes_k10)

    balanced_sizes = [m // K_MAIN] * K_MAIN
    bal_dense_entries = sum(s * s for s in balanced_sizes)

    extreme_sizes = [m - (K_MAIN - 1)] + [1] * (K_MAIN - 1)
    ext_dense_entries = sum(s * s for s in extreme_sizes)

    # Extra metadata stored for clustering (features m x d, centroids K x d, labels m x 1)
    clustering_meta_bytes = (m * D + K_MAIN * D + m) * FLOAT64_BYTES

    # Approximate actual sparse dictionary size used in Python code
    train_full = pd.read_csv(root / "dataset" / "train_full.csv", usecols=["user_id", "book_id", "rating"])
    user_ratings, _ = build_sparse_dicts(train_full)
    sparse_bytes = sys.getsizeof(user_ratings)
    for inner in user_ratings.values():
        sparse_bytes += sys.getsizeof(inner)
        sparse_bytes += len(inner) * (sys.getsizeof(1) + sys.getsizeof(1.0))

    # Hypothetical 10x larger dataset (formula projection ONLY, not measured)
    m_10x = m * 10
    global_10x_bytes = (m_10x * m_10x) * FLOAT64_BYTES
    cluster_bal_10x_bytes = K_MAIN * ((m_10x // K_MAIN) ** 2) * FLOAT64_BYTES

    mem_rows = [
        {
            "structure": "Dense global user-sim matrix (m x m, float64)",
            "scope": f"measured_dims (m={m})",
            "entries": global_dense_entries,
            "size_MB": bytes_to_mb(global_dense_entries * FLOAT64_BYTES),
            "vs_global_dense_pct": 100.0,
        },
        {
            "structure": "Dense global upper triangle only (m(m-1)/2)",
            "scope": f"measured_dims (m={m})",
            "entries": global_sym_entries,
            "size_MB": bytes_to_mb(global_sym_entries * FLOAT64_BYTES),
            "vs_global_dense_pct": (global_sym_entries / global_dense_entries) * 100.0,
        },
        {
            "structure": f"Cluster-restricted dense matrices (actual K={K_MAIN})",
            "scope": f"measured_dims (m={m})",
            "entries": cluster_dense_entries,
            "size_MB": bytes_to_mb(cluster_dense_entries * FLOAT64_BYTES),
            "vs_global_dense_pct": (cluster_dense_entries / global_dense_entries) * 100.0,
        },
        {
            "structure": f"Cluster-restricted upper triangle (actual K={K_MAIN})",
            "scope": f"measured_dims (m={m})",
            "entries": cluster_sym_entries,
            "size_MB": bytes_to_mb(cluster_sym_entries * FLOAT64_BYTES),
            "vs_global_dense_pct": (cluster_sym_entries / global_dense_entries) * 100.0,
        },
        {
            "structure": f"Cluster-restricted dense matrices (balanced K={K_MAIN})",
            "scope": f"theoretical (m={m})",
            "entries": bal_dense_entries,
            "size_MB": bytes_to_mb(bal_dense_entries * FLOAT64_BYTES),
            "vs_global_dense_pct": (bal_dense_entries / global_dense_entries) * 100.0,
        },
        {
            "structure": f"Cluster-restricted dense matrices (extreme skew K={K_MAIN})",
            "scope": f"theoretical (m={m})",
            "entries": ext_dense_entries,
            "size_MB": bytes_to_mb(ext_dense_entries * FLOAT64_BYTES),
            "vs_global_dense_pct": (ext_dense_entries / global_dense_entries) * 100.0,
        },
        {
            "structure": "Clustering metadata (features + centroids + labels)",
            "scope": f"measured_dims (m={m}, K={K_MAIN})",
            "entries": m * D + K_MAIN * D + m,
            "size_MB": bytes_to_mb(clustering_meta_bytes),
            "vs_global_dense_pct": (clustering_meta_bytes / (global_dense_entries * FLOAT64_BYTES)) * 100.0,
        },
        {
            "structure": "Sparse user_ratings Python dict (train_full, approx)",
            "scope": f"measured_runtime_obj (m={m})",
            "entries": len(train_full),
            "size_MB": bytes_to_mb(sparse_bytes),
            "vs_global_dense_pct": (sparse_bytes / (global_dense_entries * FLOAT64_BYTES)) * 100.0,
        },
        {
            "structure": "Projection: Dense global matrix (m=30,000, float64)",
            "scope": "formula_scaling_10x",
            "entries": m_10x * m_10x,
            "size_MB": bytes_to_mb(global_10x_bytes),
            "vs_global_dense_pct": 100.0,
        },
        {
            "structure": f"Projection: Balanced clusters dense (m=30,000, K={K_MAIN})",
            "scope": "formula_scaling_10x",
            "entries": K_MAIN * ((m_10x // K_MAIN) ** 2),
            "size_MB": bytes_to_mb(cluster_bal_10x_bytes),
            "vs_global_dense_pct": (cluster_bal_10x_bytes / global_10x_bytes) * 100.0,
        },
    ]

    df_mem = pd.DataFrame(mem_rows)
    df_mem.to_csv(out / "s3_p3_memory_estimates.csv", index=False)

    print("===== Memory Estimates (Task 7, 64-bit Float) =====")
    print(df_mem.round(4).to_string(index=False))

    # --- Task 9: Effect of increasing K across {5, 10, 15, 20, 30, 50} ---
    assign_sub = pd.read_csv(out / "s3_assignments_train_sub.csv")
    km_sub = pd.read_csv(out / "s3_kmeans_train_sub.csv").rename(columns={"k": "K"})
    val_sub = pd.read_csv(out / "s3_all_K_k40_beta10_validation_summary.csv")

    merged = val_sub.merge(km_sub[["K", "wcss", "best_iterations"]], on="K", how="left")

    k_rows = []
    for row in merged.itertuples(index=False):
        k = int(row.K)
        sizes_k = assign_sub[f"cluster_k{k}"].value_counts().sort_index().tolist()

        c_k = sum(s * (s - 1) // 2 for s in sizes_k)
        c_bal_k = k * ((m // k) * (m // k - 1) // 2)
        dense_mb_k = bytes_to_mb(sum(s * s for s in sizes_k) * FLOAT64_BYTES)

        k_rows.append({
            "K": k,
            "min_size": min(sizes_k),
            "max_size": max(sizes_k),
            "size_std": float(pd.Series(sizes_k).std(ddof=1)),
            "best_iterations": int(row.best_iterations),
            "wcss": float(row.wcss),
            "silhouette": float(row.silhouette),
            "C_cluster": c_k,
            "pair_reduction_pct": (1.0 - c_k / c_global) * 100.0,
            "reduction_factor": c_global / c_k,
            "imbalance_vs_balanced": c_k / c_bal_k,
            "cluster_dense_MB": dense_mb_k,
            "query_comparisons": int(row.comparisons),
            "users_under_40": int(row.users_under_40),
            "search_s": float(row.search_s),
            "prediction_s": float(row.prediction_s),
            "online_s": float(row.search_s + row.prediction_s),
            "coverage_pct": float(row.coverage_pct),
            "MAE": float(row.MAE),
            "RMSE": float(row.RMSE),
        })

    df_k = pd.DataFrame(k_rows)
    df_k.to_csv(out / "s3_p3_k_tradeoff_summary.csv", index=False)

    print("\n===== Effect of Increasing K (Task 9, train_sub -> validation) =====")
    show_cols = [
        "K", "min_size", "max_size", "C_cluster", "pair_reduction_pct",
        "reduction_factor", "cluster_dense_MB", "online_s",
        "coverage_pct", "MAE", "RMSE", "users_under_40",
    ]
    print(df_k[show_cols].round(4).to_string(index=False))
    print("\nSaved: s3_p3_memory_estimates.csv, s3_p3_k_tradeoff_summary.csv")


if __name__ == "__main__":
    main()