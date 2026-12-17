"""AIE425 - Intelligent Recommender Systems
Section 3 Part 3 - File 4: Complexity & Trade-Off Plots

Author: Moamen Yehia
Student ID: 222101702

Purpose:
    Generate clean, labeled visualizations from the saved s3_p3 CSV files
    for inclusion in the written report (Section 9).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.splitter import get_project_root


def plot_theoretical_vs_runtime(out):
    df = pd.read_csv(out / "s3_p3_theoretical_vs_measured.csv")
    sub = df[df["method"].isin(["strict", "relaxed"])].copy()

    labels = ["Strict Clustering\n(K=10)", "Boundary-Relaxed\n(K=10, cap=5)"]
    x = np.arange(len(labels))
    w = 0.24

    fig, ax = plt.subplots(figsize=(9, 5.2))
    b1 = ax.bar(x - w, sub["query_comp_reduction_pct"], w, label="Query Pair Reduction (%)", color="#1f4e79")
    b2 = ax.bar(x, sub["measured_search_reduction_pct"], w, label="Measured Search Time Reduction (%)", color="#2e86c1")
    b3 = ax.bar(x + w, sub["measured_online_reduction_pct"], w, label="Measured Total Online Time Reduction (%)", color="#7fb3d5")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_title("Theoretical Comparison Reduction vs. Measured Runtime Reduction (vs. Global CF)")
    ax.set_ylabel("Reduction Relative to Global CF (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "s3_p3_plot_theoretical_vs_runtime.png", dpi=150)
    plt.close(fig)


def plot_memory_and_imbalance(out):
    imb = pd.read_csv(out / "s3_p3_cluster_imbalance_analysis.csv")
    mem = pd.read_csv(out / "s3_p3_memory_estimates.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    # Left: Cluster imbalance effect on pairwise comparisons (same K=10)
    names_imb = ["Balanced\nIdeal", "Actual\nK=10", "50% in\n1 Cluster", "Extreme\nWorst-Case"]
    vals_imb = imb["C_cluster"] / 1e6
    colors_imb = ["#2e86c1", "#1f4e79", "#5d6d7e", "#922b21"]
    bars1 = ax1.bar(names_imb, vals_imb, color=colors_imb)
    for bar, v in zip(bars1, vals_imb):
        ax1.annotate(
            f"{v:.2f}M",
            xy=(bar.get_x() + bar.get_width() / 2, v),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax1.set_title("Pairwise Comparisons by Cluster Balance (m=3,000, K=10)")
    ax1.set_ylabel("Unique User-User Pairs (Millions)")
    ax1.set_ylim(0, max(vals_imb) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Right: Dense similarity matrix memory (MB, float64)
    keep = [
        "Dense global user-sim matrix (m x m, float64)",
        "Cluster-restricted dense matrices (balanced K=10)",
        "Cluster-restricted dense matrices (actual K=10)",
        "Cluster-restricted dense matrices (extreme skew K=10)",
    ]
    mem_sub = mem.set_index("structure").loc[keep]
    names_mem = ["Global\n(3000x3000)", "Balanced\nK=10", "Actual\nK=10", "Extreme Skew\nK=10"]
    vals_mem = mem_sub["size_MB"].to_numpy()
    colors_mem = ["#1a5276", "#2e86c1", "#2874a6", "#922b21"]
    bars2 = ax2.bar(names_mem, vals_mem, color=colors_mem)
    for bar, v in zip(bars2, vals_mem):
        ax2.annotate(
            f"{v:.1f} MB",
            xy=(bar.get_x() + bar.get_width() / 2, v),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax2.set_title("Estimated Dense Similarity Matrix Memory (64-bit Float)")
    ax2.set_ylabel("Memory (MB)")
    ax2.set_ylim(0, max(vals_mem) * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out / "s3_p3_plot_memory_and_imbalance.png", dpi=150)
    plt.close(fig)


def plot_k_tradeoffs(out):
    df = pd.read_csv(out / "s3_p3_k_tradeoff_summary.csv")
    ks = df["K"].to_numpy()

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    # Panel 1: Pairwise comparison reduction (%)
    axes[0].plot(ks, df["pair_reduction_pct"], marker="o", color="#1f4e79", linewidth=2)
    axes[0].set_title("Pairwise Comparison Reduction vs. K")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Reduction vs. Global (%)")
    axes[0].set_xticks(ks)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Validation MAE & RMSE
    axes[1].plot(ks, df["MAE"], marker="o", color="#1f4e79", linewidth=2, label="MAE")
    axes[1].plot(ks, df["RMSE"], marker="s", color="#2e86c1", linewidth=2, label="RMSE")
    axes[1].set_title("Validation Error (MAE & RMSE) vs. K")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Rating Error")
    axes[1].set_xticks(ks)
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    # Panel 3: Validation Coverage (%)
    axes[2].plot(ks, df["coverage_pct"], marker="^", color="#117864", linewidth=2)
    axes[2].set_title("Validation Prediction Coverage vs. K")
    axes[2].set_xlabel("Number of Clusters (K)")
    axes[2].set_ylabel("Coverage (%)")
    axes[2].set_xticks(ks)
    axes[2].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out / "s3_p3_plot_k_tradeoffs.png", dpi=150)
    plt.close(fig)


def main():
    out = get_project_root() / "results"
    plot_theoretical_vs_runtime(out)
    plot_memory_and_imbalance(out)
    plot_k_tradeoffs(out)
    print("Saved plots:")
    print("  - results/s3_p3_plot_theoretical_vs_runtime.png")
    print("  - results/s3_p3_plot_memory_and_imbalance.png")
    print("  - results/s3_p3_plot_k_tradeoffs.png")


if __name__ == "__main__":
    main()