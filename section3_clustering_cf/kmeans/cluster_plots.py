"""
AIE425 - Intelligent Recommender Systems
Section 3 - Part 1 - Task 5
K-Means Clustering Evaluation Plots

Author: Jomana Farag
Student ID: 222100462

Purpose:
    Generate the elbow and silhouette curves
    using the training subset results.

    Validate the saved evaluation statistics
    before generating the figures.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.splitter import get_project_root
from .kmeans import K_VALUES


# ============================================================
# 1. Validate previously calculated results
# ============================================================

def check_results(table, scores, runs):

    if table["k"].tolist() != list(K_VALUES):
        raise ValueError("Unexpected or missing K values.")

    if scores["user_id"].isna().any():
        raise ValueError("Missing user IDs.")

    if not scores["user_id"].is_unique:
        raise ValueError("Duplicate user IDs.")

    if len(scores) != 3000:
        raise ValueError("Expected 3000 training users.")

    # Check that both files contain the same K values
    np.testing.assert_array_equal(
        table["k"],
        runs["k"]
    )

    # Compare WCSS against the original K-Means results
    np.testing.assert_allclose(
        table["wcss"],
        runs["wcss"],
        rtol=0,
        atol=1e-8
    )

    # Recalculate summary statistics from individual scores
    for row in table.itertuples(index=False):

        values = scores[f"silhouette_k{row.k}"]

        # Every silhouette must be between -1 and 1
        if not values.between(-1, 1).all():
            raise ValueError(
                f"Invalid silhouette scores for K={row.k}"
            )

        # Verify mean, minimum and maximum
        np.testing.assert_allclose(
            [
                values.mean(),
                values.min(),
                values.max()
            ],
            [
                row.silhouette,
                row.min_score,
                row.max_score
            ],
            rtol=0,
            atol=1e-10
        )

        # Verify number of negative silhouette scores
        if (values < 0).sum() != row.negative_users:
            raise ValueError(
                f"Negative score count mismatch for K={row.k}"
            )

        print(f"K = {row.k}: PASS")


# ============================================================
# 2. Generate evaluation plots
# ============================================================

def plot_metric(
    k,
    y,
    title,
    ylabel,
    path,
    count,
    highlight=False
):

    fig, ax = plt.subplots(figsize=(9, 5.4))

    color = "#146B68" if highlight else "#175A99"

    # Plot the metric against the actual K values
    ax.plot(
        k,
        y,
        color=color,
        marker="o",
        linewidth=2.3,
        markersize=7
    )

    # Axis labels
    ax.set_xticks(k)

    ax.set_xlabel(
        "Number of clusters (K)",
        fontsize=11
    )

    ax.set_ylabel(
        ylabel,
        fontsize=11
    )

    ax.set_title(
        title,
        fontsize=16,
        weight="bold",
        pad=16
    )

    # Improve readability
    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.spines[["top", "right"]].set_visible(False)

    ax.margins(
        x=0.08,
        y=0.22
    )

    # Highlight the highest silhouette score
    if highlight:

        best = y.argmax()

        ax.scatter(
            k[best],
            y[best],
            s=110,
            color="#C05412",
            zorder=3
        )

    else:

        # WCSS cannot be negative
        ax.set_ylim(bottom=0)

    # Display numerical values beside each point
    for i, (x, value) in enumerate(zip(k, y)):

        if highlight:

            label = f"{value:.4f}"

            if i in (2, 4, 5):
                offset = (0, -18)

            elif i == 1:
                offset = (15, 10)

            else:
                offset = (0, 11)

        else:

            label = f"{value:,.1f}"

            if i in (1, 2, 3):
                offset = (15, 11)

            else:
                offset = (0, 11)

        ax.annotate(
            label,
            (x, value),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            fontsize=10,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.85,
                pad=1
            )
        )

    # Dataset information
    fig.text(
        0.5,
        0.025,
        f"Goodbooks-10k training subset  |  {count:,} users",
        ha="center",
        color="#475569"
    )

    fig.tight_layout(
        rect=[0, 0.065, 1, 1]
    )

    # Save a high-resolution figure
    fig.savefig(
        path,
        dpi=300,
        facecolor="white"
    )

    plt.close(fig)

    print(f"Saved: {path.name}")


# ============================================================
# 3. Main execution
# ============================================================

def main():

    project_root = get_project_root()

    results_dir = project_root / "results"

    # Load previously calculated results
    table = pd.read_csv(
        results_dir / "s3_cluster_evaluation_train_sub.csv"
    ).sort_values("k")

    scores = pd.read_csv(
        results_dir / "s3_user_silhouettes_train_sub.csv"
    )

    runs = pd.read_csv(
        results_dir / "s3_kmeans_train_sub.csv"
    ).sort_values("k")

    print("\n===== Input Validation =====")

    print("Users:", len(scores))

    print("Configurations:", len(table))

    print("K values:", table["k"].tolist())

    # Validate the saved results
    check_results(table, scores, runs)

    print(
        "Silhouette scores checked:",
        len(scores) * len(table)
    )

    print("Saved result consistency: PASS")

    # Extract plotting values
    k = table["k"].to_numpy()

    wcss = table["wcss"].to_numpy()

    silhouette = table["silhouette"].to_numpy()

    # ========================================================
    # 4. Elbow curve
    # ========================================================

    print("\n===== Generating Elbow Curve =====")

    plot_metric(
        k=k,
        y=wcss,
        title="K-Means Elbow Curve",
        ylabel="Within-Cluster Sum of Squares (WCSS)",
        path=results_dir / "s3_elbow_train_sub.png",
        count=len(scores)
    )

    # ========================================================
    # 5. Silhouette curve
    # ========================================================

    print("\n===== Generating Silhouette Curve =====")

    plot_metric(
        k=k,
        y=silhouette,
        title="Mean Silhouette Score by Cluster Count",
        ylabel="Mean Silhouette Score",
        path=results_dir / "s3_silhouette_train_sub.png",
        count=len(scores),
        highlight=True
    )

    # ========================================================
    # 6. Examine marginal WCSS improvement
    # ========================================================

    table["wcss_drop_per_added_cluster"] = (
        -table["wcss"].diff() / table["k"].diff()
    )

    print("\n===== Evaluation Summary =====")

    print(
        table[
            [
                "k",
                "wcss",
                "silhouette",
                "wcss_drop_per_added_cluster"
            ]
        ].round(6).to_string(
            index=False,
            na_rep="-"
        )
    )

    # ========================================================
    # 7. Identify highest silhouette score
    # ========================================================

    best_index = silhouette.argmax()

    print("\n===== Silhouette Analysis =====")

    print(
        "Highest mean silhouette at K =",
        k[best_index]
    )

    print(
        "Highest mean silhouette score:",
        round(float(silhouette[best_index]), 6)
    )

    print(
        "WCSS decreases across tested K values:",
        bool(np.all(np.diff(wcss) < 0))
    )

    # ========================================================
    # 8. Verify generated files
    # ========================================================

    output_files = [
        results_dir / "s3_elbow_train_sub.png",
        results_dir / "s3_silhouette_train_sub.png"
    ]

    print("\n===== Output Validation =====")

    for output_file in output_files:

        if not output_file.exists():
            raise FileNotFoundError(output_file)

        if output_file.stat().st_size == 0:
            raise ValueError(
                f"Empty output file: {output_file.name}"
            )

        print(f"{output_file.name}: PASS")

    print("\n===== Final Validation =====")

    print("Input consistency: PASS")
    print("Elbow plot generated: PASS")
    print("Silhouette plot generated: PASS")
    print("Both plots saved successfully.")


if __name__ == "__main__":
    main()