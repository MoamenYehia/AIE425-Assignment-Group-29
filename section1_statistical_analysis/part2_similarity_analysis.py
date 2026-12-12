"""
Author: Jomana Farag
Student ID: 222100462
Course: AIE425 - Intelligent Recommender Systems
Module: section1_statistical_analysis/part2_similarity_analysis.py
Purpose: Examines the relationship between co-rating overlap
         and raw cosine similarity using statistical analysis
         and visualization.
"""

import json

import pandas as pd
import matplotlib.pyplot as plt

from utils.splitter import get_project_root


def classify_overlap(common_count, low_limit, high_limit):
    """Classify a user pair according to its co-rating count."""

    if common_count == 0:
        return "No overlap"

    if common_count <= low_limit:
        return "Low overlap"

    if common_count >= high_limit:
        return "High overlap"

    return "Medium overlap"


def calculate_group_statistics(valid_pairs):
    """Summarize similarity values for each overlap category."""

    statistics = valid_pairs.groupby("overlap_group").agg(
        number_of_pairs=("common_count", "size"),
        minimum_overlap=("common_count", "min"),
        maximum_overlap=("common_count", "max"),
        mean_overlap=("common_count", "mean"),
        mean_cosine=("raw_cosine", "mean"),
        median_cosine=("raw_cosine", "median"),
        std_cosine=("raw_cosine", "std"),
        minimum_cosine=("raw_cosine", "min"),
        maximum_cosine=("raw_cosine", "max"),
        mean_jaccard=("jaccard", "mean"),
        median_jaccard=("jaccard", "median")
    )

    group_order = [
        "Low overlap",
        "Medium overlap",
        "High overlap"
    ]

    statistics = statistics.reindex(group_order)

    return statistics


def calculate_overlap_statistics(valid_pairs):
    """Calculate cosine statistics for each co-rating count."""

    statistics = valid_pairs.groupby("common_count").agg(
        number_of_pairs=("raw_cosine", "size"),
        mean_cosine=("raw_cosine", "mean"),
        median_cosine=("raw_cosine", "median"),
        minimum_cosine=("raw_cosine", "min"),
        maximum_cosine=("raw_cosine", "max"),
        mean_jaccard=("jaccard", "mean")
    )

    return statistics


def plot_cosine_vs_overlap(
    valid_pairs,
    low_limit,
    high_limit,
    results_dir
):
    """Plot raw cosine similarity against the number of common books."""

    colors = {
        "Low overlap": "#D97706",
        "Medium overlap": "#64748B",
        "High overlap": "#1764AB"
    }

    labels = {
        "Low overlap": f"Low overlap (1–{low_limit})",
        "Medium overlap": (
            f"Medium overlap ({low_limit + 1}–{high_limit - 1})"
        ),
        "High overlap": f"High overlap ({high_limit} or more)"
    }

    fig, ax = plt.subplots(figsize=(11, 6.5))

    total_plotted = 0

    for group in colors:

        group_data = valid_pairs[
            valid_pairs["overlap_group"] == group
        ]

        ax.scatter(
            group_data["common_count"],
            group_data["raw_cosine"],
            color=colors[group],
            s=12,
            alpha=0.25,
            edgecolors="none",
            label=labels[group]
        )

        total_plotted += len(group_data)

    # Mark the boundaries between overlap categories
    ax.axvline(
        x=low_limit + 0.5,
        color="#555555",
        linestyle="--",
        linewidth=1,
        alpha=0.6
    )

    ax.axvline(
        x=high_limit - 0.5,
        color="#555555",
        linestyle="--",
        linewidth=1,
        alpha=0.6
    )

    ax.set_title(
        "Raw Cosine Similarity vs. Co-Rating Overlap",
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel(
        "Number of Co-Rated Books",
        fontsize=12
    )

    ax.set_ylabel(
        "Raw Cosine Similarity",
        fontsize=12
    )

    max_overlap = int(valid_pairs["common_count"].max())

    ax.set_xlim(0, max_overlap + 1)

    ax.set_xticks(
        range(0, max_overlap + 1, 5)
    )

    ax.set_ylim(0, 1.03)

    ax.grid(
        True,
        linestyle="--",
        linewidth=0.5,
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend = ax.legend(
        loc="lower right",
        fontsize=10,
        frameon=True,
        markerscale=2
    )

    for handle in legend.legend_handles:
        handle.set_alpha(1)

    fig.text(
        0.5,
        0.015,
        f"Goodbooks-10k training subset | "
        f"{len(valid_pairs):,} comparisons with defined cosine similarity",
        ha="center",
        fontsize=9,
        color="#555555"
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])

    assert total_plotted == len(valid_pairs)

    output_path = results_dir / "s1_cosine_vs_overlap.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    return total_plotted


def main():

    root = get_project_root()
    results_dir = root / "results"

    # Load previously calculated similarity results
    df = pd.read_csv(
        results_dir / "s1_corating_statistics.csv"
    )

    # Load the saved selection thresholds
    with open(
        results_dir / "s1_corating_findings.json",
        "r",
        encoding="utf-8"
    ) as file:
        findings = json.load(file)

    low_limit = int(findings["overlap_q1"])
    high_limit = int(findings["overlap_q3"])

    print("===== Input Data Summary =====")

    print("Total comparisons:", len(df))
    print("Low overlap threshold:", low_limit)
    print("High overlap threshold:", high_limit)

    # Validate the input data
    assert len(df) == findings["total_comparisons"]

    assert df["raw_cosine"].isna().sum() == (
        findings["undefined_cosines"]
    )

    assert (
        df["raw_cosine"].isna()
        == (df["common_count"] == 0)
    ).all()

    assert low_limit < high_limit

    # Assign overlap categories
    df["overlap_group"] = df["common_count"].apply(
        lambda count: classify_overlap(
            count,
            low_limit,
            high_limit
        )
    )

    # Exclude undefined cosine similarities from the plot
    valid_pairs = df.dropna(
        subset=["raw_cosine"]
    ).copy()

    excluded_pairs = len(df) - len(valid_pairs)

    print("\n===== Visualization Data =====")

    print("Valid comparisons:", len(valid_pairs))
    print("Excluded comparisons:", excluded_pairs)

    print("\n===== Overlap Categories =====")

    group_counts = valid_pairs[
        "overlap_group"
    ].value_counts()

    print(group_counts.to_string())

    # Validate overlap classifications
    low = valid_pairs[
        valid_pairs["overlap_group"] == "Low overlap"
    ]

    medium = valid_pairs[
        valid_pairs["overlap_group"] == "Medium overlap"
    ]

    high = valid_pairs[
        valid_pairs["overlap_group"] == "High overlap"
    ]

    assert low["common_count"].between(
        1, low_limit
    ).all()

    assert (
        (medium["common_count"] > low_limit)
        & (medium["common_count"] < high_limit)
    ).all()

    assert (
        high["common_count"] >= high_limit
    ).all()

    assert len(low) + len(medium) + len(high) == len(valid_pairs)

    assert len(valid_pairs) == findings["valid_cosines"]

    assert excluded_pairs == findings["zero_overlap"]

    print("\nOverlap classification validation: PASS")

    # Calculate statistics for the three categories
    group_statistics = calculate_group_statistics(
        valid_pairs
    )

    print("\n===== Group Statistics =====")

    print(
        group_statistics.round(6).to_string()
    )

    group_statistics.to_csv(
        results_dir / "s1_overlap_group_statistics.csv"
    )

    # Calculate statistics for each individual overlap count
    overlap_statistics = calculate_overlap_statistics(
        valid_pairs
    )

    print("\n===== Statistics by Common Book Count =====")

    print(
        overlap_statistics.round(6).to_string()
    )

    overlap_statistics.to_csv(
        results_dir / "s1_cosine_by_overlap.csv"
    )

    # Generate the required scatter plot
    total_plotted = plot_cosine_vs_overlap(
        valid_pairs,
        low_limit,
        high_limit,
        results_dir
    )

    print("\n===== Scatter Plot Validation =====")

    print("Total plotted comparisons:", total_plotted)
    print("Excluded undefined comparisons:", excluded_pairs)

    assert total_plotted == len(valid_pairs)

    plot_path = results_dir / "s1_cosine_vs_overlap.png"

    assert plot_path.exists()
    assert plot_path.stat().st_size > 0

    print("Scatter plot validation: PASS")
    print("Results saved successfully.")


if __name__ == "__main__":
    main()