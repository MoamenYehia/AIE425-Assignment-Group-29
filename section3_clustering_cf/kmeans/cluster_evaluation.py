"""AIE425 - Section 3 Part 1, Task 4

Author: Jomana Farag
Student ID: 222100462

Purpose:
    Calculate exact Euclidean silhouette scores for all
    training users across the six K-means configurations.
"""

import numpy as np
import pandas as pd

from utils.splitter import get_project_root
from .user_features import Z_COLUMNS
from .kmeans import K_VALUES


def silhouette(x, labels):
    """Calculate one silhouette score per user.

    Cluster labels are numbered from 1 to K.
    """

    # Calculate the number of members in each cluster
    sizes = np.bincount(labels)

    # Default score is zero
    scores = np.zeros(len(x))

    for i, own in enumerate(labels):

        # Singleton clusters receive a score of zero
        if sizes[own] == 1:
            continue

        # Calculate Euclidean distances from user i
        # to every training user
        distances = np.sqrt(
            ((x - x[i]) ** 2).sum(axis=1)
        )

        # Sum distances separately for each cluster
        totals = np.bincount(
            labels,
            weights=distances
        )

        # Average distance to other users
        # in the same cluster
        a = totals[own] / (sizes[own] - 1)

        # Average distance to each cluster
        # Label zero is unused
        means = totals[1:] / sizes[1:]

        # Exclude the user's own cluster
        means[own - 1] = np.inf

        # Find the nearest other cluster
        b = means.min()

        # Calculate the silhouette coefficient
        if max(a, b) > 0:

            scores[i] = (
                (b - a) / max(a, b)
            )

    return scores


def main():

    folder = get_project_root() / "results"

    # Load standardized training features
    features = pd.read_csv(
        folder / "s3_user_features_train_sub.csv"
    )

    # Load previously validated cluster assignments
    assignments = pd.read_csv(
        folder / "s3_assignments_train_sub.csv"
    )

    # Load WCSS results
    summary = pd.read_csv(
        folder / "s3_kmeans_train_sub.csv"
    )

    # Align features and assignments by user ID
    data = features.merge(
        assignments,
        on="user_id",
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if (
        data["user_id"].isna().any()
        or not data["_merge"].eq("both").all()
    ):

        raise ValueError(
            "Feature and assignment user IDs do not match."
        )

    # Use only the three standardized features
    x = data[Z_COLUMNS].to_numpy(dtype=float)

    if not np.isfinite(x).all():

        raise ValueError(
            "Invalid standardized features."
        )

    summary = summary.sort_values(
        "k"
    ).reset_index(drop=True)

    if summary["k"].tolist() != list(K_VALUES):

        raise ValueError(
            "Unexpected K values in the saved summary."
        )

    print("===== Input Validation =====")

    print("Training users:", len(data))

    print("Feature matrix shape:", x.shape)

    print("K values:", K_VALUES)

    print("Features:", Z_COLUMNS)

    print("Input validation: PASS")

    # Mathematical verification using a small example
    # Cluster 1 contains 0 and 1
    # Cluster 2 contains 9 and 10

    toy = np.array([
        [0.0],
        [1.0],
        [9.0],
        [10.0]
    ])

    toy_labels = np.array([1, 1, 2, 2])

    expected = [
        17 / 19,
        15 / 17,
        15 / 17,
        17 / 19
    ]

    np.testing.assert_allclose(
        silhouette(toy, toy_labels),
        expected
    )

    print("Mathematical example validation: PASS")

    # Prepare output structures
    details = data[["user_id"]].copy()

    rows = []

    print("\n===== Silhouette Evaluation =====")

    for k in K_VALUES:

        column = data[f"cluster_k{k}"]

        # Verify the expected cluster identifiers
        if set(column) != set(range(1, k + 1)):

            raise ValueError(
                f"Invalid labels for K={k}"
            )

        labels = column.to_numpy(dtype=int)

        # Calculate the exact silhouette scores
        scores = silhouette(x, labels)

        # Verify numerical validity and theoretical range
        if (
            not np.isfinite(scores).all()
            or (np.abs(scores) > 1).any()
        ):

            raise ValueError(
                f"Invalid silhouettes for K={k}"
            )

        # Save individual user scores
        details[f"silhouette_k{k}"] = scores

        # Calculate descriptive statistics
        mean_score = scores.mean()

        minimum_score = scores.min()

        maximum_score = scores.max()

        negative_users = int(
            (scores < 0).sum()
        )

        rows.append([
            k,
            mean_score,
            minimum_score,
            maximum_score,
            negative_users
        ])

        print(f"\nK = {k}")

        print(
            "Users evaluated:",
            len(scores)
        )

        print(
            "Mean silhouette:",
            round(mean_score, 6)
        )

        print(
            "Minimum silhouette:",
            round(minimum_score, 6)
        )

        print(
            "Maximum silhouette:",
            round(maximum_score, 6)
        )

        print(
            "Negative silhouette users:",
            negative_users
        )

        print(
            "Negative silhouette percentage:",
            round(
                100 * negative_users / len(scores),
                4
            )
        )

        print(
            "Positive silhouette users:",
            int((scores > 0).sum())
        )

        print(
            "Zero silhouette users:",
            int((scores == 0).sum())
        )

        print("Silhouette validation: PASS")

    # Build the evaluation summary
    metrics = pd.DataFrame(
        rows,
        columns=[
            "k",
            "silhouette",
            "min_score",
            "max_score",
            "negative_users"
        ]
    )

    # Combine WCSS and silhouette results
    table = summary[
        ["k", "wcss"]
    ].merge(
        metrics,
        on="k",
        validate="one_to_one"
    )

    print("\n===== Final Cluster Evaluation =====")

    print(
        table.round(6).to_string(index=False)
    )

    # Save individual silhouette coefficients
    details.to_csv(
        folder / "s3_user_silhouettes_train_sub.csv",
        index=False
    )

    # Save the combined evaluation metrics
    table.to_csv(
        folder / "s3_cluster_evaluation_train_sub.csv",
        index=False
    )

    print("\n===== Final Validation =====")

    print(
        "Configurations evaluated:",
        len(K_VALUES)
    )

    print(
        "Scores calculated:",
        len(data) * len(K_VALUES)
    )

    print("Silhouette checks: PASS")

    print("Results saved successfully.")


if __name__ == "__main__":
    main()
    