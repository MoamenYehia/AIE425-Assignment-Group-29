"""
AIE425 - Intelligent Recommender Systems
Section 3 - Part 1 - Task 7
Cluster Characterization

Author: Jomana Farag
Student ID: 222100462

Purpose:
    Characterize the selected K-Means clusters
    according to user rating behavior and activity.

    Use training subset observations only.
    Interpret features in their original units.
"""

import numpy as np
import pandas as pd

from utils.splitter import get_project_root


# ============================================================
# 1. Configuration
# ============================================================

K = 10

LABEL = f"cluster_k{K}"

FEATURES = [
    "mean_rating",
    "rating_count",
    "std_rating"
]


# ============================================================
# 2. Cluster characterization
# ============================================================

def characterize(features, assignments):

    # Match users using their IDs
    users = features[
        ["user_id"] + FEATURES
    ].merge(
        assignments[["user_id", LABEL]],
        on="user_id",
        how="outer",
        validate="one_to_one"
    ).rename(
        columns={LABEL: "cluster"}
    )

    # ========================================================
    # 3. Input validation
    # ========================================================

    if users.isna().any().any():
        raise ValueError(
            "Missing values or unmatched user IDs."
        )

    if not np.isfinite(users[FEATURES]).all().all():
        raise ValueError(
            "Non-finite user features."
        )

    if set(users["cluster"]) != set(range(1, K + 1)):
        raise ValueError(
            "Expected cluster IDs from 1 to 10."
        )

    if not users["mean_rating"].between(1, 5).all():
        raise ValueError(
            "Mean rating outside the 1-5 scale."
        )

    if (
        (users["rating_count"] <= 0).any()
        or (users["std_rating"] < 0).any()
    ):
        raise ValueError(
            "Invalid activity or rating spread."
        )

    # ========================================================
    # 4. Calculate cluster statistics
    # ========================================================

    groups = users.groupby(
        "cluster",
        sort=True
    )

    profile = groups.agg(

        # Number of users in each cluster
        users=("user_id", "size"),

        # Average of individual user mean ratings
        avg_rating=("mean_rating", "mean"),

        # Average number of ratings per user
        avg_count=("rating_count", "mean"),

        # Average of individual rating standard deviations
        avg_user_sd=("std_rating", "mean"),

        # Total number of observed ratings
        total_ratings=("rating_count", "sum")
    )

    # Percentage of all training users
    profile.insert(
        1,
        "user_pct",
        100 * profile["users"] / len(users)
    )

    # ========================================================
    # 5. Behavioral classification
    # ========================================================

    # Compare each cluster mean against the first and
    # third quartiles of individual training users.

    rules = [

        (
            "mean_rating",
            "avg_rating",
            "style",
            "Stricter",
            "More generous"
        ),

        (
            "rating_count",
            "avg_count",
            "activity",
            "Lower",
            "Higher"
        ),

        (
            "std_rating",
            "avg_user_sd",
            "spread",
            "Narrower",
            "Wider"
        )
    ]

    for feature, metric, label, low, high in rules:

        # Calculate training population quartiles
        q1, q3 = users[feature].quantile(
            [0.25, 0.75]
        )

        # Assign descriptive labels
        profile[label] = np.select(

            [
                profile[metric] < q1,
                profile[metric] > q3
            ],

            [
                low,
                high
            ],

            default="Typical"
        )

    # ========================================================
    # 6. Validate cluster statistics
    # ========================================================

    # Every user must be counted exactly once
    if profile["users"].sum() != len(users):

        raise ValueError(
            "User total mismatch."
        )

    # All observed ratings must be preserved
    if (
        profile["total_ratings"].sum()
        != users["rating_count"].sum()
    ):

        raise ValueError(
            "Rating total mismatch."
        )

    # Cluster percentages must sum to 100
    np.testing.assert_allclose(
        profile["user_pct"].sum(),
        100
    )

    # Reconstruct global feature means using
    # cluster means weighted by cluster size
    for feature, metric, *_ in rules:

        weighted = np.average(
            profile[metric],
            weights=profile["users"]
        )

        np.testing.assert_allclose(
            weighted,
            users[feature].mean()
        )

    return profile


# ============================================================
# 7. Main execution
# ============================================================

def main():

    project_root = get_project_root()

    folder = project_root / "results"

    # Load training user features
    features = pd.read_csv(
        folder / "s3_user_features_train_sub.csv"
    )

    # Load previously calculated cluster assignments
    assignments = pd.read_csv(
        folder / "s3_assignments_train_sub.csv"
    )

    print("\n===== Input Summary =====")

    print("Selected K:", K)

    print("Feature rows:", len(features))

    print("Assignment rows:", len(assignments))

    # Generate profiles
    profile = characterize(
        features,
        assignments
    )

    # ========================================================
    # 8. Display training user benchmarks
    # ========================================================

    print("\n===== Training User Benchmarks =====")

    print(
        features[FEATURES]
        .describe()
        .loc[["mean", "25%", "75%"]]
        .round(4)
        .to_string()
    )

    # ========================================================
    # 9. Display numerical cluster statistics
    # ========================================================

    print("\n===== Cluster Statistics =====")

    print(
        profile.iloc[:, :6]
        .round(4)
        .to_string()
    )

    # ========================================================
    # 10. Display behavioral descriptions
    # ========================================================

    print("\n===== Cluster Descriptions =====")

    print(
        profile[
            [
                "style",
                "activity",
                "spread"
            ]
        ].to_string()
    )

    # ========================================================
    # 11. Identify important clusters
    # ========================================================

    print("\n===== Important Clusters =====")

    print(
        "Largest cluster:",
        profile["users"].idxmax()
    )

    print(
        "Smallest cluster:",
        profile["users"].idxmin()
    )

    print(
        "Highest average rating:",
        profile["avg_rating"].idxmax()
    )

    print(
        "Lowest average rating:",
        profile["avg_rating"].idxmin()
    )

    print(
        "Most active cluster:",
        profile["avg_count"].idxmax()
    )

    print(
        "Least active cluster:",
        profile["avg_count"].idxmin()
    )

    print(
        "Highest rating variability:",
        profile["avg_user_sd"].idxmax()
    )

    print(
        "Lowest rating variability:",
        profile["avg_user_sd"].idxmin()
    )

    # ========================================================
    # 12. Final validation
    # ========================================================

    print("\n===== Final Validation =====")

    print(
        "Number of clusters:",
        len(profile)
    )

    print(
        "Total users:",
        profile["users"].sum()
    )

    print(
        "Total ratings:",
        profile["total_ratings"].sum()
    )

    print(
        "Total user percentage:",
        round(profile["user_pct"].sum(), 6)
    )

    print(
        "Minimum cluster size:",
        profile["users"].min()
    )

    print(
        "Maximum cluster size:",
        profile["users"].max()
    )

    print("User matching: PASS")
    print("Rating count preservation: PASS")
    print("Percentage validation: PASS")
    print("Weighted mean validation: PASS")
    print("Cluster characterization: PASS")

    # ========================================================
    # 13. Save results
    # ========================================================

    output = (
        folder / f"s3_cluster_profiles_k{K}_train_sub.csv"
    )

    profile.to_csv(
        output,
        index=True
    )

    print("\n===== Saved Results =====")

    print("Saved:", output.name)

    print("Results saved successfully.")


if __name__ == "__main__":
    main()