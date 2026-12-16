"""AIE425 - Intelligent Recommender Systems
Section 3 Part 2 - Tasks 1 to 5

Author: Jomana Farag
Student ID: 222100462

Calculate global top-10 neighbor preservation
under strict K-Means clustering.
"""

import json

import pandas as pd

from utils.splitter import get_project_root


def main():

    out = get_project_root() / "results"

    tag = "K10_k40_beta10_test"

    # Load the original target users.

    groups = json.loads(
        (out / "target_users.json").read_text(
            encoding="utf-8"
        )
    )

    targets = [
        p["user_id"]
        for group in groups.values()
        for p in group
    ]

    if (
        len(targets) != 30
        or len(set(targets)) != 30
    ):

        raise ValueError(
            "Expected 30 unique targets."
        )

    # Load the final cluster assignments.

    labels = pd.read_csv(
        out / "s3_assignments_train_full.csv"
    )

    cluster = labels.set_index(
        "user_id",
        verify_integrity=True
    )["cluster_k10"]

    # Load the saved final CF rankings.

    ranks = pd.read_csv(
        out / f"s3_compare_{tag}_neighbors.csv"
    )

    # Task 1: Extract global top-10 neighbors.

    top = ranks.loc[
        (ranks["method"] == "global")
        & ranks["rank"].between(1, 10)
    ].sort_values(
        ["user_id", "rank"]
    ).copy()

    if set(top.user_id) != set(targets):

        raise ValueError(
            "Target list mismatch."
        )

    if top.duplicated(
        ["user_id", "neighbor_id"]
    ).any():

        raise ValueError(
            "Repeated neighbor."
        )

    if (top.user_id == top.neighbor_id).any():

        raise ValueError(
            "Self-neighbor found."
        )

    # Verify ranking and similarity weights.

    for u, group in top.groupby("user_id"):

        if group["rank"].tolist() != list(range(1, 11)):

            raise ValueError(
                f"Invalid ranks for user {u}"
            )

        w = group["weight"]

        if (
            not w.gt(0).all()
            or not w.is_monotonic_decreasing
        ):

            raise ValueError(
                f"Invalid weights for user {u}"
            )

    # Task 2: Determine cluster membership.

    own = top.user_id.map(cluster)

    other = top.neighbor_id.map(cluster)

    if not (
        own.eq(top.target_cluster)
        & other.eq(top.neighbor_cluster)
    ).all():

        raise ValueError(
            "Cluster assignments do not match."
        )

    # Task 3: Calculate per-user NP@10.

    top["preserved"] = own.eq(other)

    users = top.groupby(
        "user_id",
        as_index=False
    ).agg(
        cluster=("target_cluster", "first"),
        kept=("preserved", "sum")
    )

    users["lost"] = 10 - users.kept

    users["np10_pct"] = 100 * users.kept / 10

    # Sort by preservation, then user ID for ties.

    users = users.sort_values(
        ["kept", "user_id"]
    )

    # Task 4: Calculate average preservation.

    average = users.np10_pct.mean()

    # Task 5: Identify the five lowest values.

    lowest = users.head(5)

    cutoff = lowest.kept.iloc[-1]

    tied = users.loc[
        users.kept == cutoff,
        "user_id"
    ].tolist()

    # Validate the calculated results.

    if len(top) != 300:

        raise ValueError(
            "Expected 300 global neighbor entries."
        )

    if len(users) != 30:

        raise ValueError(
            "Expected 30 target users."
        )

    if not users.kept.between(0, 10).all():

        raise ValueError(
            "Invalid preserved neighbor count."
        )

    if not users.np10_pct.between(0, 100).all():

        raise ValueError(
            "Invalid preservation percentage."
        )

    if users.kept.sum() + users.lost.sum() != 300:

        raise ValueError(
            "Preserved and lost totals do not match."
        )

    expected_average = (
        100 * users.kept.sum() / 300
    )

    if abs(average - expected_average) > 1e-10:

        raise ValueError(
            "Average preservation mismatch."
        )

    print("\n===== Input Summary =====")

    print("Training users:", len(cluster))
    print("Target users:", len(targets))
    print("Number of clusters:", cluster.nunique())
    print("Global neighbors per user:", 10)
    print("Global neighbor entries:", len(top))

    print("\n===== Per-User Neighbor Preservation =====")

    print(
        users.to_string(index=False)
    )

    print("\n===== Overall Preservation =====")

    print(
        "Preserved neighbors:",
        users.kept.sum()
    )

    print(
        "Lost neighbors:",
        users.lost.sum()
    )

    print(
        f"Mean NP@10: {average:.6f}%"
    )

    print(
        "Minimum NP@10:",
        users.np10_pct.min()
    )

    print(
        "Maximum NP@10:",
        users.np10_pct.max()
    )

    print(
        "Median NP@10:",
        users.np10_pct.median()
    )

    print(
        "Users with zero preservation:",
        (users.kept == 0).sum()
    )

    print(
        "Users with full preservation:",
        (users.kept == 10).sum()
    )

    print("\n===== Five Lowest Preservation Users =====")

    print(
        lowest.to_string(index=False)
    )

    print(
        "All users at the fifth-place score:",
        tied
    )

    print("\n===== Preservation Distribution =====")

    distribution = (
        users["np10_pct"]
        .value_counts()
        .sort_index()
    )

    print(distribution.to_string())

    print("\n===== Final Validation =====")

    print("Target user matching: PASS")
    print("Global top-10 ranking: PASS")
    print("Unique neighbors: PASS")
    print("Self-neighbor exclusion: PASS")
    print("Cluster membership: PASS")
    print("Preservation calculation: PASS")
    print("Average preservation: PASS")

    # Save detailed and per-user results.

    top.to_csv(
        out / f"s3_np10_{tag}_details.csv",
        index=False
    )

    users.to_csv(
        out / f"s3_np10_{tag}_users.csv",
        index=False
    )

    print("\n===== Saved Results =====")

    print(
        f"s3_np10_{tag}_details.csv"
    )

    print(
        f"s3_np10_{tag}_users.csv"
    )

    print("Neighbor preservation completed.")


if __name__ == "__main__":
    main()