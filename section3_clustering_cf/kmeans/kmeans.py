"""AIE425 - Section 3 Part 1: K-means on standardized training features.

Author: Jomana Farag
Student ID: 222100462

Purpose:
    Implement K-means clustering manually using standardized
    user features and multiple random initializations.
"""

import numpy as np
import pandas as pd

from utils.splitter import get_project_root
from .user_features import Z_COLUMNS


K_VALUES = (5, 10, 15, 20, 30, 50)

SEED = 425
STARTS = 10
MAX_ITER = 300


def assign(x, centers):
    """Assign each user to the nearest cluster centroid."""

    # Rows represent users and columns represent centroids
    distances = np.zeros((len(x), len(centers)))

    # Calculate squared Euclidean distances
    for j in range(x.shape[1]):

        distances += (
            x[:, j, None] - centers[:, j]
        ) ** 2

    # Squared distances preserve the nearest-centroid ordering
    return distances.argmin(axis=1)


def fit_once(x, centers):
    """Run one K-means initialization until convergence."""

    k = len(centers)

    previous = None

    for step in range(1, MAX_ITER + 1):

        # Assign each user to its nearest centroid
        labels = assign(x, centers)

        # Reject this initialization if a cluster is empty
        if np.any(
            np.bincount(labels, minlength=k) == 0
        ):
            return None

        # Check whether assignments have stabilized
        if (
            previous is not None
            and np.array_equal(labels, previous)
        ):

            # Calculate within-cluster sum of squares
            wcss = float(
                ((x - centers[labels]) ** 2).sum()
            )

            return labels, centers, wcss, step

        # Update each centroid using its assigned users
        centers = np.array([
            x[labels == c].mean(axis=0)
            for c in range(k)
        ])

        previous = labels

    # Reject runs that did not converge
    return None


def fit_kmeans(x, k):
    """Keep the lowest WCSS across successful random starts."""

    if not 1 <= k <= len(np.unique(x, axis=0)):
        raise ValueError(
            "K exceeds the number of distinct feature vectors."
        )

    # Reproducible random stream for each K
    rng = np.random.default_rng([SEED, k])

    best = None

    successes = 0

    # Allow additional attempts for unsuccessful initializations
    for attempt in range(1, 10 * STARTS + 1):

        # Randomly select K distinct user rows
        initial = x[
            rng.choice(
                len(x),
                size=k,
                replace=False
            )
        ]

        result = fit_once(x, initial)

        if result is None:
            continue

        successes += 1

        # Retain the solution with the lowest WCSS
        if best is None or result[2] < best[2]:
            best = result

        if successes == STARTS:
            return best, attempt

    raise RuntimeError(
        f"Too few converged starts for K={k}"
    )


def validate(x, labels, centers, wcss):
    """Recheck cluster membership, centroids and WCSS."""

    sizes = np.bincount(
        labels,
        minlength=len(centers)
    )

    # Every user must belong to one nonempty cluster
    if sizes.sum() != len(x) or sizes.min() == 0:
        raise ValueError("Invalid cluster sizes.")

    total = 0.0

    for c, center in enumerate(centers):

        members = x[labels == c]

        # Validate the centroid using assigned members
        np.testing.assert_allclose(
            members.mean(axis=0),
            center,
            atol=1e-10
        )

        # Independently calculate Euclidean distances
        own = np.linalg.norm(
            members - center,
            axis=1
        )

        # Ensure no other centroid is closer
        for other in centers:

            if np.any(
                own >
                np.linalg.norm(
                    members - other,
                    axis=1
                ) + 1e-10
            ):

                raise ValueError(
                    "A user has a closer centroid."
                )

        # Independently accumulate squared distances
        total += float(own @ own)

    # Verify the saved WCSS
    np.testing.assert_allclose(
        total,
        wcss,
        rtol=1e-10,
        atol=1e-10
    )

    return sizes


def main():

    folder = get_project_root() / "results"

    # Read previously validated training features
    users = pd.read_csv(
        folder / "s3_user_features_train_sub.csv"
    )

    # Preserve deterministic user ordering
    users = users.sort_values(
        "user_id"
    ).reset_index(drop=True)

    if (
        users["user_id"].isna().any()
        or not users["user_id"].is_unique
    ):
        raise ValueError(
            "Missing or duplicate user IDs."
        )

    # Only the three normalized features enter K-means
    x = users[Z_COLUMNS].to_numpy(dtype=float)

    # Validate the clustering input
    if not np.isfinite(x).all():
        raise ValueError(
            "Missing or infinite features."
        )

    np.testing.assert_allclose(
        x.mean(axis=0),
        0,
        atol=1e-10
    )

    np.testing.assert_allclose(
        x.std(axis=0),
        1,
        rtol=0,
        atol=1e-10
    )

    # Prepare output structures
    assignments = users[["user_id"]].copy()

    clusters = []

    summary = []

    print("===== K-Means Configuration =====")

    print("Input shape:", x.shape)
    print("Features:", Z_COLUMNS)
    print("K values:", K_VALUES)
    print("Random seed:", SEED)
    print("Successful starts per K:", STARTS)
    print("Maximum iterations:", MAX_ITER)

    print("\n===== K-Means Results =====")

    for k in K_VALUES:

        # Fit K-means using multiple initializations
        (
            labels,
            centers,
            wcss,
            steps
        ), attempts = fit_kmeans(x, k)

        # Validate the best solution
        sizes = validate(
            x,
            labels,
            centers,
            wcss
        )

        # Use cluster numbering starting from 1 in output files
        assignments[f"cluster_k{k}"] = labels + 1

        # Store each centroid and its cluster size
        for c, center in enumerate(centers):

            clusters.append([
                k,
                c + 1,
                sizes[c],
                *center
            ])

        # Store summary for this K
        summary.append([
            k,
            wcss,
            steps,
            SEED,
            STARTS,
            attempts
        ])

        print(f"\nK = {k}")

        print("WCSS:", round(wcss, 6))

        print("Best run iterations:", steps)

        print("Successful starts:", STARTS)

        print("Total attempts:", attempts)

        print("Retries:", attempts - STARTS)

        print("Number of clusters:", len(centers))

        print("Total assigned users:", sizes.sum())

        print("Smallest cluster:", sizes.min())

        print("Largest cluster:", sizes.max())

        print("Average cluster size:", round(sizes.mean(), 2))

        print("Cluster sizes:", sizes.tolist())

        print("Cluster validation: PASS")

    # Save cluster assignments for every K
    assignments.to_csv(
        folder / "s3_assignments_train_sub.csv",
        index=False
    )

    # Save all cluster centroids and cluster sizes
    pd.DataFrame(
        clusters,
        columns=[
            "k",
            "cluster",
            "size",
            *Z_COLUMNS
        ]
    ).to_csv(
        folder / "s3_centroids_train_sub.csv",
        index=False
    )

    # Save K-means experiment summary
    summary_df = pd.DataFrame(
        summary,
        columns=[
            "k",
            "wcss",
            "best_iterations",
            "seed",
            "starts",
            "attempts"
        ]
    )

    summary_df.to_csv(
        folder / "s3_kmeans_train_sub.csv",
        index=False
    )

    print("\n===== Final K-Means Summary =====")

    print(
        summary_df.round(6).to_string(index=False)
    )

    print("\nAll six configurations validated and saved.")


if __name__ == "__main__":
    main()