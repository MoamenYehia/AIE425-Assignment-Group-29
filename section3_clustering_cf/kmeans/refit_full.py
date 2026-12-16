"""Section 3 Part 1 - Refit the selected K on full training data.
Jomana Farag | 222100462
"""

import json
from time import perf_counter

import pandas as pd

from utils.splitter import get_project_root
from . import user_features, kmeans
from .cluster_characterization import K, characterize


def main():
    root = get_project_root()
    out = root / "results"
    out.mkdir(exist_ok=True)

    train = pd.read_csv(
        root / "dataset" / "train_full.csv",
        usecols=["user_id", "book_id", "rating"]
    )

    start = perf_counter()

    users, scaling = user_features.standardize(
        user_features.extract_features(train)
    )

    feature_time = perf_counter() - start

    user_features.validate(train, users)

    x = users[user_features.Z_COLUMNS].to_numpy(
        dtype=float
    )

    start = perf_counter()

    best, attempts = kmeans.fit_kmeans(x, K)

    fit_time = perf_counter() - start

    labels, centers, wcss, steps = best

    sizes = kmeans.validate(
        x, labels, centers, wcss
    )

    assignments = users[["user_id"]].copy()

    assignments[f"cluster_k{K}"] = labels + 1

    profile = characterize(users, assignments)

    centroids = pd.DataFrame(
        centers,
        columns=user_features.Z_COLUMNS
    )

    centroids.insert(0, "size", sizes)
    centroids.insert(0, "cluster", range(1, K + 1))
    centroids.insert(0, "k", K)

    if profile["total_ratings"].sum() != len(train):
        raise ValueError("Rating count mismatch.")

    users.to_csv(
        out / "s3_user_features_train_full.csv",
        index=False
    )

    assignments.to_csv(
        out / "s3_assignments_train_full.csv",
        index=False
    )

    centroids.to_csv(
        out / "s3_centroids_train_full.csv",
        index=False
    )

    profile.to_csv(
        out / f"s3_cluster_profiles_k{K}_train_full.csv"
    )

    with (
        out / "s3_scaling_train_full.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(
            scaling,
            f,
            indent=4,
            allow_nan=False
        )

    print("Full training ratings:", len(train))
    print("Training users:", len(users))
    print("K:", K)
    print("Cluster sizes:", sizes.tolist())
    print("WCSS:", round(wcss, 6))
    print("Attempts:", attempts)
    print("Best run iterations:", steps)

    print(
        "Feature extraction and scaling (s):",
        round(feature_time, 4)
    )

    print(
        "K-means fitting (s):",
        round(fit_time, 4)
    )

    print("Full training refit checks: PASS")


if __name__ == "__main__":
    main()