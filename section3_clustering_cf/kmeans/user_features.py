"""Section 3 Part 1 - User features and Z-score normalization.

Author: Jomana Farag
Student ID: 222100462
Course: AIE425 - Intelligent Recommender Systems
"""

import json
from math import fsum, log1p, sqrt

import numpy as np
import pandas as pd

from utils.splitter import get_project_root


FEATURES = [
    "mean_rating",
    "log_activity",
    "std_rating"
]

Z_COLUMNS = ["z_" + name for name in FEATURES]


def extract_features(ratings):
    """Use observed training ratings only, one row per user."""

    if ratings.empty or ratings.isna().any().any():
        raise ValueError(
            "Empty training data or missing values."
        )

    if ratings.duplicated(["user_id", "book_id"]).any():
        raise ValueError("Duplicate user-book rating.")

    if not ratings["rating"].between(1, 5).all():
        raise ValueError("Rating outside the range 1 to 5.")

    rows = []

    for user, group in ratings.groupby("user_id", sort=True):

        values = group["rating"].tolist()

        # Number of observed training ratings
        n = len(values)

        # Feature 1: Mean rating
        mean = fsum(values) / n

        # Feature 2: Logarithmic activity
        activity = log1p(n)

        # Feature 3: Sample standard deviation
        squared = fsum(
            (r - mean) ** 2 for r in values
        )

        # Match Section 1's single-rating fallback
        spread = sqrt(squared / (n - 1)) if n > 1 else 0.0

        rows.append([
            user,
            n,
            mean,
            activity,
            spread
        ])

    return pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "rating_count"
        ] + FEATURES
    )


def standardize(users):
    """Standardize each feature across training users."""

    result = users.copy()

    params = {}

    for name in FEATURES:

        values = users[name].tolist()

        n = len(values)

        # Calculate feature mean
        center = fsum(values) / n

        # Calculate population standard deviation
        scale = sqrt(
            fsum(
                (x - center) ** 2 for x in values
            ) / n
        )

        if scale == 0:
            raise ValueError(
                f"Constant feature across users: {name}"
            )

        # Apply Z-score normalization
        result["z_" + name] = (
            users[name] - center
        ) / scale

        # Preserve normalization parameters
        params[name] = {
            "mean": center,
            "population_std": scale
        }

    return result, params


def validate(ratings, users):
    """Independently verify raw and standardized features."""

    # Reference values for validation only
    grouped = ratings.groupby(
        "user_id",
        sort=True
    )["rating"]

    counts = grouped.size()

    # Independent calculations using supporting libraries
    reference = np.column_stack([
        grouped.mean(),
        np.log1p(counts),
        grouped.std(ddof=1).fillna(0.0)
    ])

    # Independently calculate expected Z-scores
    expected_z = (
        reference - reference.mean(axis=0)
    ) / reference.std(axis=0)

    z = users[Z_COLUMNS].to_numpy()

    # Validate user identities
    np.testing.assert_array_equal(
        users["user_id"],
        counts.index
    )

    # Validate rating counts
    np.testing.assert_array_equal(
        users["rating_count"],
        counts
    )

    # Validate all three manually calculated features
    np.testing.assert_allclose(
        users[FEATURES],
        reference,
        rtol=0,
        atol=1e-10
    )

    # Validate every standardized feature
    np.testing.assert_allclose(
        z,
        expected_z,
        rtol=0,
        atol=1e-10
    )

    # Standardized features must have zero mean
    np.testing.assert_allclose(
        z.mean(axis=0),
        0,
        atol=1e-10
    )

    # Standardized features must have unit variance
    np.testing.assert_allclose(
        z.std(axis=0),
        1,
        rtol=0,
        atol=1e-10
    )


def main():

    root = get_project_root()

    results = root / "results"

    results.mkdir(exist_ok=True)

    # Load training observations only
    ratings = pd.read_csv(
        root / "dataset" / "train_sub.csv",
        usecols=["user_id", "book_id", "rating"]
    )

    # Extract and standardize features
    users, params = standardize(
        extract_features(ratings)
    )

    # Validate before saving any results
    validate(ratings, users)

    print("===== Training Data Summary =====")

    print("Training ratings:", len(ratings))
    print("Users:", len(users))

    print(
        "Users below 20 ratings:",
        (users["rating_count"] < 20).sum()
    )

    print(
        "Constant-rating users:",
        (users["std_rating"] == 0).sum()
    )

    print(
        "K-means input shape:",
        users[Z_COLUMNS].shape
    )

    print("\n===== Sample User Features =====")

    print(
        users.head().round(6).to_string(index=False)
    )

    print("\n===== Raw Feature Statistics =====")

    print(
        users[FEATURES]
        .describe()
        .round(6)
        .to_string()
    )

    print("\n===== Normalization Parameters =====")

    print(
        json.dumps(
            params,
            indent=4
        )
    )

    print("\n===== Standardized Feature Statistics =====")

    print(
        users[Z_COLUMNS]
        .describe()
        .round(6)
        .to_string()
    )

    print("\n===== Z-Score Validation =====")

    print(
        "Z-score means:",
        users[Z_COLUMNS].mean().round(10).tolist()
    )

    print(
        "Z-score SDs:",
        users[Z_COLUMNS]
        .std(ddof=0)
        .round(10)
        .tolist()
    )

    print("Feature and normalization checks: PASS")

    # Save raw and standardized features at full precision
    users.to_csv(
        results / "s3_user_features_train_sub.csv",
        index=False
    )

    # Save fitted normalization parameters
    with open(
        results / "s3_scaling_train_sub.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            params,
            f,
            indent=4,
            allow_nan=False
        )

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()