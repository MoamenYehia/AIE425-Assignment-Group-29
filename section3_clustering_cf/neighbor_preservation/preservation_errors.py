"""AIE425 - Intelligent Recommender Systems
Section 3 Part 2 - Tasks 6 and 7

Author: Jomana Farag
Student ID: 222100462

Compare global and cluster-based prediction errors
and examine their relationship with NP@10.
"""

from math import fsum, sqrt

import pandas as pd

from utils.splitter import get_project_root

from ..collaborative_filtering.compare_cf import metrics


def pearson(x, y):
    """Calculate Pearson correlation manually."""

    n = len(x)

    if n < 2:
        return None

    mx = fsum(x) / n
    my = fsum(y) / n

    a = [v - mx for v in x]
    b = [v - my for v in y]

    den = sqrt(
        fsum(v * v for v in a)
        * fsum(v * v for v in b)
    )

    if den == 0:
        return None

    return fsum(
        i * j for i, j in zip(a, b)
    ) / den


def main():

    out = get_project_root() / "results"

    tag = "K10_k40_beta10_test"

    # Load preservation results.

    users = pd.read_csv(
        out / f"s3_np10_{tag}_users.csv"
    )

    # Load global and cluster-based predictions.

    pairs = pd.read_csv(
        out / f"s3_compare_{tag}_pairs.csv"
    )

    users = users.rename(
        columns={"cluster": "cluster_id"}
    )

    users = users.sort_values(
        ["kept", "user_id"]
    )

    five = users.head(5).user_id.tolist()

    # Validate the input data.

    if (
        len(users) != 30
        or not users.user_id.is_unique
    ):

        raise ValueError(
            "Expected 30 distinct users."
        )

    if set(pairs.user_id) != set(users.user_id):

        raise ValueError(
            "Target users do not match."
        )

    if pairs.duplicated(
        ["user_id", "book_id"]
    ).any():

        raise ValueError(
            "Duplicate test request."
        )

    if not pairs.actual.between(1, 5).all():

        raise ValueError(
            "Invalid actual rating."
        )

    # Calculate individual absolute prediction errors.

    for method in ("global", "cluster"):

        if not pairs[method].dropna().between(1, 5).all():

            raise ValueError(
                "Invalid prediction."
            )

        if not pairs[method].notna().eq(
            pairs[method + "_votes"] > 0
        ).all():

            raise ValueError(
                "Prediction and contributor counts disagree."
            )

        pairs[method + "_abs_error"] = (
            pairs[method] - pairs.actual
        ).abs()

    pairs["delta_abs_error"] = (
        pairs.cluster_abs_error
        - pairs.global_abs_error
    )

    rows = []

    # Evaluate each target user separately.

    for uid, group in pairs.groupby("user_id"):

        shared = group.dropna(
            subset=["global", "cluster"]
        )

        row = {
            "user_id": uid,
            "requests": len(group),
            "shared": len(shared)
        }

        for method in ("global", "cluster"):

            hits, mae, rmse = metrics(
                group,
                method
            )

            _, paired_mae, paired_rmse = metrics(
                shared,
                method
            )

            row[method + "_hits"] = hits

            row[method + "_coverage"] = (
                100 * hits / len(group)
            )

            row[method + "_MAE"] = mae

            row[method + "_RMSE"] = rmse

            row[method + "_paired_MAE"] = paired_mae

            row[method + "_paired_RMSE"] = paired_rmse

        # Use commonly predicted ratings for error changes.

        row["delta_MAE"] = (
            row["cluster_paired_MAE"]
            - row["global_paired_MAE"]
        )

        row["delta_RMSE"] = (
            row["cluster_paired_RMSE"]
            - row["global_paired_RMSE"]
        )

        rows.append(row)

    result = users.merge(
        pd.DataFrame(rows),
        on="user_id",
        validate="one_to_one"
    )

    # Task 6: Detailed predictions for the five users.

    details = pairs[
        pairs.user_id.isin(five)
    ].sort_values(
        ["user_id", "book_id"]
    )

    # Task 7: Use users with comparable predictions.

    valid = result[
        result.shared > 0
    ]

    print("\n===== Input Verification =====")

    print("Target users:", len(result))

    print(
        "Total test requests:",
        result.requests.sum()
    )

    print(
        "Global successful predictions:",
        result.global_hits.sum()
    )

    print(
        "Cluster successful predictions:",
        result.cluster_hits.sum()
    )

    print(
        "Shared predictions:",
        result.shared.sum()
    )

    print(
        "Selected five users:",
        five
    )

    print("\n===== Five Lowest NP@10 Users =====")

    print(
        result.set_index("user_id")
        .loc[five]
        .T.round(6)
        .to_string()
    )

    print("\n===== All Target Users =====")

    display_columns = [
        "user_id",
        "np10_pct",
        "shared",
        "global_paired_MAE",
        "cluster_paired_MAE",
        "delta_MAE",
        "delta_RMSE"
    ]

    print(
        result[display_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n===== Preservation and Error Analysis =====")

    grouped = result.groupby(
        "np10_pct"
    ).agg(
        users=("user_id", "size"),
        usable=("delta_MAE", "count"),
        mean_delta_MAE=("delta_MAE", "mean"),
        mean_delta_RMSE=("delta_RMSE", "mean")
    )

    print(
        grouped.round(6).to_string()
    )

    print("\n===== Error Change Summary =====")

    print(
        "Users with shared predictions:",
        len(valid)
    )

    print(
        "Users without shared predictions:",
        len(result) - len(valid)
    )

    print(
        "Users with increased MAE:",
        (valid.delta_MAE > 0).sum()
    )

    print(
        "Users with decreased MAE:",
        (valid.delta_MAE < 0).sum()
    )

    print(
        "Users with unchanged MAE:",
        (valid.delta_MAE == 0).sum()
    )

    print(
        "Users with increased RMSE:",
        (valid.delta_RMSE > 0).sum()
    )

    print(
        "Users with decreased RMSE:",
        (valid.delta_RMSE < 0).sum()
    )

    print(
        "Users with unchanged RMSE:",
        (valid.delta_RMSE == 0).sum()
    )

    print("\n===== Correlation Analysis =====")

    for name in ["delta_MAE", "delta_RMSE"]:

        r = pearson(
            valid.np10_pct,
            valid[name]
        )

        print(
            "Pearson NP@10 vs",
            name,
            round(r, 6) if r is not None
            else "undefined"
        )

    # Save the complete per-user analysis.

    result.to_csv(
        out / f"s3_errors_{tag}_users.csv",
        index=False
    )

    # Save individual predictions for the five users.

    details.to_csv(
        out / f"s3_errors_{tag}_five_pairs.csv",
        index=False
    )

    print("\n===== Saved Results =====")

    print(
        f"s3_errors_{tag}_users.csv"
    )

    print(
        f"s3_errors_{tag}_five_pairs.csv"
    )

    print("Error analysis completed.")


if __name__ == "__main__":
    main()