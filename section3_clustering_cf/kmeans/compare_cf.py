"""
AIE425 - Intelligent Recommender Systems
Section 3 - Part 1 - Tasks 9 and 10

Author: Jomana Farag
Student ID: 222100462

Purpose:
    Compare global and cluster-restricted user-based
    collaborative filtering using identical settings.

    Preliminary evaluation on validation data.
"""

import json

from math import fsum, sqrt
from time import perf_counter

import pandas as pd

from utils.splitter import (
    get_project_root,
    build_sparse_dicts
)

from .cluster_cf import (
    K,
    TOP_K,
    BETA,
    neighbors,
    predict
)


# ============================================================
# 1. Manual evaluation metrics
# ============================================================

def metrics(frame, name):

    errors = (
        frame[name] - frame["actual"]
    ).dropna().tolist()

    n = len(errors)

    if not n:

        return (
            0,
            float("nan"),
            float("nan")
        )

    mae = fsum(
        map(abs, errors)
    ) / n

    rmse = sqrt(
        fsum(e * e for e in errors) / n
    )

    return n, mae, rmse


# ============================================================
# 2. Main execution
# ============================================================

def main():

    root = get_project_root()

    out = root / "results"

    # Load training and validation datasets

    train = pd.read_csv(
        root / "dataset/train_sub.csv"
    )

    val = pd.read_csv(
        root / "dataset/validation.csv"
    )

    # Load existing target users

    tiers = json.loads(
        (out / "target_users.json").read_text(
            encoding="utf-8"
        )
    )

    targets = sorted(
        p["user_id"]
        for tier in tiers.values()
        for p in tier
    )

    # Build training dictionaries

    ratings, _ = build_sparse_dicts(train)

    means = {

        u: fsum(d.values()) / len(d)

        for u, d in ratings.items()
    }

    # Load cluster assignments

    labels = pd.read_csv(
        out / "s3_assignments_train_sub.csv"
    )

    cl = labels.set_index(
        "user_id",
        verify_integrity=True
    )[f"cluster_k{K}"].to_dict()

    if (
        set(cl) != set(ratings)
        or len(targets) != len(set(targets))
        or len(targets) != 30
    ):

        raise ValueError(
            "Check training IDs and targets."
        )

    # ========================================================
    # 3. Prepare cluster candidate pools
    # ========================================================

    pools = {}

    for u, c in cl.items():

        pools.setdefault(c, []).append(u)

    # ========================================================
    # 4. Prepare identical evaluation requests
    # ========================================================

    keys = [
        "user_id",
        "book_id"
    ]

    pairs = val[
        val.user_id.isin(targets)
    ].copy()

    pairs = pairs.rename(
        columns={"rating": "actual"}
    ).reset_index(drop=True)

    if (
        pairs.empty
        or pairs.duplicated(keys).any()
        or not pairs.merge(train, on=keys).empty
    ):

        raise ValueError(
            "Invalid validation requests."
        )

    books = pairs.groupby(
        "user_id"
    ).book_id.apply(list).to_dict()

    print("\n===== Experimental Configuration =====")

    print("Training ratings:", len(train))
    print("Training users:", len(ratings))
    print("Target users:", len(targets))
    print("Validation requests:", len(pairs))
    print("Number of clusters:", K)
    print("Neighborhood size:", TOP_K)
    print("Discount threshold:", BETA)
    print("Similarity: Mean-centered cosine")
    print("Prediction clipping: Disabled")

    # ========================================================
    # 5. Compare both approaches
    # ========================================================

    summary = []

    links = []

    for method in ["global", "cluster"]:

        print(f"\n===== Running {method} CF =====")

        start = perf_counter()

        estimates = {}

        comparisons = 0

        for u in targets:

            # The candidate pool is the only
            # methodological difference

            if method == "global":

                pool = ratings

            else:

                pool = pools[cl[u]]

            # Exclude the target user
            comparisons += len(pool) - 1

            # Reuse identical similarity and
            # neighborhood selection functions

            chosen = neighbors(
                u,
                pool,
                ratings,
                means,
                TOP_K,
                BETA
            )

            # Save neighborhood information

            for rank, (v, w, sim, overlap) in enumerate(
                chosen,
                1
            ):

                links.append(
                    (
                        method,
                        u,
                        rank,
                        v,
                        cl[u],
                        cl[v],
                        overlap,
                        sim,
                        w
                    )
                )

            # Predict identical requested books

            for i in books.get(u, []):

                estimates[u, i] = predict(
                    u,
                    i,
                    chosen,
                    ratings,
                    means
                )

        elapsed = perf_counter() - start

        # Align predictions with validation pairs

        values = [

            estimates[u, i]

            for u, i in pairs[keys].itertuples(
                index=False
            )
        ]

        pairs[method] = [

            pred for pred, count in values
        ]

        pairs[method + "_votes"] = [

            count for pred, count in values
        ]

        # Evaluate successfully predicted observations

        n, mae, rmse = metrics(
            pairs,
            method
        )

        coverage = 100 * n / len(pairs)

        summary.append(
            [
                method,
                comparisons,
                elapsed,
                len(pairs),
                n,
                coverage,
                mae,
                rmse
            ]
        )

        print("Comparisons:", comparisons)
        print("Successful predictions:", n)
        print("Requested predictions:", len(pairs))

        print(f"Coverage: {coverage:.6f}%")
        print(f"MAE: {mae:.6f}")
        print(f"RMSE: {rmse:.6f}")

        print(
            f"Execution time: {elapsed:.6f} seconds"
        )

    # ========================================================
    # 6. Verify previous Task 8 results
    # ========================================================

    tag = (
        f"K{K}_k{TOP_K}"
        f"_beta{BETA}_validation"
    )

    old = pd.read_csv(
        out / f"s3_cluster_{tag}_predictions.csv"
    )

    old = old.drop(
        columns="cluster"
    ).rename(
        columns={
            "prediction": "cluster",
            "contributors": "cluster_votes"
        }
    )

    cols = [
        "actual",
        "cluster",
        "cluster_votes"
    ]

    def aligned(df):

        return df.set_index(
            keys,
            verify_integrity=True
        )[cols].sort_index()

    pd.testing.assert_frame_equal(

        aligned(pairs),

        aligned(old),

        check_dtype=False,
        check_exact=False,
        atol=1e-10,
        rtol=0
    )

    print("\n===== Consistency Verification =====")

    print(
        "Task 8 predictions and contributor counts match."
    )

    # ========================================================
    # 7. Evaluate common successful predictions
    # ========================================================

    common = pairs.dropna(
        subset=["global", "cluster"]
    )

    table = pd.DataFrame(

        summary,

        columns=[
            "method",
            "comparisons",
            "seconds",
            "requests",
            "success",
            "coverage_pct",
            "MAE",
            "RMSE"
        ]
    )

    table[
        [
            "shared_n",
            "shared_MAE",
            "shared_RMSE"
        ]
    ] = [

        metrics(common, name)

        for name in table.method
    ]

    print("\n===== Final Comparison =====")

    print(
        table.T.to_string()
    )

    # ========================================================
    # 8. Coverage differences
    # ========================================================

    print("\n===== Coverage Analysis =====")

    print(
        "Both methods successful:",
        len(common)
    )

    print(
        "Only global:",
        pairs["global"].count() - len(common)
    )

    print(
        "Only cluster:",
        pairs["cluster"].count() - len(common)
    )

    print(
        "Neither:",
        pairs[
            ["global", "cluster"]
        ].isna().all(axis=1).sum()
    )

    # ========================================================
    # 9. Computational comparison
    # ========================================================

    global_comparisons = summary[0][1]

    cluster_comparisons = summary[1][1]

    reduction = (
        100
        * (global_comparisons - cluster_comparisons)
        / global_comparisons
    )

    print("\n===== Computational Analysis =====")

    print(
        "Global comparisons:",
        global_comparisons
    )

    print(
        "Cluster comparisons:",
        cluster_comparisons
    )

    print(
        f"Comparison reduction: {reduction:.6f}%"
    )

    # ========================================================
    # 10. Save neighborhood information
    # ========================================================

    ranks = pd.DataFrame(

        links,

        columns=[
            "method",
            "user_id",
            "rank",
            "neighbor_id",
            "target_cluster",
            "neighbor_cluster",
            "overlap",
            "mcs",
            "weight"
        ]
    )

    # ========================================================
    # 11. Save comparison results
    # ========================================================

    for name, df in [

        ("summary", table),

        ("pairs", pairs),

        ("neighbors", ranks)

    ]:

        df.to_csv(
            out / f"s3_compare_{tag}_{name}.csv",
            index=False
        )

    print("\n===== Saved Results =====")

    print("Saved three comparison CSV files.")

    print("Preliminary comparison completed.")


if __name__ == "__main__":
    main()