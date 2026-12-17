"""AIE425 - Intelligent Recommender Systems
Section 3 Part 1 - Q3.1

Author: Jomana Farag
Student ID: 222100462

Evaluate recommendation quality and computational
cost across the six K-Means configurations using
training subset and validation observations.
"""

import json
from math import fsum
from time import perf_counter

import pandas as pd

from utils.splitter import (
    build_sparse_dicts,
    get_project_root
)

from ..kmeans.kmeans import K_VALUES

from .final_cf import (
    rank_neighbors,
    predict_clipped
)

from .compare_cf import metrics


def main():

    root = get_project_root()
    out = root / "results"

    # Load the original training subset and validation data.

    train = pd.read_csv(
        root / "dataset/train_sub.csv"
    )

    val = pd.read_csv(
        root / "dataset/validation.csv"
    )

    # Load the six existing clustering configurations.

    labels = pd.read_csv(
        out / "s3_assignments_train_sub.csv"
    )

    scores = pd.read_csv(
        out / "s3_cluster_evaluation_train_sub.csv"
    )

    scores = scores.set_index(
        "k",
        verify_integrity=True
    )

    groups = json.loads(
        (out / "target_users.json").read_text(
            encoding="utf-8"
        )
    )

    targets = sorted(
        p["user_id"]
        for g in groups.values()
        for p in g
    )

    # Keep the CF parameters fixed across all K values.

    k = 40
    beta = 10

    keys = ["user_id", "book_id"]

    # Check data integrity.

    for df in (train, val):

        if (
            df.duplicated(keys).any()
            or df[keys].isna().any().any()
        ):

            raise ValueError(
                "Duplicate pair or missing ID."
            )

        if not df.rating.between(1, 5).all():

            raise ValueError(
                "Invalid rating."
            )

    if not train[keys].merge(
        val[keys],
        on=keys
    ).empty:

        raise ValueError(
            "Training and validation overlap."
        )

    ratings, _ = build_sparse_dicts(train)

    means = {
        u: fsum(r.values()) / len(r)
        for u, r in ratings.items()
    }

    labels = labels.set_index(
        "user_id",
        verify_integrity=True
    )

    if (
        set(labels.index) != set(ratings)
        or set(scores.index) != set(K_VALUES)
    ):

        raise ValueError(
            "Check assignments and clustering scores."
        )

    # Use identical validation requests for every K.

    pairs = val.loc[
        val.user_id.isin(targets),
        keys + ["rating"]
    ].copy()

    pairs = pairs.rename(
        columns={"rating": "actual"}
    )

    if (
        len(targets) != 30
        or len(set(targets)) != 30
        or set(pairs.user_id) != set(targets)
    ):

        raise ValueError(
            "Check target users."
        )

    requests = list(
        pairs[keys].itertuples(
            index=False,
            name=None
        )
    )

    rows = []
    columns = []

    print("\n===== Experimental Configuration =====")

    print("Training ratings:", len(train))
    print("Training users:", len(ratings))
    print("Target users:", len(targets))
    print("Validation requests:", len(requests))
    print("Cluster configurations:", K_VALUES)
    print("Neighborhood size:", k)
    print("Discount threshold:", beta)
    print("Similarity: Mean-centered cosine")
    print("Prediction clipping: [1, 5]")
    print("Training-validation separation: PASS")

    # Evaluate each clustering configuration.

    for K in K_VALUES:

        print(f"\n===== Evaluating K = {K} =====")

        cl = labels[f"cluster_k{K}"].to_dict()

        if set(cl.values()) != set(range(1, K + 1)):

            raise ValueError(
                f"Invalid assignments for K={K}"
            )

        pools = {}

        for u, c in cl.items():

            pools.setdefault(c, []).append(u)

        comparisons = sum(
            len(pools[cl[u]]) - 1
            for u in targets
        )

        # Measure similarity computation and ranking.

        start = perf_counter()

        chosen = {
            u: rank_neighbors(
                u,
                pools[cl[u]],
                ratings,
                means,
                k,
                beta
            )
            for u in targets
        }

        search_s = perf_counter() - start

        # Measure prediction time.

        start = perf_counter()

        predictions = [
            predict_clipped(
                u,
                i,
                chosen[u],
                ratings,
                means
            )[0]
            for u, i in requests
        ]

        prediction_s = perf_counter() - start

        col = f"pred_K{K}"

        columns.append(col)

        pairs[col] = pd.Series(
            predictions,
            index=pairs.index,
            dtype=float
        )

        hits, mae, rmse = metrics(
            pairs,
            col
        )

        coverage = 100 * hits / len(pairs)

        under_40 = sum(
            len(v) < k
            for v in chosen.values()
        )

        rows.append({
            "K": K,
            "silhouette": scores.at[K, "silhouette"],
            "requests": len(pairs),
            "success": hits,
            "coverage_pct": coverage,
            "MAE": mae,
            "RMSE": rmse,
            "comparisons": comparisons,
            "users_under_40": under_40,
            "search_s": search_s,
            "prediction_s": prediction_s
        })

        print(
            "Silhouette:",
            round(scores.at[K, "silhouette"], 6)
        )

        print("Comparisons:", comparisons)

        print("Successful predictions:", hits)

        print(
            "Unavailable predictions:",
            len(pairs) - hits
        )

        print(f"Coverage: {coverage:.6f}%")
        print(f"MAE: {mae:.6f}")
        print(f"RMSE: {rmse:.6f}")

        print(
            "Users with fewer than 40 neighbors:",
            under_40
        )

        print(
            f"Neighbor search time: {search_s:.6f} s"
        )

        print(
            f"Prediction time: {prediction_s:.6f} s"
        )

    # Compare errors on the same observations.

    shared = pairs.dropna(
        subset=columns
    )

    for row, col in zip(rows, columns):

        n, mae, rmse = metrics(
            shared,
            col
        )

        row.update(
            shared_n=n,
            shared_MAE=mae,
            shared_RMSE=rmse
        )

    table = pd.DataFrame(rows)

    # Save validation results separately.

    tag = f"s3_all_K_k{k}_beta{beta}_validation"

    table.to_csv(
        out / f"{tag}_summary.csv",
        index=False
    )

    pairs.to_csv(
        out / f"{tag}_pairs.csv",
        index=False
    )

    print("\n===== Final Comparison =====")

    print("Validation requests:", len(pairs))

    print(
        "Predicted by all six settings:",
        len(shared)
    )

    print(
        table.set_index("K")
        .T.round(6)
        .to_string()
    )

    print("\n===== Saved Results =====")

    print("Saved:", tag)


if __name__ == "__main__":
    main()