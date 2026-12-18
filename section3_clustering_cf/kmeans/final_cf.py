"""AIE425 - Intelligent Recommender Systems
Section 3 Part 1 - Tasks 8, 9 and 10

Author: Jomana Farag
Student ID: 222100462

Compare global and cluster-based user collaborative
filtering using the final Section 2 configuration.
"""

import json
from math import fsum
from time import perf_counter

import numpy as np
import pandas as pd

from utils.splitter import get_project_root, build_sparse_dicts
from .cluster_cf import predict
from .compare_cf import metrics


K = 10


def rank_neighbors(u, pool, ratings, means, k, beta):
    """Rank candidate neighbors using discounted MCS."""

    candidates = []

    for v in sorted(pool):

        if v == u:
            continue

        common = sorted(
            ratings[u].keys() & ratings[v].keys()
        )

        n = len(common)

        if n == 0:
            continue

        x = np.array(
            [ratings[u][i] for i in common]
        ) - means[u]

        y = np.array(
            [ratings[v][i] for i in common]
        ) - means[v]

        norm = (
            np.sqrt(np.sum(x ** 2))
            * np.sqrt(np.sum(y ** 2))
        )

        if norm == 0:
            continue

        sim = np.sum(x * y) / norm

        weight = sim * (min(n, beta) / beta)

        candidates.append(
            (v, weight, sim, n)
        )

    weights = np.array(
        [row[1] for row in candidates]
    )

    order = np.argsort(-weights, kind="stable")[:k]

    return [
        candidates[j]
        for j in order
        if weights[j] > 0
    ]


def predict_clipped(u, book, chosen, ratings, means):
    """Predict a rating and restrict it to the rating scale."""

    value, votes = predict(
        u, book, chosen, ratings, means
    )

    if value is None:
        return None, 0

    return float(np.clip(value, 1, 5)), votes


def main():

    root = get_project_root()

    out = root / "results"

    def read_json(name):
        return json.loads(
            (out / name).read_text(
                encoding="utf-8"
            )
        )

    # Load the selected Section 2 configuration.

    base = read_json(
        "s2_p1_final_test_baseline.json"
    )

    groups = read_json(
        "target_users.json"
    )

    targets = sorted(
        p["user_id"]
        for g in groups.values()
        for p in g
    )

    k = base["best_k"]
    beta = base["best_beta"]

    if (
        base["best_similarity_method"],
        k,
        beta
    ) != ("MCS", 40, 10):

        raise ValueError(
            "Section 2 settings changed."
        )

    # Load training and test observations.

    train = pd.read_csv(
        root / "dataset/train_full.csv"
    )

    test = pd.read_csv(
        root / "dataset/test.csv"
    )

    keys = ["user_id", "book_id"]

    for df in (train, test):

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
        test[keys],
        on=keys
    ).empty:

        raise ValueError(
            "Training and test overlap."
        )

    ratings, _ = build_sparse_dicts(train)

    means = {
        u: fsum(r.values()) / len(r)
        for u, r in ratings.items()
    }

    # Load clusters fitted on full training data.

    labels = pd.read_csv(
        out / "s3_assignments_train_full.csv"
    )

    cl = labels.set_index(
        "user_id",
        verify_integrity=True
    )[f"cluster_k{K}"].to_dict()

    if (
        set(cl) != set(ratings)
        or set(cl.values()) != set(range(1, K + 1))
    ):

        raise ValueError(
            "Invalid full-training assignments."
        )

    pools = {}

    for u, c in cl.items():

        pools.setdefault(c, []).append(u)

    # Use identical test observations for both methods.

    pairs = test.loc[
        test.user_id.isin(targets),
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

    links = []
    summary = []

    print("\n===== Experimental Configuration =====")

    print("Training ratings:", len(train))
    print("Training users:", len(ratings))
    print("Target users:", len(targets))
    print("Test requests:", len(requests))
    print("Clusters:", K)
    print("Neighborhood size:", k)
    print("Discount threshold:", beta)
    print("Similarity: Mean-centered cosine")
    print("Prediction clipping: [1, 5]")
    print("Training-test separation: PASS")

    # Evaluate global and cluster-restricted CF.

    for method in ("global", "cluster"):

        print(f"\n===== Running {method} CF =====")

        selected = {}
        comparisons = 0

        # Similarity computation and neighbor selection.

        start = perf_counter()

        for u in targets:

            if method == "global":
                pool = ratings
            else:
                pool = pools[cl[u]]

            comparisons += len(pool) - 1

            selected[u] = rank_neighbors(
                u,
                pool,
                ratings,
                means,
                k,
                beta
            )

        search_s = perf_counter() - start

        # Rating prediction.

        start = perf_counter()

        values = [
            predict_clipped(
                u,
                i,
                selected[u],
                ratings,
                means
            )
            for u, i in requests
        ]

        predict_s = perf_counter() - start

        pairs[method] = [
            p for p, votes in values
        ]

        pairs[method + "_votes"] = [
            votes for p, votes in values
        ]

        # Record selected neighbors.

        for u, chosen in selected.items():

            if method == "global" and len(chosen) < 10:

                raise ValueError(
                    f"Fewer than 10 global neighbors for {u}"
                )

            for rank, (v, w, sim, n) in enumerate(
                chosen,
                1
            ):

                if (
                    v == u
                    or (
                        method == "cluster"
                        and cl[u] != cl[v]
                    )
                ):

                    raise ValueError(
                        "Invalid neighbor."
                    )

                links.append(
                    (
                        method,
                        u,
                        rank,
                        v,
                        cl[u],
                        cl[v],
                        n,
                        sim,
                        w
                    )
                )

        # Calculate evaluation metrics.

        hits, mae, rmse = metrics(
            pairs,
            method
        )

        coverage = 100 * hits / len(pairs)

        print("Comparisons:", comparisons)
        print("Successful predictions:", hits)
        print("Requested predictions:", len(pairs))
        print("Unavailable predictions:", len(pairs) - hits)

        print(f"Coverage: {coverage:.6f}%")
        print(f"MAE: {mae:.6f}")
        print(f"RMSE: {rmse:.6f}")

        print(
            f"Neighbor search time: {search_s:.6f} s"
        )

        print(
            f"Prediction time: {predict_s:.6f} s"
        )

        print(
            f"Total online time: {search_s + predict_s:.6f} s"
        )

        # Verify the global baseline against Section 2.

        if method == "global":

            observed = (
                len(pairs),
                hits,
                round(mae, 4),
                round(rmse, 4),
                round(coverage, 2)
            )

            expected = (
                base["test_total_pairs"],
                base["test_predicted_pairs"],
                base["test_MAE"],
                base["test_RMSE"],
                base["test_Coverage_percent"]
            )

            if observed != expected:

                raise ValueError(
                    f"Baseline mismatch: {observed} vs {expected}"
                )

            print("Global baseline metrics: PASS")

        summary.append(
            dict(
                method=method,
                comparisons=comparisons,
                search_s=search_s,
                prediction_s=predict_s,
                seconds=search_s + predict_s,
                requests=len(pairs),
                success=hits,
                coverage_pct=coverage,
                MAE=mae,
                RMSE=rmse
            )
        )

    # Compare accuracy on commonly predicted pairs.

    shared = pairs.dropna(
        subset=["global", "cluster"]
    )

    for row in summary:

        n, mae, rmse = metrics(
            shared,
            row["method"]
        )

        row.update(
            shared_n=n,
            shared_MAE=mae,
            shared_RMSE=rmse
        )

    table = pd.DataFrame(summary)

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

    # Save the final test results.

    tag = f"s3_compare_K{K}_k{k}_beta{beta}_test"

    for name, frame in [
        ("summary", table),
        ("pairs", pairs),
        ("neighbors", ranks)
    ]:

        frame.to_csv(
            out / f"{tag}_{name}.csv",
            index=False
        )

    print("\n===== Final Comparison =====")

    print(
        table.set_index("method")
        .T.round(6)
        .to_string()
    )

    print("\n===== Coverage Analysis =====")

    print(
        "Both methods successful:",
        len(shared)
    )

    print(
        "Only global:",
        pairs["global"].count() - len(shared)
    )

    print(
        "Only cluster:",
        pairs["cluster"].count() - len(shared)
    )

    print(
        "Neither:",
        pairs[
            ["global", "cluster"]
        ].isna().all(axis=1).sum()
    )

    print("\n===== Computational Analysis =====")

    reduction = 100 * (
        1 - summary[1]["comparisons"]
        / summary[0]["comparisons"]
    )

    print(
        f"Comparison reduction: {reduction:.2f}%"
    )

    print("\n===== Saved Results =====")

    print("Saved three test CSVs:", tag)


if __name__ == "__main__":
    main()