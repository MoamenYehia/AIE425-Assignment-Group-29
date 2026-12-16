"""AIE425 - Intelligent Recommender Systems
Section 3 Part 2 - Tasks 8 and 9

Author: Jomana Farag
Student ID: 222100462

Compare strict clustering with boundary relaxation
using the nearest alternative cluster and a maximum
of five external neighbors.
"""

from math import fsum
from time import perf_counter

import pandas as pd

from utils.splitter import (
    get_project_root,
    build_sparse_dicts
)

from ..kmeans.user_features import Z_COLUMNS

from ..collaborative_filtering.final_cf import (
    rank_neighbors,
    predict_clipped
)

from ..collaborative_filtering.compare_cf import metrics


TOP_K = 40
BETA = 10
LIMIT = 5

TAG = "K10_k40_beta10_test"


def main():

    root = get_project_root()
    out = root / "results"

    def load(name, key="user_id"):

        df = pd.read_csv(
            out / f"s3_{name}_train_full.csv"
        )

        return df.set_index(
            key,
            verify_integrity=True
        )

    # Load full-training clustering information.

    cl = load(
        "assignments"
    )["cluster_k10"].to_dict()

    x = load(
        "user_features"
    )[Z_COLUMNS].T.to_dict("list")

    centers = load(
        "centroids",
        "cluster"
    )[Z_COLUMNS].T.to_dict("list")

    # Load training observations.

    train = pd.read_csv(
        root / "dataset/train_full.csv"
    )

    ratings, _ = build_sparse_dicts(train)

    means = {
        u: fsum(r.values()) / len(r)
        for u, r in ratings.items()
    }

    if (
        set(cl) != set(x)
        or set(cl) != set(ratings)
    ):

        raise ValueError(
            "Training users do not match."
        )

    if (
        set(cl.values()) != set(centers)
        or len(centers) != 10
    ):

        raise ValueError(
            "Check cluster IDs."
        )

    # Organize users according to cluster membership.

    pools = {
        c: [] for c in centers
    }

    for u, c in cl.items():

        pools[c].append(u)

    # Reuse identical test requests from Part 1.

    old = pd.read_csv(
        out / f"s3_compare_{TAG}_pairs.csv"
    )

    keys = ["user_id", "book_id"]

    pairs = old[
        keys + ["actual"]
    ].copy()

    targets = sorted(
        pairs.user_id.unique()
    )

    if (
        len(targets) != 30
        or pairs.duplicated(keys).any()
    ):

        raise ValueError(
            "Check target users and requests."
        )

    requests = list(
        pairs[keys].itertuples(
            index=False,
            name=None
        )
    )

    if any(
        i in ratings[u]
        for u, i in requests
    ):

        raise ValueError(
            "Training and test overlap."
        )

    print("\n===== Experimental Configuration =====")

    print("Training users:", len(ratings))
    print("Training ratings:", len(train))
    print("Target users:", len(targets))
    print("Test requests:", len(requests))
    print("Clusters:", len(centers))
    print("Neighborhood size:", TOP_K)
    print("Discount threshold:", BETA)
    print("Maximum external neighbors:", LIMIT)
    print("Alternative clusters searched: 1")
    print("Prediction clipping: [1, 5]")

    rows = []
    logs = []

    # Evaluate strict and boundary-relaxed clustering.

    for method in ("strict", "relaxed"):

        print(
            f"\n===== Running {method} CF ====="
        )

        chosen = {}

        inside = 0
        outside = 0
        checks = 0
        admitted = 0

        start = perf_counter()

        for u in targets:

            own = cl[u]

            inside += len(pools[own]) - 1

            # Search the original cluster.

            local = rank_neighbors(
                u,
                pools[own],
                ratings,
                means,
                TOP_K,
                BETA
            )

            if method == "strict":

                chosen[u] = local
                continue

            # Find the nearest alternative centroid.
            # Squared Euclidean distance preserves
            # the ordering of Euclidean distances.

            distances = {
                c: fsum(
                    (a - b) ** 2
                    for a, b in zip(x[u], center)
                )
                for c, center in centers.items()
                if c != own
            }

            checks += len(distances)

            other = min(
                distances,
                key=lambda c: (distances[c], c)
            )

            # Include all external similarity comparisons.

            outside += len(pools[other])

            # Retain up to five external neighbors.

            extra = rank_neighbors(
                u,
                pools[other],
                ratings,
                means,
                LIMIT,
                BETA
            )

            # Merge and rank candidates.
            # Internal neighbors have priority on ties.

            chosen[u] = sorted(
                local + extra,
                key=lambda r: -r[1]
            )[:TOP_K]

            admitted += sum(
                cl[v] != own
                for v, *_ in chosen[u]
            )

        search_s = perf_counter() - start

        # Predict ratings.

        start = perf_counter()

        predictions = [
            predict_clipped(
                u,
                i,
                chosen[u],
                ratings,
                means
            )
            for u, i in requests
        ]

        pred_s = perf_counter() - start

        pairs[method] = [
            p for p, votes in predictions
        ]

        pairs[method + "_votes"] = [
            votes for p, votes in predictions
        ]

        # Verify strict clustering against Part 1.

        if method == "strict":

            for suffix in ("", "_votes"):

                pd.testing.assert_series_equal(
                    pairs["strict" + suffix],
                    old["cluster" + suffix],
                    check_names=False,
                    check_dtype=False,
                    check_exact=False,
                    atol=1e-10,
                    rtol=0
                )

            print(
                "Strict predictions and votes match Part 1."
            )

        # Record the final selected neighbors.

        for u, ranking in chosen.items():

            count = sum(
                cl[v] != cl[u]
                for v, *_ in ranking
            )

            if count > (
                LIMIT if method == "relaxed" else 0
            ):

                raise ValueError(
                    "Outside neighbor limit exceeded."
                )

            if len(ranking) > TOP_K:

                raise ValueError(
                    "Neighborhood size exceeded."
                )

            neighbor_ids = [
                v for v, *_ in ranking
            ]

            if (
                u in neighbor_ids
                or len(neighbor_ids) != len(set(neighbor_ids))
            ):

                raise ValueError(
                    "Invalid neighborhood."
                )

            for rank, (v, w, sim, n) in enumerate(
                ranking,
                1
            ):

                logs.append([
                    method,
                    u,
                    rank,
                    v,
                    cl[u],
                    cl[v],
                    w,
                    sim,
                    n
                ])

        # Calculate evaluation metrics.

        hits, mae, rmse = metrics(
            pairs,
            method
        )

        coverage = 100 * hits / len(pairs)

        print("Internal comparisons:", inside)

        print(
            "Cross-cluster comparisons:",
            outside
        )

        print(
            "Total similarity comparisons:",
            inside + outside
        )

        print(
            "Centroid distance calculations:",
            checks
        )

        print(
            "Selected external neighbors:",
            admitted
        )

        print("Successful predictions:", hits)

        print(
            "Unavailable predictions:",
            len(pairs) - hits
        )

        print(f"Coverage: {coverage:.6f}%")
        print(f"MAE: {mae:.6f}")
        print(f"RMSE: {rmse:.6f}")

        print(
            f"Neighbor search time: {search_s:.6f} s"
        )

        print(
            f"Prediction time: {pred_s:.6f} s"
        )

        print(
            f"Total online time: {search_s + pred_s:.6f} s"
        )

        rows.append(
            dict(
                method=method,
                requests=len(pairs),
                success=hits,
                coverage_pct=coverage,
                MAE=mae,
                RMSE=rmse,
                within=inside,
                cross=outside,
                comparisons=inside + outside,
                centroid_checks=checks,
                outside_selected=admitted,
                search_s=search_s,
                prediction_s=pred_s,
                seconds=search_s + pred_s
            )
        )

    # Compare commonly predicted observations.

    shared = pairs.dropna(
        subset=["strict", "relaxed"]
    )

    for row in rows:

        n, mae, rmse = metrics(
            shared,
            row["method"]
        )

        row.update(
            shared_n=n,
            shared_MAE=mae,
            shared_RMSE=rmse
        )

    table = pd.DataFrame(rows)

    ranks = pd.DataFrame(
        logs,
        columns=[
            "method",
            "user_id",
            "rank",
            "neighbor_id",
            "target_cluster",
            "neighbor_cluster",
            "weight",
            "mcs",
            "overlap"
        ]
    )

    # Save comparison results.

    for name, df in [
        ("summary", table),
        ("pairs", pairs),
        ("neighbors", ranks)
    ]:

        df.to_csv(
            out / f"s3_boundary_cap{LIMIT}_{TAG}_{name}.csv",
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
        "Both successful:",
        len(shared)
    )

    print(
        "Only strict:",
        pairs.strict.count() - len(shared)
    )

    print(
        "Only relaxed:",
        pairs.relaxed.count() - len(shared)
    )

    print(
        "Neither:",
        pairs[
            ["strict", "relaxed"]
        ].isna().all(axis=1).sum()
    )

    print("\n===== Computational Analysis =====")

    global_comparisons = (
        len(targets) * (len(ratings) - 1)
    )

    strict_comparisons = rows[0]["comparisons"]

    relaxed_comparisons = rows[1]["comparisons"]

    strict_reduction = 100 * (
        1 - strict_comparisons / global_comparisons
    )

    relaxed_reduction = 100 * (
        1 - relaxed_comparisons / global_comparisons
    )

    print(
        "Global comparisons:",
        global_comparisons
    )

    print(
        "Strict comparisons:",
        strict_comparisons
    )

    print(
        "Relaxed comparisons:",
        relaxed_comparisons
    )

    print(
        f"Strict reduction: {strict_reduction:.4f}%"
    )

    print(
        f"Relaxed reduction: {relaxed_reduction:.4f}%"
    )

    print("\n===== Saved Results =====")

    print("Saved three boundary comparison files.")

    print("Boundary relaxation completed.")


if __name__ == "__main__":
    main()