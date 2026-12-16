"""
AIE425 - Intelligent Recommender Systems
Section 3 - Part 1 - Task 8

Author: Jomana Farag
Student ID: 222100462

Purpose:
    Implement within-cluster user-based collaborative
    filtering using mean-centered cosine similarity
    and significance weighting.

    Perform preliminary evaluation using validation data.
"""

import json
from math import fsum, sqrt, isclose

import pandas as pd

from utils.splitter import (
    get_project_root,
    build_sparse_dicts
)


# ============================================================
# 1. Experimental configuration
# ============================================================

# Selected number of clusters
K = 10

# Preliminary neighborhood size
TOP_K = 10

# Preliminary significance weighting threshold
BETA = 10


# ============================================================
# 2. Mean-centered cosine similarity
# ============================================================

def similarity(a, b, mean_a, mean_b):

    # Identify commonly rated books
    common = sorted(
        a.keys() & b.keys()
    )

    # Center common ratings using each user's
    # overall training mean
    x = [
        a[i] - mean_a
        for i in common
    ]

    y = [
        b[i] - mean_b
        for i in common
    ]

    # Calculate denominator manually
    norm = sqrt(
        fsum(t * t for t in x)
        *
        fsum(t * t for t in y)
    )

    # Undefined similarity
    # Covers no overlap and zero centered magnitude
    if norm == 0:
        return None, len(common)

    # Calculate numerator manually
    numerator = fsum(
        s * t
        for s, t in zip(x, y)
    )

    mcs = numerator / norm

    return mcs, len(common)


# ============================================================
# 3. Neighborhood selection
# ============================================================

def neighbors(
    u,
    pool,
    ratings,
    means,
    k,
    beta
):

    if k <= 0 or beta <= 0:
        raise ValueError(
            "k and beta must be positive."
        )

    ranked = []

    # Search only the supplied candidate pool
    for v in pool:

        # Exclude the target user
        if v == u:
            continue

        sim, n = similarity(
            ratings[u],
            ratings[v],
            means[u],
            means[v]
        )

        # Retain positive, defined similarities
        if sim is not None and sim > 0:

            # Significance weighting
            weight = sim * min(n, beta) / beta

            ranked.append(
                (v, weight, sim, n)
            )

    # Rank by descending discounted similarity
    # Resolve ties using ascending user ID
    ranked.sort(
        key=lambda row: (-row[1], row[0])
    )

    # Return up to k eligible neighbors
    return ranked[:k]


# ============================================================
# 4. Rating prediction
# ============================================================

def predict(
    u,
    book,
    chosen,
    ratings,
    means
):

    # Only selected neighbors who rated the book
    # can contribute to its prediction

    votes = [

        (
            w,
            ratings[v][book] - means[v]
        )

        for v, w, _, _ in chosen

        if book in ratings[v]
    ]

    # No contributing neighbors
    if not votes:
        return None, 0

    # Weighted sum of rating deviations
    numerator = fsum(
        w * d for w, d in votes
    )

    # All retained weights are positive
    denominator = fsum(
        w for w, _ in votes
    )

    adjustment = numerator / denominator

    prediction = means[u] + adjustment

    # Keep the original prediction without clipping
    return prediction, len(votes)


# ============================================================
# 5. Mathematical verification
# ============================================================

def self_test():

    # Small artificial example
    # Used only to verify the mathematical functions

    r = {

        1: {
            1: 5,
            2: 1,
            3: 3
        },

        2: {
            1: 5,
            2: 3,
            4: 1
        },

        3: {
            1: 1,
            2: 5
        },

        4: {
            1: 4,
            2: 4
        },

        5: {
            9: 3
        }
    }

    m = {
        u: fsum(a.values()) / len(a)
        for u, a in r.items()
    }

    chosen = neighbors(
        1,
        r,
        r,
        m,
        10,
        10
    )

    # Only user 2 should be selected
    assert [
        row[0] for row in chosen
    ] == [2]

    # Expected mean-centered cosine similarity
    assert isclose(
        chosen[0][2],
        1 / sqrt(2)
    )

    # Expected discounted similarity
    assert isclose(
        chosen[0][1],
        0.2 / sqrt(2)
    )

    # Expected prediction for book 4
    assert isclose(
        predict(
            1, 4, chosen, r, m
        )[0],
        1.0
    )

    # Book 9 has no contributing neighbor
    assert predict(
        1, 9, chosen, r, m
    ) == (None, 0)

    print("Mathematical checks passed")


# ============================================================
# 6. Main execution
# ============================================================

def main():

    print("\n===== Mathematical Verification =====")

    self_test()

    root = get_project_root()

    out = root / "results"

    # ========================================================
    # 7. Load existing experimental data
    # ========================================================

    train = pd.read_csv(
        root / "dataset" / "train_sub.csv"
    )

    val = pd.read_csv(
        root / "dataset" / "validation.csv"
    )

    labels = pd.read_csv(
        out / "s3_assignments_train_sub.csv"
    )

    groups = json.loads(
        (out / "target_users.json").read_text(
            encoding="utf-8"
        )
    )

    # Extract target user IDs from all activity tiers
    targets = [

        p["user_id"]

        for tier in groups.values()

        for p in tier
    ]

    # ========================================================
    # 8. Data integrity verification
    # ========================================================

    keys = [
        "user_id",
        "book_id"
    ]

    for df in (train, val):

        if (
            df.duplicated(keys).any()
            or df[keys].isna().any().any()
        ):

            raise ValueError(
                "Duplicate pair or missing ID."
            )

        if not df["rating"].between(1, 5).all():

            raise ValueError(
                "Invalid rating."
            )

    # Ensure no training-validation leakage
    if not train[keys].merge(
        val[keys],
        on=keys
    ).empty:

        raise ValueError(
            "Training and validation overlap."
        )

    # ========================================================
    # 9. Build sparse training dictionaries
    # ========================================================

    ratings, _ = build_sparse_dicts(train)

    # Calculate user means manually
    means = {

        u: fsum(a.values()) / len(a)

        for u, a in ratings.items()
    }

    # Verify the selected target users
    if (
        len(targets) != 30
        or len(set(targets)) != 30
        or not set(targets) <= ratings.keys()
    ):

        raise ValueError(
            "Check the target user list."
        )

    # ========================================================
    # 10. Load selected cluster memberships
    # ========================================================

    col = f"cluster_k{K}"

    cluster = labels.set_index(
        "user_id",
        verify_integrity=True
    )[col].to_dict()

    if (
        cluster.keys() != ratings.keys()
        or set(cluster.values()) != set(
            range(1, K + 1)
        )
    ):

        raise ValueError(
            "Assignments do not match training users or K."
        )

    # Create candidate pools for each cluster
    pools = {

        c: []

        for c in range(1, K + 1)
    }

    for u, c in cluster.items():

        pools[c].append(u)

    print("\n===== Input Summary =====")

    print("Training ratings:", len(train))
    print("Validation ratings:", len(val))
    print("Training users:", len(ratings))
    print("Target users:", len(targets))
    print("Number of clusters:", K)
    print("Neighborhood size:", TOP_K)
    print("Discount threshold:", BETA)

    print("Training-validation separation: PASS")
    print("Cluster membership validation: PASS")

    # ========================================================
    # 11. Extract target validation requests
    # ========================================================

    requests = val[
        val.user_id.isin(targets)
    ]

    rows = []
    links = []
    summary = []

    # ========================================================
    # 12. Within-cluster collaborative filtering
    # ========================================================

    for u in targets:

        # Identify target user's cluster
        c = cluster[u]

        # Find neighbors only within the same cluster
        chosen = neighbors(
            u,
            pools[c],
            ratings,
            means,
            TOP_K,
            BETA
        )

        # Store selected neighbor information
        for rank, (v, w, sim, n) in enumerate(
            chosen,
            1
        ):

            links.append(
                (
                    u,
                    c,
                    rank,
                    v,
                    n,
                    sim,
                    w
                )
            )

        # Obtain validation books for the current user
        books = requests[
            requests.user_id == u
        ]

        hits = 0

        # Generate predictions
        for row in books.itertuples(index=False):

            pred, count = predict(
                u,
                row.book_id,
                chosen,
                ratings,
                means
            )

            hits += int(pred is not None)

            rows.append(
                (
                    u,
                    c,
                    row.book_id,
                    row.rating,
                    pred,
                    count
                )
            )

        summary.append(
            (
                u,
                c,
                len(pools[c]) - 1,
                len(chosen),
                len(books),
                hits
            )
        )

    # ========================================================
    # 13. Build output tables
    # ========================================================

    stats = pd.DataFrame(

        summary,

        columns=[
            "user_id",
            "cluster",
            "candidates",
            "selected",
            "requested",
            "predicted"
        ]
    )

    predictions = pd.DataFrame(

        rows,

        columns=[
            "user_id",
            "cluster",
            "book_id",
            "actual",
            "prediction",
            "contributors"
        ]
    )

    ranking = pd.DataFrame(

        links,

        columns=[
            "user_id",
            "cluster",
            "rank",
            "neighbor_id",
            "overlap",
            "mcs",
            "weight"
        ]
    )

    # Verify all validation requests are preserved
    if len(rows) != len(requests) or not len(rows):

        raise ValueError(
            "Check validation requests."
        )

    # ========================================================
    # 14. Save preliminary validation results
    # ========================================================

    tag = (
        f"s3_cluster_K{K}_k{TOP_K}"
        f"_beta{BETA}_validation"
    )

    for name, frame in [

        ("users", stats),

        ("neighbors", ranking),

        ("predictions", predictions)

    ]:

        frame.to_csv(
            out / f"{tag}_{name}.csv",
            index=False
        )

    # ========================================================
    # 15. Display user-level results
    # ========================================================

    print("\n===== Cluster CF User Summary =====")

    print(
        stats.to_string(index=False)
    )

    # ========================================================
    # 16. Preliminary coverage
    # ========================================================

    print("\n===== Preliminary Validation Results =====")

    print(
        "Training ratings:",
        len(train)
    )

    print(
        "Training users:",
        len(ratings)
    )

    print(
        "Target users:",
        len(stats)
    )

    print(
        "Candidate comparisons:",
        stats.candidates.sum()
    )

    print(
        "Selected neighbors:",
        len(ranking)
    )

    print(
        "Successful predictions:",
        stats.predicted.sum()
    )

    print(
        "Requested predictions:",
        len(rows)
    )

    print(
        "Unavailable predictions:",
        len(rows) - stats.predicted.sum()
    )

    coverage = (
        100 * stats.predicted.sum() / len(rows)
    )

    print(
        f"Validation coverage: {coverage:.2f}%"
    )

    print("\n===== Saved Results =====")

    print("Saved three CSV files in results under", tag)

    print("Preliminary execution completed.")


if __name__ == "__main__":
    main()