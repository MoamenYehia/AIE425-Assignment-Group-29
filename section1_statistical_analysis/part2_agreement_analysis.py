"""
Author: Jomana Farag
Student ID: 222100462
Course: AIE425 - Intelligent Recommender Systems
Module: section1_statistical_analysis/part2_agreement_analysis.py

Purpose:
    Examine the relationship between raw cosine and Jaccard
    similarity and investigate rating agreement among users
    with limited relative overlap.
"""

import json

import pandas as pd

from utils.splitter import get_project_root, build_sparse_dicts


TOLERANCE = 1e-10
MINIMUM_COMMON_BOOKS = 2


def calculate_thresholds(valid_pairs):
    """Calculate quartile-based similarity thresholds."""

    return {
        "cosine_q3": float(
            valid_pairs["raw_cosine"].quantile(0.75)
        ),
        "jaccard_q1": float(
            valid_pairs["jaccard"].quantile(0.25)
        ),
        "jaccard_q3": float(
            valid_pairs["jaccard"].quantile(0.75)
        )
    }


def analyze_similarity_relationship(valid_pairs, thresholds):
    """Examine whether high cosine and high Jaccard coincide."""

    high_cosine = (
        valid_pairs["raw_cosine"] >= thresholds["cosine_q3"]
    )

    high_jaccard = (
        valid_pairs["jaccard"] >= thresholds["jaccard_q3"]
    )

    low_jaccard = (
        valid_pairs["jaccard"] <= thresholds["jaccard_q1"]
    )

    perfect_cosine = (
        (valid_pairs["raw_cosine"] - 1).abs() < TOLERANCE
    )

    high_cosine_count = int(high_cosine.sum())
    high_jaccard_count = int(high_jaccard.sum())

    both_high = int(
        (high_cosine & high_jaccard).sum()
    )

    high_cosine_low_jaccard = int(
        (high_cosine & low_jaccard).sum()
    )

    high_cosine_not_high_jaccard = int(
        (high_cosine & ~high_jaccard).sum()
    )

    high_jaccard_not_high_cosine = int(
        (high_jaccard & ~high_cosine).sum()
    )

    perfect_pairs = valid_pairs.loc[perfect_cosine]

    assert high_cosine_count > 0
    assert high_jaccard_count > 0

    summary = {
        "valid_comparisons": int(len(valid_pairs)),

        "high_cosine_count": high_cosine_count,

        "high_jaccard_count": high_jaccard_count,

        "both_high": both_high,

        "high_cosine_low_jaccard":
            high_cosine_low_jaccard,

        "high_cosine_not_high_jaccard":
            high_cosine_not_high_jaccard,

        "high_jaccard_not_high_cosine":
            high_jaccard_not_high_cosine,

        "percentage_high_cosine_with_high_jaccard":
            100 * both_high / high_cosine_count,

        "percentage_high_cosine_with_low_jaccard":
            100 * high_cosine_low_jaccard / high_cosine_count,

        "percentage_high_cosine_without_high_jaccard":
            100 * high_cosine_not_high_jaccard / high_cosine_count,

        "perfect_cosine_count":
            int(perfect_cosine.sum()),

        "perfect_cosine_low_jaccard":
            int((perfect_cosine & low_jaccard).sum()),

        "perfect_cosine_high_jaccard":
            int((perfect_cosine & high_jaccard).sum()),

        "perfect_cosine_min_jaccard":
            float(perfect_pairs["jaccard"].min()),

        "perfect_cosine_max_jaccard":
            float(perfect_pairs["jaccard"].max()),

        "perfect_cosine_mean_jaccard":
            float(perfect_pairs["jaccard"].mean())
    }

    return summary


def calculate_rating_agreement(pairs, user_ratings):
    """Compare actual ratings assigned to common books."""

    records = []

    for row in pairs.itertuples(index=False):

        u = row.target_user
        v = row.candidate_user

        ratings_u = user_ratings[u]
        ratings_v = user_ratings[v]

        common_books = sorted(
            ratings_u.keys() & ratings_v.keys()
        )

        common_count = len(common_books)

        assert common_count == row.common_count
        assert common_count > 0

        equal_ratings = 0
        absolute_difference = 0

        for book in common_books:

            ru = ratings_u[book]
            rv = ratings_v[book]

            if ru == rv:
                equal_ratings += 1

            absolute_difference += abs(ru - rv)

        agreement_ratio = equal_ratings / common_count

        mean_absolute_difference = (
            absolute_difference / common_count
        )

        records.append({
            "target_user": u,
            "candidate_user": v,
            "common_count": common_count,
            "raw_cosine": row.raw_cosine,
            "jaccard": row.jaccard,
            "equal_ratings": equal_ratings,
            "agreement_ratio": agreement_ratio,
            "mean_absolute_difference":
                mean_absolute_difference
        })

    return pd.DataFrame(records)


def analyze_exact_agreement(
    valid_pairs,
    user_ratings,
    thresholds
):
    """Identify exact agreement despite low relative overlap."""

    candidates = valid_pairs[
        (
            valid_pairs["common_count"]
            >= MINIMUM_COMMON_BOOKS
        )
        &
        (
            valid_pairs["jaccard"]
            <= thresholds["jaccard_q1"]
        )
    ].copy()

    if candidates.empty:
        raise ValueError("No eligible agreement comparisons.")

    agreement_df = calculate_rating_agreement(
        candidates,
        user_ratings
    )

    exact = agreement_df[
        agreement_df["agreement_ratio"] == 1
    ].copy()

    if exact.empty:
        raise ValueError("No exact agreement examples found.")

    exact = exact.sort_values(
        by=[
            "common_count",
            "jaccard",
            "target_user",
            "candidate_user"
        ],
        ascending=[False, True, True, True]
    ).reset_index(drop=True)

    distribution = (
        exact.groupby("common_count")
        .size()
        .reset_index(name="number_of_pairs")
    )

    summary = {
        "minimum_required_common_books":
            MINIMUM_COMMON_BOOKS,

        "eligible_low_jaccard_comparisons":
            int(len(agreement_df)),

        "exact_agreement_count":
            int(len(exact)),

        "exact_agreement_percentage":
            100 * len(exact) / len(agreement_df),

        "unique_target_users":
            int(exact["target_user"].nunique()),

        "minimum_common_books":
            int(exact["common_count"].min()),

        "maximum_common_books":
            int(exact["common_count"].max()),

        "mean_jaccard":
            float(exact["jaccard"].mean()),

        "mean_cosine":
            float(exact["raw_cosine"].mean()),

        "agreement_distribution": {
            str(row.common_count): int(row.number_of_pairs)
            for row in distribution.itertuples(index=False)
        }
    }

    return agreement_df, exact, distribution, summary


def analyze_selected_pairs(
    selected_pairs,
    user_ratings,
    thresholds
):
    """Evaluate rating agreement for the selected case studies."""

    agreement = calculate_rating_agreement(
        selected_pairs,
        user_ratings
    )

    selected_agreement = selected_pairs[
        [
            "case",
            "group",
            "target_user",
            "candidate_user"
        ]
    ].merge(
        agreement,
        on=["target_user", "candidate_user"],
        how="left",
        validate="one_to_one"
    )

    selected_agreement["agreement_percentage"] = (
        selected_agreement["agreement_ratio"] * 100
    )

    selected_agreement["low_jaccard"] = (
        selected_agreement["jaccard"]
        <= thresholds["jaccard_q1"]
    )

    selected_agreement["exact_agreement"] = (
        selected_agreement["agreement_ratio"] == 1
    )

    return selected_agreement


def validate_results(
    valid_pairs,
    thresholds,
    similarity_summary,
    agreement_df,
    exact,
    distribution,
    selected_agreement
):
    """Validate similarity classifications and rating agreement."""

    assert valid_pairs["raw_cosine"].notna().all()
    assert valid_pairs["jaccard"].notna().all()

    assert (valid_pairs["common_count"] > 0).all()

    assert (
        valid_pairs["raw_cosine"] <= 1 + TOLERANCE
    ).all()

    assert (valid_pairs["raw_cosine"] > 0).all()

    assert valid_pairs["jaccard"].between(0, 1).all()

    assert (
        thresholds["jaccard_q1"]
        < thresholds["jaccard_q3"]
    )

    # Task 6 validation
    assert (
        similarity_summary["both_high"]
        + similarity_summary["high_cosine_not_high_jaccard"]
        == similarity_summary["high_cosine_count"]
    )

    assert (
        similarity_summary["both_high"]
        + similarity_summary["high_jaccard_not_high_cosine"]
        == similarity_summary["high_jaccard_count"]
    )

    assert (
        similarity_summary["high_cosine_low_jaccard"]
        <= similarity_summary["high_cosine_not_high_jaccard"]
    )

    assert (
        similarity_summary["high_cosine_low_jaccard"] > 0
    )

    assert abs(
        similarity_summary[
            "percentage_high_cosine_with_high_jaccard"
        ]
        + similarity_summary[
            "percentage_high_cosine_without_high_jaccard"
        ]
        - 100
    ) < TOLERANCE

    print("Task 6 validation: PASS")

    # Task 7 validation
    assert agreement_df["agreement_ratio"].between(0, 1).all()

    assert (
        agreement_df["mean_absolute_difference"] >= 0
    ).all()

    assert (
        agreement_df["common_count"]
        >= MINIMUM_COMMON_BOOKS
    ).all()

    assert (
        agreement_df["jaccard"]
        <= thresholds["jaccard_q1"]
    ).all()

    assert (
        agreement_df["equal_ratings"]
        <= agreement_df["common_count"]
    ).all()

    assert (
        exact["equal_ratings"] == exact["common_count"]
    ).all()

    assert (
        exact["mean_absolute_difference"] == 0
    ).all()

    assert (
        (exact["raw_cosine"] - 1).abs() < TOLERANCE
    ).all()

    assert (
        distribution["number_of_pairs"].sum() == len(exact)
    )

    assert not exact.duplicated(
        ["target_user", "candidate_user"]
    ).any()

    print("Task 7 validation: PASS")

    # Selected case studies validation
    assert len(selected_agreement) == 10

    assert selected_agreement["case"].nunique() == 5

    assert (
        selected_agreement["group"] == "low"
    ).sum() == 5

    assert (
        selected_agreement["group"] == "high"
    ).sum() == 5

    assert (
        selected_agreement["agreement_ratio"]
        .between(0, 1)
        .all()
    )

    assert not selected_agreement.isna().any().any()

    print("Selected pair agreement validation: PASS")


def main():

    root = get_project_root()

    dataset_dir = root / "dataset"
    results_dir = root / "results"

    # Load previously calculated similarity results
    pairs = pd.read_csv(
        results_dir / "s1_corating_statistics.csv"
    )

    selected_pairs = pd.read_csv(
        results_dir / "s1_selected_pairs.csv"
    )

    # Use training data only
    ratings = pd.read_csv(
        dataset_dir / "train_sub.csv"
    )

    user_ratings, _ = build_sparse_dicts(ratings)

    # Validate input comparisons
    assert not pairs.duplicated(
        ["target_user", "candidate_user"]
    ).any()

    assert (
        pairs["target_user"] != pairs["candidate_user"]
    ).all()

    assert (
        pairs["raw_cosine"].isna()
        == (pairs["common_count"] == 0)
    ).all()

    assert pairs["jaccard"].notna().all()

    valid_pairs = pairs.dropna(
        subset=["raw_cosine", "jaccard"]
    ).copy()

    print("===== Input Data Summary =====")
    print("Total comparisons:", len(pairs))
    print("Valid comparisons:", len(valid_pairs))

    print(
        "Excluded comparisons:",
        len(pairs) - len(valid_pairs)
    )

    # Calculate thresholds from valid comparisons
    thresholds = calculate_thresholds(valid_pairs)

    print("\n===== Similarity Thresholds =====")

    print(
        json.dumps(
            thresholds,
            indent=4
        )
    )

    # Task 6
    similarity_summary = analyze_similarity_relationship(
        valid_pairs,
        thresholds
    )

    print("\n===== Task 6: Cosine vs Jaccard =====")

    print(
        json.dumps(
            similarity_summary,
            indent=4
        )
    )

    # Task 7
    (
        agreement_df,
        exact,
        distribution,
        agreement_summary
    ) = analyze_exact_agreement(
        valid_pairs,
        user_ratings,
        thresholds
    )

    print("\n===== Task 7: Rating Agreement =====")

    print(
        json.dumps(
            agreement_summary,
            indent=4
        )
    )

    print("\n===== Exact Agreement Distribution =====")

    print(distribution.to_string(index=False))

    print("\n===== Exact Agreement Examples =====")

    print(
        exact.head(10)
        .round(6)
        .to_string(index=False)
    )

    # Evaluate the original five low-overlap and
    # five high-overlap comparisons
    selected_agreement = analyze_selected_pairs(
        selected_pairs,
        user_ratings,
        thresholds
    )

    print("\n===== Selected Pair Agreement =====")

    print(
        selected_agreement[
            [
                "case",
                "group",
                "target_user",
                "candidate_user",
                "common_count",
                "raw_cosine",
                "jaccard",
                "agreement_percentage",
                "mean_absolute_difference"
            ]
        ].round(6).to_string(index=False)
    )

    # Validate before saving
    print("\n===== Final Validation =====")

    validate_results(
        valid_pairs,
        thresholds,
        similarity_summary,
        agreement_df,
        exact,
        distribution,
        selected_agreement
    )

    # Save numerical findings
    findings = {
        "total_comparisons": int(len(pairs)),

        "valid_comparisons": int(len(valid_pairs)),

        "excluded_comparisons":
            int(len(pairs) - len(valid_pairs)),

        "thresholds": thresholds,

        "similarity_relationship": similarity_summary,

        "rating_agreement": agreement_summary
    }

    with open(
        results_dir / "s1_agreement_findings.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            findings,
            file,
            indent=4,
            allow_nan=False
        )

    # Save exact agreement evidence
    exact.to_csv(
        results_dir / "s1_exact_agreement_pairs.csv",
        index=False
    )

    # Save agreement analysis for selected examples
    selected_agreement.to_csv(
        results_dir / "s1_selected_pair_agreement.csv",
        index=False
    )

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()