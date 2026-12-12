"""
Author: Jomana Farag
Student ID: 222100462
Course: AIE425 - Intelligent Recommender Systems
Module: section1_statistical_analysis/part2_corating_reliability.py
Purpose: Investigates co-rating overlap and the reliability
         of raw cosine and Jaccard similarity between users.
"""

import json
from math import sqrt
from random import Random

import pandas as pd

from utils.splitter import get_project_root, build_sparse_dicts


SEED = 425
TOL = 1e-10


def raw_cosine(ratings_u, ratings_v, common_books):
    """Calculate raw cosine similarity using co-rated books only."""

    if not common_books:
        return None

    numerator = 0
    sum_u = 0
    sum_v = 0

    for book in common_books:
        ru = ratings_u[book]
        rv = ratings_v[book]

        numerator += ru * rv
        sum_u += ru ** 2
        sum_v += rv ** 2

    denominator = sqrt(sum_u) * sqrt(sum_v)

    if denominator == 0:
        return None

    return numerator / denominator


def jaccard_similarity(target_count, candidate_count, common_count):
    """Calculate Jaccard similarity between two rated-book sets."""

    union_count = target_count + candidate_count - common_count

    if union_count == 0:
        return None

    return common_count / union_count


def calculate_corating_overlap(target_users, user_ratings):
    """Calculate co-rating counts, raw cosine and Jaccard similarity."""

    records = []

    for target in target_users:
        target_books = user_ratings[target].keys()

        for candidate in user_ratings:

            if target == candidate:
                continue

            candidate_books = user_ratings[candidate].keys()

            common_books = target_books & candidate_books

            cosine = raw_cosine(
                user_ratings[target],
                user_ratings[candidate],
                common_books
            )

            jaccard = jaccard_similarity(
                len(target_books),
                len(candidate_books),
                len(common_books)
            )

            records.append({
                "target_user": target,
                "candidate_user": candidate,
                "common_count": len(common_books),
                "raw_cosine": cosine,
                "target_count": len(target_books),
                "candidate_count": len(candidate_books),
                "jaccard": jaccard
            })

    return pd.DataFrame(records)


def validate_results(df, targets, user_ratings):
    """Validate the comparison structure and similarity calculations."""

    users = set(user_ratings)

    expected_pairs = len(targets) * (len(users) - 1)

    assert len(df) == expected_pairs
    assert set(df["target_user"]) == set(targets)

    assert not df.duplicated(
        ["target_user", "candidate_user"]
    ).any()

    for target, group in df.groupby("target_user"):
        assert set(group["candidate_user"]) == users - {target}

    print("Comparison structure validation: PASS")

    # Validate raw cosine similarity
    common_count = df["common_count"]
    cosine = df["raw_cosine"]

    assert (common_count >= 0).all()
    assert cosine.isna().equals(common_count == 0)
    assert (cosine.dropna() > 0).all()
    assert (cosine.dropna() <= 1 + TOL).all()

    single_overlap = cosine[common_count == 1]

    assert ((single_overlap - 1).abs() < TOL).all()

    print("Raw cosine validation: PASS")

    # Validate Jaccard similarity
    assert df["jaccard"].notna().all()
    assert df["jaccard"].between(0, 1).all()
    assert (df["jaccard"] == 0).equals(common_count == 0)

    # Independently verify Jaccard using direct set operations
    for row in df.itertuples(index=False):

        target_books = user_ratings[row.target_user].keys()
        candidate_books = user_ratings[row.candidate_user].keys()

        intersection = target_books & candidate_books
        union = target_books | candidate_books

        expected_jaccard = len(intersection) / len(union)

        assert row.target_count == len(target_books)
        assert row.candidate_count == len(candidate_books)
        assert row.common_count == len(intersection)
        assert abs(row.jaccard - expected_jaccard) < TOL

    print("Jaccard validation: PASS")


def select_examples(df):
    """Select five low-overlap and five high-overlap user pairs."""

    # Determine thresholds from the observed distributions
    low_limit = df["common_count"].quantile(0.25)
    high_limit = df["common_count"].quantile(0.75)

    cosine_limit = df["raw_cosine"].dropna().quantile(0.75)

    # Single-book cases are analyzed separately
    low = df[
        df["common_count"].between(2, low_limit)
        & (df["raw_cosine"] >= cosine_limit)
    ]

    high = df[
        df["common_count"] >= high_limit
    ]

    # Find targets with candidates in both groups
    eligible = sorted(
        set(low["target_user"]) & set(high["target_user"])
    )

    rng = Random(SEED)
    rng.shuffle(eligible)

    rows = []
    used_pairs = set()

    for target in eligible:

        small = low[
            low["target_user"] == target
        ].sort_values("candidate_user")

        large = high[
            high["target_user"] == target
        ].sort_values(
            ["common_count", "candidate_user"],
            ascending=[False, True]
        )

        # Avoid selecting the same pair in reverse order
        small_candidates = []

        for row in small.itertuples(index=False):
            if (row.candidate_user, target) not in used_pairs:
                small_candidates.append(row)

        large_candidates = []

        for row in large.itertuples(index=False):
            if (row.candidate_user, target) not in used_pairs:
                large_candidates.append(row)

        if not small_candidates or not large_candidates:
            continue

        # Select a reproducible low-overlap example
        first = rng.choice(small_candidates)

        # Select the candidate with the largest available overlap
        second = large_candidates[0]

        case = len(rows) // 2 + 1

        for label, pair in [("low", first), ("high", second)]:

            rows.append({
                "case": case,
                "group": label,
                **pair._asdict()
            })

            used_pairs.add((target, pair.candidate_user))

        if len(rows) == 10:
            break

    if len(rows) != 10:
        raise ValueError(
            "Fewer than five matched cases meet the selection criteria."
        )

    examples = pd.DataFrame(rows)

    # Validate selected examples
    small = examples[
        examples["group"] == "low"
    ].set_index("case")

    large = examples[
        examples["group"] == "high"
    ].set_index("case")

    assert len(small) == 5
    assert len(large) == 5
    assert small["target_user"].nunique() == 5

    assert small["target_user"].equals(
        large["target_user"]
    )

    assert small["common_count"].between(
        2, low_limit
    ).all()

    assert (small["raw_cosine"] >= cosine_limit).all()
    assert (large["common_count"] >= high_limit).all()

    assert (
        large["common_count"] > small["common_count"]
    ).all()

    unique_pairs = {
        frozenset(pair) for pair in used_pairs
    }

    assert len(unique_pairs) == 10

    thresholds = {
        "seed": SEED,
        "overlap_q1": float(low_limit),
        "overlap_q3": float(high_limit),
        "cosine_q3": float(cosine_limit),
        "minimum_example_overlap": 2,
        "eligible_targets": len(eligible)
    }

    return examples, thresholds


def main():

    root = get_project_root()

    dataset_dir = root / "dataset"
    results_dir = root / "results"

    results_dir.mkdir(parents=True, exist_ok=True)

    # Load training ratings
    ratings = pd.read_csv(dataset_dir / "train_sub.csv")

    # Load the selected target users
    with open(
        results_dir / "target_users.json",
        "r",
        encoding="utf-8"
    ) as file:
        target_groups = json.load(file)

    target_users = []

    for group in target_groups.values():
        for user in group:
            target_users.append(user["user_id"])

    # Build sparse rating dictionaries
    user_ratings, item_ratings = build_sparse_dicts(ratings)

    print("===== Data Loading Summary =====")
    print("Training ratings:", len(ratings))
    print("Users:", len(user_ratings))
    print("Books:", len(item_ratings))
    print("Target users:", len(target_users))
    print("Unique target users:", len(set(target_users)))

    assert len(target_users) == 30
    assert len(set(target_users)) == 30
    assert set(target_users).issubset(user_ratings)

    # Calculate co-rating overlap and similarities
    overlap_df = calculate_corating_overlap(
        target_users,
        user_ratings
    )

    print("\n===== Co-Rating Overlap Summary =====")

    print("Total comparisons:", len(overlap_df))
    print("Minimum overlap:", overlap_df["common_count"].min())
    print("Maximum overlap:", overlap_df["common_count"].max())

    print("Average overlap:",
          round(overlap_df["common_count"].mean(), 2))

    print("Median overlap:",
          overlap_df["common_count"].median())

    zero_overlap = (overlap_df["common_count"] == 0).sum()

    print("Pairs with zero overlap:", zero_overlap)

    print("Pairs with common ratings:",
          len(overlap_df) - zero_overlap)

    # Validate calculations
    print("\n===== Validation Checks =====")

    validate_results(
        overlap_df,
        target_users,
        user_ratings
    )

    # Save co-rating counts
    overlap_df[[
        "target_user",
        "candidate_user",
        "common_count"
    ]].to_csv(
        results_dir / "s1_corating_overlap.csv",
        index=False
    )

    # Save raw cosine results
    overlap_df[[
        "target_user",
        "candidate_user",
        "common_count",
        "raw_cosine"
    ]].to_csv(
        results_dir / "s1_raw_cosine.csv",
        index=False
    )

    # Save combined similarity results
    overlap_df.to_csv(
        results_dir / "s1_corating_statistics.csv",
        index=False
    )

    # Calculate statistical summaries
    statistics = overlap_df[[
        "common_count",
        "raw_cosine",
        "jaccard"
    ]].describe()

    print("\n===== Statistical Summary =====")
    print(statistics.round(6).to_string())

    statistics.to_csv(
        results_dir / "s1_corating_summary.csv",
        index_label="statistic"
    )

    # Save overlap frequency distribution
    frequencies = (
        overlap_df["common_count"]
        .value_counts()
        .sort_index()
    )

    frequencies.to_csv(
        results_dir / "s1_overlap_distribution.csv",
        index_label="common_count",
        header=["comparisons"]
    )

    # Analyze defined and perfect cosine similarities
    valid = overlap_df.dropna(subset=["raw_cosine"])

    perfect = valid[
        (valid["raw_cosine"] - 1).abs() < TOL
    ]

    summary = {
        "total_comparisons": len(overlap_df),
        "zero_overlap": int(zero_overlap),
        "valid_cosines": len(valid),

        "undefined_cosines": int(
            overlap_df["raw_cosine"].isna().sum()
        ),

        "undefined_jaccard": int(
            overlap_df["jaccard"].isna().sum()
        ),

        "single_overlap": int(
            (overlap_df["common_count"] == 1).sum()
        ),

        "perfect_single": int(
            (perfect["common_count"] == 1).sum()
        ),

        "perfect_cosine": len(perfect),

        "perfect_multiple": int(
            (perfect["common_count"] > 1).sum()
        ),

        "matched_mean_cosine": float(
            valid["raw_cosine"].mean()
        ),

        "matched_mean_jaccard": float(
            valid["jaccard"].mean()
        )
    }

    # Examine relative overlap for perfect cosine pairs
    for limit in [0.01, 0.05, 0.08]:

        summary[f"perfect_jaccard_below_{limit}"] = int(
            (perfect["jaccard"] < limit).sum()
        )

    for metric in ["min", "max", "mean", "median"]:

        summary[f"perfect_jaccard_{metric}"] = float(
            perfect["jaccard"].agg(metric)
        )

    # Select five low-overlap and five high-overlap pairs
    examples, thresholds = select_examples(overlap_df)

    summary.update(thresholds)

    # Save numerical findings and selection thresholds
    with open(
        results_dir / "s1_corating_findings.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4, allow_nan=False)

    print("\n===== Findings and Selection Thresholds =====")
    print(json.dumps(summary, indent=4))

    # Save the actual common ratings for each selected pair
    evidence = []

    for pair in examples.itertuples(index=False):

        target_ratings = user_ratings[pair.target_user]
        candidate_ratings = user_ratings[pair.candidate_user]

        common_books = (
            target_ratings.keys() & candidate_ratings.keys()
        )

        for book in sorted(common_books):

            evidence.append({
                "case": pair.case,
                "group": pair.group,
                "target_user": pair.target_user,
                "candidate_user": pair.candidate_user,
                "book_id": book,
                "target_rating": target_ratings[book],
                "candidate_rating": candidate_ratings[book]
            })

    details = pd.DataFrame(evidence)

    # Verify that the saved evidence matches the overlap counts
    counts = details.groupby(
        ["case", "group"]
    ).size().sort_index()

    expected = examples.set_index(
        ["case", "group"]
    )["common_count"].sort_index()

    assert counts.equals(expected)

    # Save selected user pairs
    examples.to_csv(
        results_dir / "s1_selected_pairs.csv",
        index=False
    )

    # Save supporting rating details
    details.to_csv(
        results_dir / "s1_selected_pair_ratings.csv",
        index=False
    )

    print("\n===== Selected User Pairs =====")
    print(examples.round(6).to_string(index=False))

    print("\nPair selection and evidence counts: PASS")
    print("Results saved successfully.")


if __name__ == "__main__":
    main()