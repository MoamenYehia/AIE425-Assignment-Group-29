"""AIE425 - Intelligent Recommender Systems
Section 3 Part 4 - Final Engineering Decision
Author: Jomana Farag
Student ID: 222100462

Run from the project root using
python -m section3_clustering_cf.complexity.final_decision

Compare saved test predictions without fitting or tuning any model.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
KEY = ["user_id", "book_id"]
METHODS = ["global", "item", "strict", "relaxed"]
COMPARE = "s3_compare_K10_k40_beta10_test"
BOUNDARY = "s3_boundary_cap5_K10_k40_beta10_test"


def read_json(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_predictions():
    groups = read_json("target_users.json")
    users = [u["user_id"] for group in groups.values() for u in group]
    check(len(users) == len(set(users)) == 30, "Check target users")
    test = pd.read_csv(ROOT / "dataset" / "test.csv")
    test = test[test.user_id.isin(users)].set_index(KEY, verify_integrity=True)
    check(set(test.index.get_level_values(0)) == set(users), "Missing test users")
    pairs = test[["rating"]].rename(columns={"rating": "actual"}).copy()

    def align(name, complete):
        data = pd.read_csv(OUT / name).set_index(KEY, verify_integrity=True)
        check(data.index.isin(test.index).all(), "Unexpected pair in " + name)
        if complete:
            check(len(data) == len(test), "Missing requests in " + name)
        check(data.actual.eq(test.rating.reindex(data.index)).all(),
              "Actual ratings disagree in " + name)
        return data.reindex(test.index)

    # Section 2 lists successful predictions. Missing predictions stay missing.
    user = align("s2_p1_mcs_beta10_k40_test_predictions.csv", False)
    item = align("s2_p2_item_cf_predictions.csv", False)
    comparison = align(COMPARE + "_pairs.csv", True)
    boundary = align(BOUNDARY + "_pairs.csv", True)
    check(np.allclose(comparison["global"], user.user_cf_pred,
                      equal_nan=True, atol=1e-10, rtol=0), "Global CF mismatch")
    check(np.allclose(comparison.cluster, boundary.strict,
                      equal_nan=True, atol=1e-10, rtol=0), "Strict CF mismatch")
    pairs["global"] = comparison["global"]
    pairs["item"] = item.item_cf_pred
    pairs[["strict", "relaxed"]] = boundary[["strict", "relaxed"]]
    for method in METHODS:
        check(pairs[method].dropna().between(1, 5).all(), "Invalid " + method)
    pairs["shared"] = pairs[METHODS].notna().all(axis=1)
    check(pairs.shared.any(), "No common predictions")
    return pairs


def errors(values):
    return values.abs().mean(), np.sqrt((values ** 2).mean())


def compare(pairs):
    config = read_json("s2_p1_final_test_baseline.json")
    check((config["best_similarity_method"], config["best_beta"], config["best_k"])
          == ("MCS", 10, 40), "Section 2 baseline changed. Recheck Section 3.")
    item = read_json("s2_p2_item_cf_test_results.json")
    check((item["beta"], item["k"]) == (40, 40), "Item configuration changed")
    global_result = pd.read_csv(OUT / (COMPARE + "_summary.csv")).set_index("method")
    boundary = pd.read_csv(OUT / (BOUNDARY + "_summary.csv")).set_index("method")
    times = pd.read_csv(OUT / "s3_p3_offline_vs_online.csv").set_index("method")
    counts = pd.read_csv(OUT / "s3_p3_pairwise_comparisons.csv").set_index("method")
    train = pd.read_csv(ROOT / "dataset" / "train_full.csv")
    books = train.book_id.nunique()
    users = train.user_id.nunique()
    labels = pd.read_csv(OUT / "s3_assignments_train_full.csv")
    sizes = labels.cluster_k10.value_counts()
    check(len(sizes) == 10 and sizes.sum() == users, "Check K=10 sizes")
    unique = {
        "global": users * (users - 1) // 2,
        "strict": int((sizes * (sizes - 1) // 2).sum()),
        "relaxed": int(counts.loc["relaxed_boundary_K10_unique_pairs", "unique_pairs"]),
        "item": books * (books - 1) // 2,
    }
    check(unique["global"] == counts.loc["global_user_cf", "unique_pairs"]
          and unique["strict"] == counts.loc["strict_cluster_K10", "unique_pairs"],
          "Comparison counts disagree")
    # Dense matrix reference from Part 3. For relaxed CF, store dense
    # within-cluster blocks plus one value per distinct external pair.
    blocks = int((sizes ** 2).sum())
    entries = {"global": users ** 2, "item": books ** 2, "strict": blocks,
               "relaxed": blocks + unique["relaxed"] - unique["strict"]}
    limitations = {
        "global": "Searches every other training user per target.",
        "item": "Building the item matrix is expensive and needs refreshes.",
        "strict": "Excludes similar users outside the assigned cluster.",
        "relaxed": "Extra search cost and only one alternative cluster.",
    }
    rows = []
    for method in METHODS:
        delta = pairs[method] - pairs.actual
        mae, rmse = errors(delta.dropna())
        common_mae, common_rmse = errors(delta[pairs.shared])
        if method == "item":
            expected = [item["test_predicted_pairs"], item["test_MAE"], item["test_RMSE"]]
            offline = item["sim_matrix_time_sec"]
            online = item["prediction_time_sec"]
            # The item model looks up previously computed similarities.
            offline_checks, online_checks = unique[method], 0
            timing = "Section 2 single run"
        else:
            saved = global_result.loc["global"] if method == "global" else boundary.loc[method]
            expected = [saved.success, saved.MAE, saved.RMSE]
            offline = times.loc[method, "offline_s"]
            online = times.loc[method, "online_total_s"]
            offline_checks, online_checks = 0, int(saved.comparisons)
            timing = "Section 3 median of five runs"
        check(np.allclose([delta.count(), mae, rmse], expected, atol=1e-9, rtol=0),
              "Saved metrics disagree for " + method)
        # Same hypothetical storage policy for all four methods. Count one
        # float64 per distinct candidate pair, excluding indexes and overhead.
        rows.append(dict(
            method=method, similarity="Adjusted cosine" if method == "item" else "MCS",
            beta=40 if method == "item" else 10, k=40,
            K_clusters=10 if method in ("strict", "relaxed") else None,
            external_cap=5 if method == "relaxed" else 0,
            requests=len(pairs), predicted=delta.count(),
            coverage_pct=100 * delta.count() / len(pairs), MAE=mae, RMSE=rmse,
            shared_n=pairs.shared.sum(), shared_MAE=common_mae, shared_RMSE=common_rmse,
            offline_similarity_checks=offline_checks, online_similarity_checks=online_checks,
            centroid_checks=int(boundary.loc["relaxed", "centroid_checks"]) if method == "relaxed" else 0,
            offline_s=offline, online_s=online, first_batch_s=offline + online,
            timing_source=timing, all_unique_candidate_pairs=unique[method],
            packed_similarity_MiB=unique[method] * 8 / 2**20,
            dense_or_hybrid_MiB=entries[method] * 8 / 2**20,
            storage_model={"global": "dense users", "item": "dense items",
                           "strict": "dense cluster blocks",
                           "relaxed": "dense blocks plus unique external scores"}[method],
            limitation=limitations[method]))
    return pd.DataFrame(rows).set_index("method")


def main():
    pairs = load_predictions()
    table = compare(pairs)
    print(table[["predicted", "coverage_pct", "MAE", "RMSE", "shared_n",
                 "shared_MAE", "shared_RMSE", "offline_s", "online_s",
                 "packed_similarity_MiB"]].round(5).to_string())
    print("Memory assumes one float64 per unique pair. It excludes runtime overhead.")
    print("Timing sources differ. First-batch time sums the recorded stages only.")
    pairs.to_csv(OUT / "s3_p4_test_pairs.csv")
    table.to_csv(OUT / "s3_p4_comparison.csv")
    # Decision for a service able to precompute and reuse item similarities.
    # Check the supporting evidence again if the input files change.
    if (table.coverage_pct.idxmax() == "item" and table.shared_MAE.idxmin() == "item"
            and table.shared_RMSE.idxmin() == "item"):
        print("Recommendation for repeated batches with offline preparation: global item CF.")
        print("It covers the most requests and has the lowest common-pair MAE and RMSE.")
    else:
        print("The evidence changed. Review the recommendation.")
    print("Lowest recorded first-batch cost:", table.first_batch_s.idxmin())
    print("Saved s3_p4_comparison.csv and s3_p4_test_pairs.csv")


if __name__ == "__main__":
    main()
