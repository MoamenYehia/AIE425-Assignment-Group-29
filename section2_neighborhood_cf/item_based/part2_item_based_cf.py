"""
Author: Moamen Yehia
Student ID: 222101702
Course: AIE425 - Intelligent Recommender Systems
Module: section2_neighborhood_cf/item_based/part2_item_based_cf.py
Purpose: Complete Item-Based CF (Adjusted Cosine, Lecture 7 Slides 7 & 15):
         - 20 target items (10 popular + 10 infrequently rated)
         - Top-10 similar items before & after discounting (beta = 5, 10, 20, 40)
         - Deterministic tie-breaking: (-similarity, book_id)
         - Popular vs. infrequent item discounting impact analysis
         - 3-metric selection (MAE, RMSE, Coverage >= 90%)
         - Identical-pair comparison & deep root-cause disagreement analysis vs. User-Based CF
"""

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd


def get_project_root() -> Path:
    current = Path(__file__).resolve().parent
    for parent in [current, *current.parents]:
        if (parent / "dataset").exists():
            return parent
    raise FileNotFoundError("Could not find project root containing 'dataset/'")


def load_target_user_ids(results_dir: Path) -> list:
    with open(results_dir / "target_users.json", "r", encoding="utf-8") as f:
        target_data = json.load(f)
    return [
        int(user["user_id"])
        for group in ["low_activity", "medium_activity", "high_activity"]
        for user in target_data[group]
    ]


def build_rating_matrix(train_df: pd.DataFrame):
    users = sorted(train_df["user_id"].unique())
    books = sorted(train_df["book_id"].unique())

    user_to_idx = {u: i for i, u in enumerate(users)}
    book_to_idx = {b: j for j, b in enumerate(books)}

    R = np.full((len(users), len(books)), np.nan, dtype=np.float64)
    u_idx = train_df["user_id"].map(user_to_idx).to_numpy()
    b_idx = train_df["book_id"].map(book_to_idx).to_numpy()
    R[u_idx, b_idx] = train_df["rating"].to_numpy()

    return R, users, books, user_to_idx, book_to_idx


def compute_item_similarity_and_overlaps(R: np.ndarray):
    """
    Computes UNDISCOUNTED Adjusted Cosine Similarity matrix S (items x items)
    and common-rater count matrix C (items x items) (Lecture 7, Slide 6).
    """
    num_items = R.shape[1]
    user_means = np.nanmean(R, axis=1, keepdims=True)
    R_centered = R - user_means

    S = np.full((num_items, num_items), np.nan, dtype=np.float64)
    C = np.zeros((num_items, num_items), dtype=np.int32)

    for i in range(num_items):
        col_i = R_centered[:, i]
        rated_i = ~np.isnan(col_i)

        for j in range(i + 1, num_items):
            col_j = R_centered[:, j]
            common = rated_i & (~np.isnan(col_j))
            n_common = int(np.sum(common))
            if n_common == 0:
                continue

            C[i, j] = n_common
            C[j, i] = n_common

            vi = col_i[common]
            vj = col_j[common]
            denom = np.sqrt(np.sum(vi ** 2)) * np.sqrt(np.sum(vj ** 2))
            if denom > 0:
                sim = np.sum(vi * vj) / denom
                S[i, j] = sim
                S[j, i] = sim

    return S, C


def apply_item_discount(S: np.ndarray, C: np.ndarray, beta) -> np.ndarray:
    """Applies Significance Weighting to item similarity matrix if beta is not None."""
    if beta is None:
        return S.copy()
    return S * (np.minimum(C, beta) / float(beta))


def get_top_k_positive_items(S: np.ndarray, C: np.ndarray, item_idx: int, books: list, k: int = 10) -> list:
    """
    Returns Top-k positively similar (book_id, sim, common_raters)
    sorted deterministically by (-similarity, book_id).
    """
    sims = S[item_idx]
    valid = np.where((~np.isnan(sims)) & (sims > 0))[0]
    top_idx = sorted(
        valid,
        key=lambda j: (-float(sims[j]), int(books[j])),
    )[:k]
    return [
        {
            "book_id": int(books[j]),
            "similarity": float(sims[j]),
            "common_raters": int(C[item_idx, j]),
        }
        for j in top_idx
    ]


def select_20_target_items(train_df: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """
    Selects 20 target items:
    - 10 popular items (highest rating count in train_df)
    - 10 infrequently rated items (lowest rating count >= 10 in train_df)
    """
    counts = train_df.groupby("book_id").agg(
        rating_count=("rating", "count"),
        mean_rating=("rating", "mean"),
    ).reset_index()

    counts_sorted = counts.sort_values(by=["rating_count", "book_id"], ascending=[False, True])
    popular = counts_sorted.head(10).copy()
    popular["item_group"] = "popular"

    eligible_low = counts_sorted[counts_sorted["rating_count"] >= 10]
    infrequent = eligible_low.tail(10).copy()
    infrequent["item_group"] = "infrequent"

    target_items = pd.concat([popular, infrequent], ignore_index=True)
    target_items.to_csv(results_dir / "s2_p2_target_items_20.csv", index=False)

    print("\n=== SELECTED 20 TARGET ITEMS (10 POPULAR + 10 INFREQUENT) ===")
    print(target_items.to_string(index=False))
    return target_items


def analyze_top10_items_and_discounting(
    S_raw: np.ndarray,
    C: np.ndarray,
    books: list,
    b2idx: dict,
    target_items_df: pd.DataFrame,
    results_dir: Path,
    betas=(5, 10, 20, 40),
    k: int = 10,
):
    """Saves Top-10 similar items BEFORE and AFTER discounting + stability analysis."""
    top10_output = {}
    stability_rows = []

    for row in target_items_df.itertuples(index=False):
        bid = int(row.book_id)
        group = row.item_group
        r_count = int(row.rating_count)
        i_idx = b2idx[bid]

        base_top = get_top_k_positive_items(S_raw, C, i_idx, books, k=k)
        base_ids = {x["book_id"] for x in base_top}

        item_record = {
            "item_group": group,
            "rating_count": r_count,
            "undiscounted_top10": base_top,
            "discounted_top10": {},
        }

        for beta in betas:
            S_b = apply_item_discount(S_raw, C, beta)
            disc_top = get_top_k_positive_items(S_b, C, i_idx, books, k=k)
            disc_ids = {x["book_id"] for x in disc_top}

            replaced = len(base_ids - disc_ids)
            item_record["discounted_top10"][f"beta_{beta}"] = disc_top

            stability_rows.append({
                "book_id": bid,
                "item_group": group,
                "rating_count": r_count,
                "beta": beta,
                "neighbors_replaced_out_of_10": replaced,
                "pct_neighbors_replaced": (replaced / k) * 100.0,
                "avg_common_raters_before": float(np.mean([x["common_raters"] for x in base_top])) if base_top else 0.0,
                "avg_common_raters_after": float(np.mean([x["common_raters"] for x in disc_top])) if disc_top else 0.0,
            })

        top10_output[str(bid)] = item_record

    with open(results_dir / "s2_p2_target_items_top10_before_after.json", "w", encoding="utf-8") as f:
        json.dump(top10_output, f, indent=2)

    df_stab = pd.DataFrame(stability_rows)
    df_stab.to_csv(results_dir / "s2_p2_item_neighbor_stability_20items.csv", index=False)

    summary = df_stab.groupby(["item_group", "beta"]).agg(
        avg_replaced=("neighbors_replaced_out_of_10", "mean"),
        avg_pct_replaced=("pct_neighbors_replaced", "mean"),
        avg_common_before=("avg_common_raters_before", "mean"),
        avg_common_after=("avg_common_raters_after", "mean"),
    ).reset_index()
    summary.to_csv(results_dir / "s2_p2_discount_stability_popular_vs_infrequent.csv", index=False)

    print("\n=== DISCOUNT STABILITY: POPULAR vs. INFREQUENT TARGET ITEMS ===")
    print(summary.round(2).to_string(index=False))
    return summary


def predict_rating_item_based(
    R: np.ndarray,
    S: np.ndarray,
    user_means: np.ndarray,
    user_idx: int,
    target_item_idx: int,
    k: int = 40,
    books: list = None,
) -> float:
    """
    Lecture 7 (Slides 7 & 15):
    1. Select Top-k POSITIVELY similar items to target_item_idx FIRST
       with deterministic tie-breaking (-similarity, book_id).
    2. Filter those Top-k items to keep only items rated by user_idx (Q_t(u)).
    3. Predict using user_idx's mean and centered ratings s_{u,p} = r_{u,p} - r_bar_u.
    """
    sims_all = S[target_item_idx]
    valid_candidates = np.where((~np.isnan(sims_all)) & (sims_all > 0))[0]
    if len(valid_candidates) == 0:
        return np.nan

    if books is not None:
        top_k_items = np.array(
            sorted(valid_candidates, key=lambda j: (-float(sims_all[j]), int(books[j])))[:k],
            dtype=int,
        )
    else:
        top_k_items = np.array(
            sorted(valid_candidates, key=lambda j: (-float(sims_all[j]), int(j)))[:k],
            dtype=int,
        )

    user_ratings = R[user_idx]
    q_items = top_k_items[~np.isnan(user_ratings[top_k_items])]
    if len(q_items) == 0:
        return np.nan

    u_mean = user_means[user_idx]
    q_sims = sims_all[q_items]
    s_up = user_ratings[q_items] - u_mean
    pred = u_mean + (np.sum(q_sims * s_up) / np.sum(np.abs(q_sims)))
    return float(np.clip(pred, 1.0, 5.0))


def _explain_top_disagreements(
    top_disagreements: pd.DataFrame,
    R_full: np.ndarray,
    S_full: np.ndarray,
    user_means: np.ndarray,
    users: list,
    books: list,
    u2idx: dict,
    b2idx: dict,
    results_dir: Path,
    item_k: int = 40,
):
    """Logs exact contributing neighbors/items for the top 5 disagreements (Audit Issue 9)."""
    explanations = []
    for row in top_disagreements.head(5).itertuples(index=False):
        uid = int(row.user_id)
        bid = int(row.book_id)
        u_i = u2idx[uid]
        b_i = b2idx[bid]

        sims_all = S_full[b_i]
        valid_items = np.where((~np.isnan(sims_all)) & (sims_all > 0))[0]
        top_items = sorted(valid_items, key=lambda j: (-float(sims_all[j]), int(books[j])))[:item_k]
        contrib_items = [
            {
                "book_id": int(books[j]),
                "sim": round(float(sims_all[j]), 4),
                "user_rating": float(R_full[u_i, j]),
                "deviation_from_user_mean": round(float(R_full[u_i, j] - user_means[u_i]), 4),
            }
            for j in top_items
            if not np.isnan(R_full[u_i, j])
        ]

        explanations.append({
            "user_id": uid,
            "book_id": bid,
            "actual": float(row.actual),
            "user_mean_rating": round(float(user_means[u_i]), 4),
            "user_cf_pred": round(float(row.user_cf_pred), 4),
            "item_cf_pred": round(float(row.item_cf_pred), 4),
            "abs_pred_diff": round(float(row.abs_pred_diff), 4),
            "better_model": str(row.better_model),
            "item_cf_contributing_items_count": len(contrib_items),
            "item_cf_contributing_items_sample": contrib_items[:5],
        })

    with open(results_dir / "s2_p2_disagreement_root_causes_top5.json", "w", encoding="utf-8") as f:
        json.dump(explanations, f, indent=2)
    return explanations


def run_item_discount_and_k_validation(
    R, S_raw, C, user_means, u2idx, b2idx,
    val_df: pd.DataFrame, target_user_ids: list, results_dir: Path,
    betas=(None, 5, 10, 20, 40), k_values=(5, 10, 20, 40), books: list = None,
):
    target_val = val_df[val_df["user_id"].isin(target_user_ids)].copy()
    total_cases = len(target_val)
    rows = []

    item_counts = np.sum(~np.isnan(R), axis=0)
    median_count = float(np.median(item_counts))
    pop_impact_rows = []

    for beta in betas:
        S_b = apply_item_discount(S_raw, C, beta)
        for k in k_values:
            t_p = time.perf_counter()
            errors = []
            pop_errs, infreq_errs = [], []

            for row in target_val.itertuples(index=False):
                uid, bid, actual = int(row.user_id), int(row.book_id), float(row.rating)
                if bid not in b2idx:
                    continue
                i_idx = b2idx[bid]
                pred = predict_rating_item_based(
                    R, S_b, user_means, u2idx[uid], i_idx, k=k, books=books
                )
                if not np.isnan(pred):
                    err = pred - actual
                    errors.append(err)
                    if item_counts[i_idx] >= median_count:
                        pop_errs.append(abs(err))
                    else:
                        infreq_errs.append(abs(err))
            pred_time = time.perf_counter() - t_p

            err_arr = np.array(errors, dtype=np.float64)
            rows.append({
                "method": "Item_Adjusted_Cosine",
                "beta": beta if beta is not None else "None",
                "k": k,
                "requested_pairs": total_cases,
                "predicted_pairs": int(len(err_arr)),
                "MAE": float(np.mean(np.abs(err_arr))) if len(err_arr) > 0 else np.nan,
                "RMSE": float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) > 0 else np.nan,
                "Coverage_percent": float((len(err_arr) / total_cases) * 100.0) if total_cases > 0 else 0.0,
                "pred_time_sec": float(pred_time),
            })

            if k == 40:
                pop_impact_rows.append({
                    "beta": beta if beta is not None else "None",
                    "popular_items_MAE": float(np.mean(pop_errs)) if pop_errs else np.nan,
                    "popular_predicted": len(pop_errs),
                    "infrequent_items_MAE": float(np.mean(infreq_errs)) if infreq_errs else np.nan,
                    "infrequent_predicted": len(infreq_errs),
                })

    df_val = pd.DataFrame(rows)
    df_val.to_csv(results_dir / "s2_p2_item_cf_beta_k_validation.csv", index=False)

    df_pop = pd.DataFrame(pop_impact_rows)
    df_pop.to_csv(results_dir / "s2_p2_discount_accuracy_popular_vs_infrequent.csv", index=False)

    print("\n=== ITEM-BASED CF VALIDATION (LECTURE 7 FORMULA, ALL BETA & k) ===")
    print(df_val.round(4).to_string(index=False))

    print("\n=== DISCOUNTING ACCURACY IMPACT: POPULAR vs. INFREQUENT ITEMS (k=40) ===")
    print(df_pop.round(4).to_string(index=False))

    high_cov = df_val[df_val["Coverage_percent"] >= 90.0]
    pool = (high_cov if len(high_cov) > 0 else df_val).dropna(subset=["MAE"]).copy()
    pool["_beta_order"] = pool["beta"].apply(lambda b: 0 if b == "None" else int(b))
    best = pool.sort_values(
        by=["RMSE", "MAE", "_beta_order", "k"],
        ascending=[True, True, True, True],
    ).iloc[0]

    best_beta = None if best["beta"] == "None" else int(best["beta"])
    best_k = int(best["k"])
    print(
        f"\nSelected BEST Item-Based CF (3-metric rule: Coverage>=90%, min RMSE/MAE): "
        f"beta={best_beta}, k={best_k} "
        f"(MAE={best['MAE']:.4f}, RMSE={best['RMSE']:.4f}, Coverage={best['Coverage_percent']:.2f}%)"
    )
    return best_beta, best_k, df_val


def evaluate_final_and_compare_identical_pairs(
    train_full_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_user_ids: list,
    results_dir: Path,
    beta,
    k: int,
):
    t0 = time.perf_counter()
    R_full, users, books, u2idx, b2idx = build_rating_matrix(train_full_df)
    user_means = np.nanmean(R_full, axis=1)
    item_means = np.nanmean(R_full, axis=0)
    item_counts = np.sum(~np.isnan(R_full), axis=0)
    user_counts = np.sum(~np.isnan(R_full), axis=1)

    S_raw, C_full = compute_item_similarity_and_overlaps(R_full)
    S_full = apply_item_discount(S_raw, C_full, beta)
    sim_time = time.perf_counter() - t0

    target_test = test_df[test_df["user_id"].isin(target_user_ids)].copy()

    t1 = time.perf_counter()
    errors = []
    item_preds = []
    for row in target_test.itertuples(index=False):
        uid, bid, actual = int(row.user_id), int(row.book_id), float(row.rating)
        if bid not in b2idx:
            continue
        pred = predict_rating_item_based(
            R_full, S_full, user_means, u2idx[uid], b2idx[bid], k=k, books=books
        )
        if not np.isnan(pred):
            errors.append(pred - actual)
            item_preds.append({"user_id": uid, "book_id": bid, "actual": actual, "item_cf_pred": pred})
    pred_time = time.perf_counter() - t1

    err_arr = np.array(errors, dtype=np.float64)
    item_df = pd.DataFrame(item_preds)
    item_df.to_csv(results_dir / "s2_p2_item_cf_predictions.csv", index=False)

    item_summary = {
        "approach": "Item-Based CF (Adjusted Cosine - Lecture 7)",
        "selection_rule": "Coverage >= 90%, then lowest RMSE and MAE",
        "beta": beta if beta is not None else "None",
        "k": k,
        "test_total_pairs": int(len(target_test)),
        "test_predicted_pairs": int(len(err_arr)),
        "test_MAE": float(np.mean(np.abs(err_arr))) if len(err_arr) > 0 else np.nan,
        "test_RMSE": float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) > 0 else np.nan,
        "test_Coverage_percent": float((len(err_arr) / len(target_test)) * 100.0) if len(target_test) > 0 else 0.0,
        "sim_matrix_time_sec": float(sim_time),
        "prediction_time_sec": float(pred_time),
    }
    with open(results_dir / "s2_p2_item_cf_test_results.json", "w", encoding="utf-8") as f:
        json.dump(item_summary, f, indent=2)

    print("\n=== FINAL ITEM-BASED CF ON TEST SET ===")
    print(json.dumps(item_summary, indent=2))

    user_preds_path = results_dir / "s2_p1_mcs_beta10_k40_test_predictions.csv"
    if user_preds_path.exists() and len(item_df) > 0:
        user_df = pd.read_csv(user_preds_path)
        merged = pd.merge(user_df, item_df, on=["user_id", "book_id", "actual"], how="inner")

        if len(merged) > 0:
            u_err = merged["user_cf_pred"] - merged["actual"]
            i_err = merged["item_cf_pred"] - merged["actual"]

            identical_comp = pd.DataFrame([
                {
                    "Model": "User-Based CF (MCS, beta=10, k=40)",
                    "Shared_Pairs": len(merged),
                    "MAE": float(np.mean(np.abs(u_err))),
                    "RMSE": float(np.sqrt(np.mean(u_err ** 2))),
                },
                {
                    "Model": f"Item-Based CF (AdjCos, beta={beta}, k={k})",
                    "Shared_Pairs": len(merged),
                    "MAE": float(np.mean(np.abs(i_err))),
                    "RMSE": float(np.sqrt(np.mean(i_err ** 2))),
                },
            ])
            identical_comp.to_csv(results_dir / "s2_p2_user_vs_item_identical_pairs.csv", index=False)
            print("\n=== IDENTICAL-PAIR TEST COMPARISON: USER-BASED vs. ITEM-BASED ===")
            print(identical_comp.round(4).to_string(index=False))

            merged["abs_pred_diff"] = (merged["user_cf_pred"] - merged["item_cf_pred"]).abs()
            merged["user_abs_err"] = u_err.abs()
            merged["item_abs_err"] = i_err.abs()
            merged["better_model"] = np.select(
                [merged["item_abs_err"] < merged["user_abs_err"],
                 merged["user_abs_err"] < merged["item_abs_err"]],
                ["Item-Based CF", "User-Based CF"],
                default="Tie",
            )
            merged["user_mean_rating"] = merged["user_id"].map(lambda u: float(user_means[u2idx[int(u)]]))
            merged["user_rating_count"] = merged["user_id"].map(lambda u: int(user_counts[u2idx[int(u)]]))
            merged["item_mean_rating"] = merged["book_id"].map(lambda b: float(item_means[b2idx[int(b)]]))
            merged["item_rating_count"] = merged["book_id"].map(lambda b: int(item_counts[b2idx[int(b)]]))

            top_disagreements = merged.sort_values(
                by=["abs_pred_diff", "user_id", "book_id"],
                ascending=[False, True, True],
            ).head(15)
            top_disagreements.to_csv(results_dir / "s2_p2_user_vs_item_disagreement_cases.csv", index=False)

            _explain_top_disagreements(
                top_disagreements, R_full, S_full, user_means, users, books, u2idx, b2idx, results_dir, item_k=k
            )

            print("\n=== TOP 5 LARGEST PREDICTION DISAGREEMENTS (USER-BASED vs. ITEM-BASED) ===")
            cols = [
                "user_id", "book_id", "actual", "user_cf_pred", "item_cf_pred",
                "abs_pred_diff", "better_model", "item_rating_count", "user_rating_count",
            ]
            print(top_disagreements[cols].head(5).round(4).to_string(index=False))

    return item_summary


if __name__ == "__main__":
    root = get_project_root()
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_sub = pd.read_csv(root / "dataset" / "train_sub.csv")
    val_df = pd.read_csv(root / "dataset" / "validation.csv")
    train_full = pd.read_csv(root / "dataset" / "train_full.csv")
    test_df = pd.read_csv(root / "dataset" / "test.csv")

    target_users = load_target_user_ids(out_dir)

    t0 = time.perf_counter()
    R_sub, users, books, u2idx, b2idx = build_rating_matrix(train_sub)
    u_means_sub = np.nanmean(R_sub, axis=1)
    S_raw_sub, C_sub = compute_item_similarity_and_overlaps(R_sub)
    print(f"Built train_sub item similarity matrix in {time.perf_counter() - t0:.2f}s")

    target_items_20 = select_20_target_items(train_sub, out_dir)

    analyze_top10_items_and_discounting(
        S_raw_sub, C_sub, books, b2idx, target_items_20, out_dir,
        betas=(5, 10, 20, 40), k=10,
    )

    best_beta, best_k, _ = run_item_discount_and_k_validation(
        R_sub, S_raw_sub, C_sub, u_means_sub, u2idx, b2idx,
        val_df, target_users, out_dir, books=books,
    )

    evaluate_final_and_compare_identical_pairs(
        train_full, test_df, target_users, out_dir, beta=best_beta, k=best_k
    )