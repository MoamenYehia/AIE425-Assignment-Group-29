"""
Author: Moamen Yehia
Student ID: 222101702
Course: AIE425 - Intelligent Recommender Systems
Module: section2_collaborative_filtering/part2_item_based_cf.py
Purpose: Item-Based CF using Adjusted Cosine Similarity matching Lecture 7
         (Slides 7 & 15), significance weighting across beta thresholds,
         and identical-pair comparison against User-Based CF.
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
    and common-rater count matrix C (items x items).
    Subtracts each user's mean rating before comparing item columns (Lecture 7, Slide 6).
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
        return S
    return S * (np.minimum(C, beta) / float(beta))


def predict_rating_item_based(
    R: np.ndarray,
    S: np.ndarray,
    user_means: np.ndarray,
    user_idx: int,
    target_item_idx: int,
    k: int = 40,
) -> float:
    """
    Lecture 7 (Slides 7 & 15):
    1. Select Top-k POSITIVELY similar items to target_item_idx FIRST.
    2. Filter those Top-k items to keep only items rated by user_idx (Q_t(u)).
    3. Predict using user_idx's mean and centered ratings s_{u,p} = r_{u,p} - r_bar_u.
    """
    sims_all = S[target_item_idx]
    valid_candidates = np.where((~np.isnan(sims_all)) & (sims_all > 0))[0]
    if len(valid_candidates) == 0:
        return np.nan

    top_k_items = valid_candidates[np.argsort(-sims_all[valid_candidates])[:k]]

    user_ratings = R[user_idx]
    q_items = top_k_items[~np.isnan(user_ratings[top_k_items])]
    if len(q_items) == 0:
        return np.nan

    u_mean = user_means[user_idx]
    q_sims = sims_all[q_items]
    s_up = user_ratings[q_items] - u_mean
    pred = u_mean + (np.sum(q_sims * s_up) / np.sum(np.abs(q_sims)))
    return float(np.clip(pred, 1.0, 5.0))


def run_item_discount_and_k_validation(
    R, S_raw, C, user_means, u2idx, b2idx,
    val_df: pd.DataFrame, target_user_ids: list, results_dir: Path,
    betas=(None, 5, 10, 20, 40), k_values=(5, 10, 20, 40),
):
    target_val = val_df[val_df["user_id"].isin(target_user_ids)].copy()
    total_cases = len(target_val)
    rows = []

    for beta in betas:
        S_b = apply_item_discount(S_raw, C, beta)
        for k in k_values:
            t_p = time.perf_counter()
            errors = []
            for row in target_val.itertuples(index=False):
                uid, bid, actual = int(row.user_id), int(row.book_id), float(row.rating)
                if bid not in b2idx:
                    continue
                pred = predict_rating_item_based(R, S_b, user_means, u2idx[uid], b2idx[bid], k=k)
                if not np.isnan(pred):
                    errors.append(pred - actual)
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
                "Coverage_percent": float((len(err_arr) / total_cases) * 100.0),
                "pred_time_sec": float(pred_time),
            })

    df_val = pd.DataFrame(rows)
    df_val.to_csv(results_dir / "s2_p2_item_cf_beta_k_validation.csv", index=False)
    print("\n=== ITEM-BASED CF VALIDATION (LECTURE 7 FORMULA, ALL BETA & k) ===")
    print(df_val.round(4).to_string(index=False))

    best = df_val.dropna(subset=["MAE"]).sort_values(by=["MAE", "RMSE"]).iloc[0]
    best_beta = None if best["beta"] == "None" else int(best["beta"])
    best_k = int(best["k"])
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
        pred = predict_rating_item_based(R_full, S_full, user_means, u2idx[uid], b2idx[bid], k=k)
        if not np.isnan(pred):
            errors.append(pred - actual)
            item_preds.append({"user_id": uid, "book_id": bid, "actual": actual, "item_cf_pred": pred})
    pred_time = time.perf_counter() - t1

    err_arr = np.array(errors, dtype=np.float64)
    item_df = pd.DataFrame(item_preds)
    item_df.to_csv(results_dir / "s2_p2_item_cf_predictions.csv", index=False)

    item_summary = {
        "approach": "Item-Based CF (Adjusted Cosine - Lecture 7)",
        "beta": beta if beta is not None else "None",
        "k": k,
        "test_total_pairs": int(len(target_test)),
        "test_predicted_pairs": int(len(err_arr)),
        "test_MAE": float(np.mean(np.abs(err_arr))),
        "test_RMSE": float(np.sqrt(np.mean(err_arr ** 2))),
        "test_Coverage_percent": float((len(err_arr) / len(target_test)) * 100.0),
        "sim_matrix_time_sec": float(sim_time),
        "prediction_time_sec": float(pred_time),
    }
    with open(results_dir / "s2_p2_item_cf_test_results.json", "w", encoding="utf-8") as f:
        json.dump(item_summary, f, indent=2)

    print("\n=== FINAL ITEM-BASED CF ON TEST SET ===")
    print(json.dumps(item_summary, indent=2))

    # Compare on IDENTICAL predicted pairs with User-Based CF (if available)
    user_preds_path = results_dir / "s2_p1_mcs_beta10_k40_test_predictions.csv"
    if user_preds_path.exists():
        user_df = pd.read_csv(user_preds_path)
        merged = pd.merge(user_df, item_df, on=["user_id", "book_id", "actual"], how="inner")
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

    return item_summary


if __name__ == "__main__":
    root = get_project_root()
    out_dir = root / "results"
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

    best_beta, best_k, _ = run_item_discount_and_k_validation(
        R_sub, S_raw_sub, C_sub, u_means_sub, u2idx, b2idx,
        val_df, target_users, out_dir,
    )
    print(f"\nSelected best Item-Based CF params on validation: beta={best_beta}, k={best_k}")

    evaluate_final_and_compare_identical_pairs(
        train_full, test_df, target_users, out_dir, beta=best_beta, k=best_k
    )