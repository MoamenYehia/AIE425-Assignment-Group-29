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


def build_rating_matrix(train_df: pd.DataFrame):
    """Builds 2D rating matrix R (users x books) with NaN for unrated entries."""
    users = sorted(train_df["user_id"].unique())
    books = sorted(train_df["book_id"].unique())

    user_to_idx = {u: i for i, u in enumerate(users)}
    book_to_idx = {b: j for j, b in enumerate(books)}

    R = np.full((len(users), len(books)), np.nan, dtype=np.float64)
    u_idx = train_df["user_id"].map(user_to_idx).to_numpy()
    b_idx = train_df["book_id"].map(book_to_idx).to_numpy()
    R[u_idx, b_idx] = train_df["rating"].to_numpy()

    return R, users, books, user_to_idx, book_to_idx


def compute_item_similarity_matrix(R: np.ndarray, beta: int = 10) -> np.ndarray:
    """
    Computes Adjusted Cosine Similarity matrix S (items x items) with Discount Factor beta.
    Subtracts each user's mean rating before comparing item columns.
    """
    num_items = R.shape[1]
    user_means = np.nanmean(R, axis=1, keepdims=True)
    R_centered = R - user_means  # Subtract user bias from every rating

    S = np.full((num_items, num_items), np.nan, dtype=np.float64)

    for i in range(num_items):
        col_i = R_centered[:, i]
        rated_i = ~np.isnan(col_i)

        for j in range(i + 1, num_items):
            col_j = R_centered[:, j]
            common = rated_i & (~np.isnan(col_j))
            n_common = int(np.sum(common))

            if n_common == 0:
                continue

            vi = col_i[common]
            vj = col_j[common]
            denom = np.sqrt(np.sum(vi ** 2)) * np.sqrt(np.sum(vj ** 2))

            if denom > 0:
                sim = np.sum(vi * vj) / denom
                discount = min(n_common, beta) / float(beta)
                sim_disc = sim * discount
                S[i, j] = sim_disc
                S[j, i] = sim_disc

    return S


def predict_rating_item_based(
    R: np.ndarray,
    S: np.ndarray,
    item_means: np.ndarray,
    user_idx: int,
    target_item_idx: int,
    k: int = 40,
) -> float:
    """
    Predicts r_hat(u, i) using Top-k most similar items to target_item_idx
    that user_idx has actually rated (with positive similarity).
    """
    user_ratings = R[user_idx]
    rated_items = np.where(~np.isnan(user_ratings))[0]

    if len(rated_items) == 0:
        return np.nan

    sims = S[target_item_idx, rated_items]
    valid_mask = (~np.isnan(sims)) & (sims > 0)
    valid_items = rated_items[valid_mask]
    valid_sims = sims[valid_mask]

    if len(valid_items) == 0:
        return np.nan

    # Take Top-k most similar rated items
    top_order = np.argsort(-valid_sims)[:k]
    top_items = valid_items[top_order]
    top_sims = valid_sims[top_order]

    # Mean-centered item prediction
    diffs = user_ratings[top_items] - item_means[top_items]
    pred = item_means[target_item_idx] + (np.sum(top_sims * diffs) / np.sum(np.abs(top_sims)))
    return float(np.clip(pred, 1.0, 5.0))


def tune_k_item_based(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_user_ids: list,
    results_dir: Path,
    beta: int = 10,
    k_values=(5, 10, 20, 40),
):
    """Tests k in {5, 10, 20, 40} on validation set to select optimal k for Item-Based CF."""
    t0 = time.perf_counter()
    R, users, books, u2idx, b2idx = build_rating_matrix(train_df)
    item_means = np.nanmean(R, axis=0)
    S = compute_item_similarity_matrix(R, beta=beta)
    sim_time = time.perf_counter() - t0

    target_val = val_df[val_df["user_id"].isin(target_user_ids)].copy()
    rows = []

    for k in k_values:
        t_pred_start = time.perf_counter()
        errors = []
        for row in target_val.itertuples(index=False):
            uid, bid, actual = int(row.user_id), int(row.book_id), float(row.rating)
            if bid not in b2idx:
                continue
            pred = predict_rating_item_based(R, S, item_means, u2idx[uid], b2idx[bid], k=k)
            if not np.isnan(pred):
                errors.append(pred - actual)
        pred_time = time.perf_counter() - t_pred_start

        err_arr = np.array(errors, dtype=np.float64)
        rows.append({
            "method": "Item_Adjusted_Cosine",
            "beta": beta,
            "k": k,
            "MAE": round(float(np.mean(np.abs(err_arr))), 4),
            "RMSE": round(float(np.sqrt(np.mean(err_arr ** 2))), 4),
            "Coverage_percent": round((len(err_arr) / len(target_val)) * 100.0, 2),
            "pred_time_sec": round(pred_time, 4),
        })

    df_val = pd.DataFrame(rows)
    df_val.to_csv(results_dir / "s2_p2_item_cf_k_validation.csv", index=False)

    print(f"\n=== SECTION 2 PART 2: ITEM-BASED CF VALIDATION (beta={beta}, sim_build={sim_time:.2f}s) ===")
    print(df_val.to_string(index=False))

    best_k = int(df_val.sort_values(by=["MAE", "RMSE"]).iloc[0]["k"])
    return best_k, df_val


def evaluate_item_based_final_and_compare(
    train_full_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_user_ids: list,
    results_dir: Path,
    beta: int = 10,
    k: int = 40,
):
    """
    Evaluates Item-Based CF on test.csv (trained on train_full.csv) and compares
    directly against the saved User-Based CF baseline (s2_p1_final_test_baseline.json).
    """
    t0 = time.perf_counter()
    R_full, users, books, u2idx, b2idx = build_rating_matrix(train_full_df)
    item_means = np.nanmean(R_full, axis=0)
    S_full = compute_item_similarity_matrix(R_full, beta=beta)
    sim_time = time.perf_counter() - t0

    target_test = test_df[test_df["user_id"].isin(target_user_ids)].copy()

    t1 = time.perf_counter()
    errors = []
    per_pair_records = []

    for row in target_test.itertuples(index=False):
        uid, bid, actual = int(row.user_id), int(row.book_id), float(row.rating)
        if bid not in b2idx:
            continue
        pred = predict_rating_item_based(R_full, S_full, item_means, u2idx[uid], b2idx[bid], k=k)
        if not np.isnan(pred):
            errors.append(pred - actual)
            per_pair_records.append({
                "user_id": uid,
                "book_id": bid,
                "actual": actual,
                "item_cf_pred": round(pred, 4),
                "item_cf_abs_err": round(abs(pred - actual), 4),
            })
    pred_time = time.perf_counter() - t1

    err_arr = np.array(errors, dtype=np.float64)
    item_summary = {
        "approach": "Item-Based CF (Adjusted Cosine)",
        "beta": beta,
        "k": k,
        "test_MAE": round(float(np.mean(np.abs(err_arr))), 4),
        "test_RMSE": round(float(np.sqrt(np.mean(err_arr ** 2))), 4),
        "test_Coverage_percent": round((len(err_arr) / len(target_test)) * 100.0, 2),
        "sim_matrix_time_sec": round(sim_time, 3),
        "prediction_time_sec": round(pred_time, 3),
    }

    with open(results_dir / "s2_p2_item_cf_test_results.json", "w", encoding="utf-8") as f:
        json.dump(item_summary, f, indent=2)

    pd.DataFrame(per_pair_records).to_csv(results_dir / "s2_p2_item_cf_predictions.csv", index=False)

    # Load User-Based CF baseline for side-by-side comparison
    user_baseline_path = results_dir / "s2_p1_final_test_baseline.json"
    with open(user_baseline_path, "r", encoding="utf-8") as f:
        user_summary = json.load(f)

    comparison_df = pd.DataFrame([
        {
            "Model": "User-Based CF (MCS)",
            "beta": user_summary["best_beta"],
            "k": user_summary["best_k"],
            "Test_MAE": user_summary["test_MAE"],
            "Test_RMSE": user_summary["test_RMSE"],
            "Test_Coverage_%": user_summary["test_Coverage_percent"],
        },
        {
            "Model": "Item-Based CF (Adjusted Cosine)",
            "beta": item_summary["beta"],
            "k": item_summary["k"],
            "Test_MAE": item_summary["test_MAE"],
            "Test_RMSE": item_summary["test_RMSE"],
            "Test_Coverage_%": item_summary["test_Coverage_percent"],
        },
    ])
    comparison_df.to_csv(results_dir / "s2_p2_user_vs_item_comparison.csv", index=False)

    print("\n=== FINAL COMPARISON ON TEST SET: USER-BASED CF vs. ITEM-BASED CF ===")
    print(comparison_df.to_string(index=False))
    print(f"\nItem-Based Runtime -> Similarity Matrix: {sim_time:.2f}s | Prediction: {pred_time:.3f}s")

    return item_summary, comparison_df


if __name__ == "__main__":
    root = get_project_root()
    out_dir = root / "results"
    train_sub = pd.read_csv(root / "dataset" / "train_sub.csv")
    val_df = pd.read_csv(root / "dataset" / "validation.csv")
    train_full = pd.read_csv(root / "dataset" / "train_full.csv")
    test_df = pd.read_csv(root / "dataset" / "test.csv")

    with open(out_dir / "target_users.json", "r", encoding="utf-8") as f:
        target_data = json.load(f)

    target_users = [
        user["user_id"]
        for group in ["low_activity", "medium_activity", "high_activity"]
        for user in target_data[group]
    ]

    best_k, _ = tune_k_item_based(train_sub, val_df, target_users, out_dir, beta=10, k_values=(5, 10, 20, 40))
    evaluate_item_based_final_and_compare(train_full, test_df, target_users, out_dir, beta=10, k=best_k)