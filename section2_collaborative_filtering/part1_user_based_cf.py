import json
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
    """
    Converts (user_id, book_id, rating) rows into a 2D NumPy matrix R (users x books),
    with NaN for unrated entries, plus lookup dictionaries for fast indexing.
    """
    users = sorted(train_df["user_id"].unique())
    books = sorted(train_df["book_id"].unique())

    user_to_idx = {u: i for i, u in enumerate(users)}
    book_to_idx = {b: j for j, b in enumerate(books)}

    R = np.full((len(users), len(books)), np.nan, dtype=np.float64)
    u_indices = train_df["user_id"].map(user_to_idx).to_numpy()
    b_indices = train_df["book_id"].map(book_to_idx).to_numpy()
    R[u_indices, b_indices] = train_df["rating"].to_numpy()

    return R, users, books, user_to_idx, book_to_idx


def compute_user_similarities(R: np.ndarray, target_idx: int):
    """
    Computes Raw Cosine, Mean-Centered Cosine (MCS), and Pearson Correlation (PCC)
    between target_idx and all other users in matrix R.
    Returns 3 similarity arrays and an overlap count array.
    """
    num_users = R.shape[0]
    target_vec = R[target_idx]
    target_rated = ~np.isnan(target_vec)
    target_mean = np.nanmean(target_vec)
    target_norm_raw = np.sqrt(np.nansum(target_vec ** 2))

    raw_cos = np.full(num_users, np.nan)
    mcs = np.full(num_users, np.nan)
    pcc = np.full(num_users, np.nan)
    overlaps = np.zeros(num_users, dtype=int)

    for v in range(num_users):
        if v == target_idx:
            continue

        other_vec = R[v]
        common = target_rated & (~np.isnan(other_vec))
        n_common = int(np.sum(common))
        overlaps[v] = n_common

        if n_common == 0:
            continue

        r_u = target_vec[common]
        r_v = other_vec[common]

        # 1. Raw Cosine Similarity
        other_norm_raw = np.sqrt(np.nansum(other_vec ** 2))
        if target_norm_raw > 0 and other_norm_raw > 0:
            raw_cos[v] = np.sum(r_u * r_v) / (target_norm_raw * other_norm_raw)

        # 2. Mean-Centered Cosine (uses full user means)
        other_mean = np.nanmean(other_vec)
        diff_u_full = r_u - target_mean
        diff_v_full = r_v - other_mean
        denom_mcs = np.sqrt(np.sum(diff_u_full ** 2)) * np.sqrt(np.sum(diff_v_full ** 2))
        if denom_mcs > 0:
            mcs[v] = np.sum(diff_u_full * diff_v_full) / denom_mcs

        # 3. Pearson Correlation (uses co-rated item means)
        if n_common >= 2:
            diff_u_co = r_u - np.mean(r_u)
            diff_v_co = r_v - np.mean(r_v)
            denom_pcc = np.sqrt(np.sum(diff_u_co ** 2)) * np.sqrt(np.sum(diff_v_co ** 2))
            if denom_pcc > 0:
                pcc[v] = np.sum(diff_u_co * diff_v_co) / denom_pcc

    return raw_cos, mcs, pcc, overlaps


def get_top_k_neighbors(sim_array: np.ndarray, users: list, k: int = 10):
    """Returns Top-k (user_id, similarity) sorted descending by similarity."""
    valid_indices = np.where(~np.isnan(sim_array))[0]
    sorted_indices = valid_indices[np.argsort(-sim_array[valid_indices])]
    top_indices = sorted_indices[:k]
    return [(int(users[i]), float(sim_array[i])) for i in top_indices]


def analyze_ranking_reversals(R, users, user_to_idx, target_user_ids, results_dir: Path, k: int = 10):
    """
    Case Study 1 (Tasks 1-3):
    Finds Top-10 neighbors under Raw Cosine, MCS, and PCC for all 30 target users,
    identifies 5 ranking reversal cases, and prints 2 detailed examples.
    """
    reversal_cases = []

    for uid in target_user_ids:
        t_idx = user_to_idx[uid]
        raw_cos, mcs, pcc, overlaps = compute_user_similarities(R, t_idx)

        top_raw = get_top_k_neighbors(raw_cos, users, k)
        top_mcs = get_top_k_neighbors(mcs, users, k)
        top_pcc = get_top_k_neighbors(pcc, users, k)

        raw_ids = [u for u, _ in top_raw]
        mcs_ids = [u for u, _ in top_mcs]
        pcc_ids = [u for u, _ in top_pcc]

        # Check if neighbor order or membership changed across the 3 methods
        if raw_ids != mcs_ids or mcs_ids != pcc_ids:
            reversal_cases.append({
                "target_user_id": int(uid),
                "target_mean_rating": round(float(np.nanmean(R[t_idx])), 4),
                "target_rated_count": int(np.sum(~np.isnan(R[t_idx]))),
                "top10_raw_cosine": top_raw,
                "top10_mcs": top_mcs,
                "top10_pcc": top_pcc,
            })

    print(f"\n=== CASE STUDY 1: RANKING REVERSAL ANALYSIS ===")
    print(f"Target users with changed Top-{k} neighbor rankings: {len(reversal_cases)} / {len(target_user_ids)}")

    # Save first 5 reversal cases
    five_cases = reversal_cases[:5]
    with open(results_dir / "s2_p1_ranking_reversals_5cases.json", "w", encoding="utf-8") as f:
        json.dump(five_cases, f, indent=2)

    # Print detailed breakdown for the first 2 cases
    for case in five_cases[:2]:
        uid = case["target_user_id"]
        print(f"\n--- Detailed Case: Target User {uid} (mean={case['target_mean_rating']}, rated={case['target_rated_count']}) ---")
        print("  Top-5 Raw Cosine:", [(u, round(s, 4)) for u, s in case["top10_raw_cosine"][:5]])
        print("  Top-5 MCS       :", [(u, round(s, 4)) for u, s in case["top10_mcs"][:5]])
        print("  Top-5 PCC       :", [(u, round(s, 4)) for u, s in case["top10_pcc"][:5]])

def print_two_detailed_examples(R, users, user_to_idx, five_cases: list):
    """
    Task 3:
    Prints detailed numerical evidence (co-rated count, neighbor mean, and sample ratings)
    for 2 ranking reversal cases so you can explain why rankings shifted.
    """
    print("\n=== TASK 3: DETAILED NUMERICAL EVIDENCE FOR 2 CASES ===")
    for case in five_cases[:2]:
        u_id = case["target_user_id"]
        u_idx = user_to_idx[u_id]
        u_vec = R[u_idx]
        u_mean = np.nanmean(u_vec)
        print(f"\nTarget User {u_id} | Mean Rating = {u_mean:.4f} | Total Rated = {np.sum(~np.isnan(u_vec))}")

        for method_name, key in [("Raw Cosine", "top10_raw_cosine"), ("MCS", "top10_mcs"), ("PCC", "top10_pcc")]:
            top_v_id, top_sim = case[key][0]
            v_idx = user_to_idx[top_v_id]
            v_vec = R[v_idx]
            common = (~np.isnan(u_vec)) & (~np.isnan(v_vec))
            n_common = int(np.sum(common))
            v_mean = float(np.nanmean(v_vec))
            sample_u = u_vec[common][:3].tolist()
            sample_v = v_vec[common][:3].tolist()
            print(
                f"  #1 Neighbor under {method_name:<10}: User {top_v_id} | sim={top_sim:.4f} | "
                f"co_rated={n_common} | neighbor_mean={v_mean:.4f} | sample_u={sample_u} vs sample_v={sample_v}"
            )


def predict_rating_user_based(R: np.ndarray, target_idx: int, item_idx: int, top_neighbors_idx_sim: list):
    """
    Predicts rating r_hat(u, i) using Mean-Centered Weighted Average over
    positive-similarity Top-k neighbors who rated item i.
    Returns np.nan if no valid neighbor rated item i.
    """
    u_mean = np.nanmean(R[target_idx])
    num = 0.0
    den = 0.0

    for v_idx, sim in top_neighbors_idx_sim:
        if sim <= 0 or np.isnan(sim):
            continue
        r_vi = R[v_idx, item_idx]
        if not np.isnan(r_vi):
            v_mean = np.nanmean(R[v_idx])
            num += sim * (r_vi - v_mean)
            den += abs(sim)

    if den == 0.0:
        return np.nan

    pred = u_mean + (num / den)
    return float(np.clip(pred, 1.0, 5.0))


def evaluate_similarity_methods(
    train_df: pd.DataFrame, eval_df: pd.DataFrame, target_user_ids: list, results_dir: Path, k: int = 10
):
    """
    Task 4:
    Predicts ratings for the 30 target users using Raw Cosine, MCS, and PCC (k=10, no discount),
    and computes MAE, RMSE, and Coverage %.
    """
    R, users, books, u2idx, b2idx = build_rating_matrix(train_df)
    target_eval = eval_df[eval_df["user_id"].isin(target_user_ids)].copy()

    # Precompute Top-k neighbors (as matrix indices) for each target user under all 3 methods
    neighbors_cache = {"Raw_Cosine": {}, "MCS": {}, "PCC": {}}
    for uid in target_user_ids:
        t_idx = u2idx[uid]
        raw_cos, mcs, pcc, _ = compute_user_similarities(R, t_idx)

        for name, arr in [("Raw_Cosine", raw_cos), ("MCS", mcs), ("PCC", pcc)]:
            valid = np.where(~np.isnan(arr))[0]
            top_idx = valid[np.argsort(-arr[valid])][:k]
            neighbors_cache[name][uid] = [(int(i), float(arr[i])) for i in top_idx]

    summary_rows = []
    for name in ["Raw_Cosine", "MCS", "PCC"]:
        errors = []
        total_cases = len(target_eval)

        for row in target_eval.itertuples(index=False):
            uid = int(row.user_id)
            bid = int(row.book_id)
            actual = float(row.rating)

            if bid not in b2idx:
                continue

            pred = predict_rating_user_based(R, u2idx[uid], b2idx[bid], neighbors_cache[name][uid])
            if not np.isnan(pred):
                errors.append(pred - actual)

        errors_arr = np.array(errors, dtype=np.float64)
        mae = float(np.mean(np.abs(errors_arr)))
        rmse = float(np.sqrt(np.mean(errors_arr ** 2)))
        coverage = (len(errors_arr) / total_cases) * 100.0

        summary_rows.append({
            "similarity_method": name,
            "k": k,
            "evaluated_pairs": total_cases,
            "predicted_pairs": len(errors_arr),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "Coverage_percent": round(coverage, 2),
        })

    results_df = pd.DataFrame(summary_rows)
    results_df.to_csv(results_dir / "s2_p1_case1_similarity_comparison.csv", index=False)

    print("\n=== TASK 4: CASE STUDY 1 PREDICTION COMPARISON (k=10, NO DISCOUNT) ===")
    print(results_df.to_string(index=False))
    return results_df

def apply_discount(sim_array: np.ndarray, overlaps: np.ndarray, beta: int) -> np.ndarray:
    """Applies Significance Weighting: sim * min(|I_uv|, beta) / beta."""
    discount_weight = np.minimum(overlaps, beta) / float(beta)
    return sim_array * discount_weight


def run_case_study_2_discounting(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_user_ids: list,
    results_dir: Path,
    betas=(5, 10, 20, 40),
    k: int = 10,
):
    """
    Case Study 2 (Tasks 5-8):
    1. Applies discount factors beta in {5, 10, 20, 40} to Raw Cosine, MCS, and PCC.
    2. Measures Top-10 neighbor replacement rate vs. undiscouted baseline.
    3. Evaluates MAE, RMSE, and Coverage on validation set to select best (method, beta).
    4. Finds 2 examples where discounting helps and 2 where it hurts, plus checks negative sims.
    """
    R, users, books, u2idx, b2idx = build_rating_matrix(train_df)
    target_val = val_df[val_df["user_id"].isin(target_user_ids)].copy()

    # Precompute raw similarities and overlaps for all 30 target users once
    base_sims = {}
    for uid in target_user_ids:
        t_idx = u2idx[uid]
        raw_cos, mcs, pcc, overlaps = compute_user_similarities(R, t_idx)
        base_sims[uid] = {
            "Raw_Cosine": raw_cos,
            "MCS": mcs,
            "PCC": pcc,
            "overlaps": overlaps,
        }

    # Baseline (beta = None / undiscouted) Top-10 neighbor sets & per-pair predictions
    baseline_top10 = {"Raw_Cosine": {}, "MCS": {}, "PCC": {}}
    baseline_preds = {"Raw_Cosine": {}, "MCS": {}, "PCC": {}}

    for method in ["Raw_Cosine", "MCS", "PCC"]:
        for uid in target_user_ids:
            arr = base_sims[uid][method]
            valid = np.where(~np.isnan(arr))[0]
            top_idx = valid[np.argsort(-arr[valid])][:k]
            baseline_top10[method][uid] = [(int(i), float(arr[i])) for i in top_idx]

        for row in target_val.itertuples(index=False):
            uid, bid = int(row.user_id), int(row.book_id)
            if bid in b2idx:
                baseline_preds[method][(uid, bid)] = predict_rating_user_based(
                    R, u2idx[uid], b2idx[bid], baseline_top10[method][uid]
                )

    rows = []
    # Keep track of MCS (beta=20) predictions to extract helpful/harmful examples
    example_preds = {}

    for method in ["Raw_Cosine", "MCS", "PCC"]:
        for beta in betas:
            replaced_counts = []
            errors = []
            total_cases = len(target_val)

            top_discounted = {}
            for uid in target_user_ids:
                disc_arr = apply_discount(base_sims[uid][method], base_sims[uid]["overlaps"], beta)
                valid = np.where(~np.isnan(disc_arr))[0]
                top_idx = valid[np.argsort(-disc_arr[valid])][:k]
                top_discounted[uid] = [(int(i), float(disc_arr[i])) for i in top_idx]

                # Task 5: Count how many of the Top-10 neighbors changed
                old_set = {idx for idx, _ in baseline_top10[method][uid]}
                new_set = {idx for idx, _ in top_discounted[uid]}
                replaced_counts.append(len(old_set - new_set))

            for row in target_val.itertuples(index=False):
                uid, bid, actual = int(row.user_id), int(row.book_id), float(row.rating)
                if bid not in b2idx:
                    continue
                pred = predict_rating_user_based(R, u2idx[uid], b2idx[bid], top_discounted[uid])
                if method == "MCS" and beta == 20:
                    example_preds[(uid, bid)] = (pred, actual)
                if not np.isnan(pred):
                    errors.append(pred - actual)

            err_arr = np.array(errors, dtype=np.float64)
            rows.append({
                "method": method,
                "beta": beta,
                "avg_neighbors_replaced_out_of_10": round(float(np.mean(replaced_counts)), 2),
                "MAE": round(float(np.mean(np.abs(err_arr))), 4),
                "RMSE": round(float(np.sqrt(np.mean(err_arr ** 2))), 4),
                "Coverage_percent": round((len(err_arr) / total_cases) * 100.0, 2),
            })

    df_case2 = pd.DataFrame(rows)
    df_case2.to_csv(results_dir / "s2_p1_case2_discount_factor.csv", index=False)

    print("\n=== CASE STUDY 2: DISCOUNT FACTOR RESULTS (VALIDATION SET, k=10) ===")
    print(df_case2.to_string(index=False))

    # Task 7: Find 2 examples where discounting (MCS, beta=20) helps and 2 where it hurts
    helped, hurt = [], []
    for (uid, bid), (new_p, actual) in example_preds.items():
        old_p = baseline_preds["MCS"].get((uid, bid), np.nan)
        if not np.isnan(old_p) and not np.isnan(new_p):
            old_err = abs(old_p - actual)
            new_err = abs(new_p - actual)
            diff = old_err - new_err  # positive means discounting improved accuracy
            record = {
                "user_id": uid,
                "book_id": bid,
                "actual": actual,
                "pred_no_discount": round(old_p, 4),
                "pred_beta_20": round(new_p, 4),
                "error_reduction": round(diff, 4),
            }
            if diff > 0.25:
                helped.append(record)
            elif diff < -0.25:
                hurt.append(record)

    helped.sort(key=lambda x: -x["error_reduction"])
    hurt.sort(key=lambda x: x["error_reduction"])

    print("\n=== TASK 7: EXAMPLES WHERE DISCOUNTING HELPED (MCS, beta=20) ===")
    for item in helped[:2]:
        print(" ", item)

    print("\n=== TASK 7: EXAMPLES WHERE DISCOUNTING HURT (MCS, beta=20) ===")
    for item in hurt[:2]:
        print(" ", item)

    # Task 8: Check effect on negative / undefined similarities
    sample_uid = target_user_ids[0]
    mcs_raw = base_sims[sample_uid]["MCS"]
    mcs_disc = apply_discount(mcs_raw, base_sims[sample_uid]["overlaps"], 20)
    neg_mask = (~np.isnan(mcs_raw)) & (mcs_raw < 0)
    nan_count_before = int(np.isnan(mcs_raw).sum())
    nan_count_after = int(np.isnan(mcs_disc).sum())
    print("\n=== TASK 8: NEGATIVE & UNDEFINED SIMILARITIES CHECK ===")
    print(f"  Undefined (NaN) count before discount: {nan_count_before} | after discount: {nan_count_after}")
    print(f"  Negative similarities remain negative after discount: {bool(np.all(mcs_disc[neg_mask] < 0))}")
    print("  Note: Discount weight min(|I_uv|, beta)/beta is strictly > 0 for |I_uv| >= 1, so signs never flip and NaNs stay NaN.")

    return df_case2

def run_case_study_3_neighborhood_size(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_user_ids: list,
    results_dir: Path,
    method: str = "MCS",
    beta: int = 10,
    k_values=(5, 10, 20, 40),
):
    """
    Case Study 3 (Tasks 9 & 10):
    Evaluates neighborhood sizes k in {5, 10, 20, 40} on validation set,
    finds users harmed by larger k, and selects the optimal k.
    """
    R, users, books, u2idx, b2idx = build_rating_matrix(train_df)
    target_val = val_df[val_df["user_id"].isin(target_user_ids)].copy()

    # Precompute discounted similarities sorted descending for each target user
    sorted_neighbors = {}
    for uid in target_user_ids:
        t_idx = u2idx[uid]
        raw_cos, mcs, pcc, overlaps = compute_user_similarities(R, t_idx)
        sim_map = {"Raw_Cosine": raw_cos, "MCS": mcs, "PCC": pcc}
        disc_arr = apply_discount(sim_map[method], overlaps, beta)

        valid = np.where(~np.isnan(disc_arr))[0]
        top_idx = valid[np.argsort(-disc_arr[valid])]
        sorted_neighbors[uid] = [(int(i), float(disc_arr[i])) for i in top_idx]

    rows = []
    user_errors_by_k = {k: {uid: [] for uid in target_user_ids} for k in k_values}

    for k in k_values:
        errors = []
        total_cases = len(target_val)

        for row in target_val.itertuples(index=False):
            uid, bid, actual = int(row.user_id), int(row.book_id), float(row.rating)
            if bid not in b2idx:
                continue

            pred = predict_rating_user_based(R, u2idx[uid], b2idx[bid], sorted_neighbors[uid][:k])
            if not np.isnan(pred):
                err = abs(pred - actual)
                errors.append(pred - actual)
                user_errors_by_k[k][uid].append(err)

        err_arr = np.array(errors, dtype=np.float64)
        rows.append({
            "method": method,
            "beta": beta,
            "k": k,
            "MAE": round(float(np.mean(np.abs(err_arr))), 4),
            "RMSE": round(float(np.sqrt(np.mean(err_arr ** 2))), 4),
            "Coverage_percent": round((len(err_arr) / total_cases) * 100.0, 2),
        })

    df_case3 = pd.DataFrame(rows)
    df_case3.to_csv(results_dir / f"s2_p1_case3_k_sensitivity_{method}.csv", index=False)

    print(f"\n=== CASE STUDY 3: NEIGHBORHOOD SIZE k ({method}, beta={beta}) ===")
    print(df_case3.to_string(index=False))

    # Task 10: Find users where increasing k from 10 to 40 hurt MAE
    harmed_users = []
    for uid in target_user_ids:
        e10 = user_errors_by_k[10][uid]
        e40 = user_errors_by_k[40][uid]
        if len(e10) > 0 and len(e40) > 0:
            mae10 = float(np.mean(e10))
            mae40 = float(np.mean(e40))
            if mae40 - mae10 > 0.10:
                harmed_users.append((uid, round(mae10, 4), round(mae40, 4), round(mae40 - mae10, 4)))

    harmed_users.sort(key=lambda x: -x[3])
    print(f"\n=== TASK 10: USERS WHERE k=40 HURT ACCURACY VS k=10 ({len(harmed_users)} users) ===")
    for uid, m10, m40, diff in harmed_users[:5]:
        print(f"  User {uid}: MAE(k=10)={m10} -> MAE(k=40)={m40} (degradation: +{diff})")

    best_row = df_case3.sort_values(by=["MAE", "RMSE"]).iloc[0]
    return int(best_row["k"]), df_case3


def evaluate_final_on_test(
    train_full_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_user_ids: list,
    results_dir: Path,
    method: str,
    beta: int,
    k: int,
):
    """
    Final Evaluation:
    Trains on train_full.csv and evaluates on test.csv using the winning
    (method, beta, k) hyperparameters. Saves baseline metrics for Section 3 comparison.
    """
    R_full, users, books, u2idx, b2idx = build_rating_matrix(train_full_df)
    target_test = test_df[test_df["user_id"].isin(target_user_ids)].copy()

    errors = []
    for uid in target_user_ids:
        t_idx = u2idx[uid]
        raw_cos, mcs, pcc, overlaps = compute_user_similarities(R_full, t_idx)
        sim_map = {"Raw_Cosine": raw_cos, "MCS": mcs, "PCC": pcc}
        disc_arr = apply_discount(sim_map[method], overlaps, beta)

        valid = np.where(~np.isnan(disc_arr))[0]
        top_idx = valid[np.argsort(-disc_arr[valid])][:k]
        top_neighbors = [(int(i), float(disc_arr[i])) for i in top_idx]

        user_rows = target_test[target_test["user_id"] == uid]
        for row in user_rows.itertuples(index=False):
            bid, actual = int(row.book_id), float(row.rating)
            if bid not in b2idx:
                continue
            pred = predict_rating_user_based(R_full, t_idx, b2idx[bid], top_neighbors)
            if not np.isnan(pred):
                errors.append(pred - actual)

    err_arr = np.array(errors, dtype=np.float64)
    final_summary = {
        "best_similarity_method": method,
        "best_beta": beta,
        "best_k": k,
        "test_total_pairs": int(len(target_test)),
        "test_predicted_pairs": int(len(err_arr)),
        "test_MAE": round(float(np.mean(np.abs(err_arr))), 4),
        "test_RMSE": round(float(np.sqrt(np.mean(err_arr ** 2))), 4),
        "test_Coverage_percent": round((len(err_arr) / len(target_test)) * 100.0, 2),
    }

    with open(results_dir / "s2_p1_final_test_baseline.json", "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2)

    print("\n=== FINAL TEST SET EVALUATION (train_full -> test.csv) ===")
    for key, val in final_summary.items():
        print(f"  {key}: {val}")

    return final_summary

if __name__ == "__main__":
    root = get_project_root()
    out_dir = root / "results"
    train_sub = pd.read_csv(root / "dataset" / "train_sub.csv")
    val_df = pd.read_csv(root / "dataset" / "validation.csv")

    with open(out_dir / "target_users.json", "r", encoding="utf-8") as f:
        target_data = json.load(f)

    target_users = [
        user["user_id"]
        for group in ["low_activity", "medium_activity", "high_activity"]
        for user in target_data[group]
    ]

    R_sub, users_list, books_list, u2idx, b2idx = build_rating_matrix(train_sub)
    analyze_ranking_reversals(R_sub, users_list, u2idx, target_users, out_dir, k=10)

    with open(out_dir / "s2_p1_ranking_reversals_5cases.json", "r", encoding="utf-8") as f:
        five_cases = json.load(f)
    print_two_detailed_examples(R_sub, users_list, u2idx, five_cases)

    evaluate_similarity_methods(train_sub, val_df, target_users, out_dir, k=10)

    run_case_study_2_discounting(train_sub, val_df, target_users, out_dir, betas=(5, 10, 20, 40), k=10)
    test_df = pd.read_csv(root / "dataset" / "test.csv")

    # Run Case Study 3 on both top contenders (MCS beta=10 and Raw_Cosine beta=20)
    best_k_mcs, _ = run_case_study_3_neighborhood_size(
        train_sub, val_df, target_users, out_dir, method="MCS", beta=10, k_values=(5, 10, 20, 40)
    )
    best_k_raw, _ = run_case_study_3_neighborhood_size(
        train_sub, val_df, target_users, out_dir, method="Raw_Cosine", beta=20, k_values=(5, 10, 20, 40)
    )

    # Final evaluation on test.csv using MCS (consistent with Section 3 setup)
    evaluate_final_on_test(
        pd.read_csv(root / "dataset" / "train_full.csv"),
        test_df,
        target_users,
        out_dir,
        method="MCS",
        beta=10,
        k=best_k_mcs,
    )