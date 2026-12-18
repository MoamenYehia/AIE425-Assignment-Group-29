"""
Author: Moamen Yehia
Student ID: 222101702
Course: AIE425 - Intelligent Recommender Systems
Module: section2_neighborhood_cf/user_based/part1_user_based_cf.py
Purpose: User-Based Collaborative Filtering (Raw Cosine, MCS, PCC) matching
         Lecture 6 formulas, with significance weighting (discount factor),
         neighborhood size sensitivity, deterministic tie-breaking, and
         final test evaluation.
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
    """Builds 2D rating matrix R (users x books) with NaN for unrated entries."""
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
    - Raw Cosine: co-rated items ONLY in BOTH numerator and denominator (Lecture 6, Slide 7).
    - MCS: full user means across all rated items (Lecture 6, Slide 14).
    - PCC: co-rated item means computed on-the-fly (Lecture 6, Slide 22).
    """
    num_users = R.shape[0]
    target_vec = R[target_idx]
    target_rated = ~np.isnan(target_vec)
    target_mean = np.nanmean(target_vec)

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

        # 1. Raw Cosine Similarity (co-rated items only in numerator & denominator)
        denom_raw = np.sqrt(np.sum(r_u ** 2)) * np.sqrt(np.sum(r_v ** 2))
        if denom_raw > 0:
            raw_cos[v] = np.sum(r_u * r_v) / denom_raw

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


def apply_discount(sim_array: np.ndarray, overlaps: np.ndarray, beta) -> np.ndarray:
    """Applies Significance Weighting: sim * min(|I_uv|, beta) / beta."""
    if beta is None:
        return sim_array.copy()
    discount_weight = np.minimum(overlaps, beta) / float(beta)
    return sim_array * discount_weight


def get_top_k_positive_indices(sim_array: np.ndarray, k: int, users: list = None) -> list:
    """
    Returns Top-k (matrix_idx, similarity) for POSITIVELY similar users only (sim > 0),
    using deterministic tie-breaking: (-similarity, user_id).
    """
    valid_indices = np.where((~np.isnan(sim_array)) & (sim_array > 0))[0]
    if users is not None:
        sorted_indices = sorted(
            valid_indices,
            key=lambda i: (-float(sim_array[i]), int(users[i])),
        )
    else:
        sorted_indices = sorted(
            valid_indices,
            key=lambda i: (-float(sim_array[i]), int(i)),
        )
    top_indices = sorted_indices[:k]
    return [(int(i), float(sim_array[i])) for i in top_indices]


def predict_rating_raw_cosine(R: np.ndarray, item_idx: int, top_neighbors_idx_sim: list) -> float:
    """
    Raw Cosine weighted-sum prediction WITHOUT mean-centering (Lecture 6, Slide 8).
    """
    num = 0.0
    den = 0.0
    for v_idx, sim in top_neighbors_idx_sim:
        if sim <= 0 or np.isnan(sim):
            continue
        r_vi = R[v_idx, item_idx]
        if not np.isnan(r_vi):
            num += sim * r_vi
            den += abs(sim)

    if den == 0.0:
        return np.nan
    return float(np.clip(num / den, 1.0, 5.0))


def predict_rating_mean_centered(
    R: np.ndarray,
    user_means: np.ndarray,
    target_idx: int,
    item_idx: int,
    top_neighbors_idx_sim: list,
) -> float:
    """
    Mean-centered weighted-average prediction for MCS and PCC (Lecture 6, Slides 15 & 23).
    """
    u_mean = user_means[target_idx]
    num = 0.0
    den = 0.0

    for v_idx, sim in top_neighbors_idx_sim:
        if sim <= 0 or np.isnan(sim):
            continue
        r_vi = R[v_idx, item_idx]
        if not np.isnan(r_vi):
            num += sim * (r_vi - user_means[v_idx])
            den += abs(sim)

    if den == 0.0:
        return np.nan
    return float(np.clip(u_mean + (num / den), 1.0, 5.0))


def predict_by_method(
    method: str,
    R: np.ndarray,
    user_means: np.ndarray,
    target_idx: int,
    item_idx: int,
    top_neighbors_idx_sim: list,
) -> float:
    """Dispatches to the exact lecture prediction formula for each similarity method."""
    if method == "Raw_Cosine":
        return predict_rating_raw_cosine(R, item_idx, top_neighbors_idx_sim)
    return predict_rating_mean_centered(R, user_means, target_idx, item_idx, top_neighbors_idx_sim)


def run_case_study_1(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    target_user_ids: list,
    results_dir: Path,
    k: int = 10,
):
    """
    Case Study 1:
    - Computes similarities and Top-k POSITIVE neighbors for all 30 target users.
    - Identifies and saves at least 5 ranking reversal cases + 2 detailed examples.
    - Evaluates Raw Cosine, MCS, and PCC on eval_df with NO discounting.
    """
    t0 = time.perf_counter()
    R, users, books, u2idx, b2idx = build_rating_matrix(train_df)
    user_means = np.nanmean(R, axis=1)
    target_eval = eval_df[eval_df["user_id"].isin(target_user_ids)].copy()

    base_sims = {}
    neighbors_cache = {"Raw_Cosine": {}, "MCS": {}, "PCC": {}}
    reversal_cases = []

    for uid in target_user_ids:
        t_idx = u2idx[uid]
        raw_cos, mcs, pcc, overlaps = compute_user_similarities(R, t_idx)
        base_sims[uid] = {
            "Raw_Cosine": raw_cos,
            "MCS": mcs,
            "PCC": pcc,
            "overlaps": overlaps,
        }

        top_raw = get_top_k_positive_indices(raw_cos, k, users=users)
        top_mcs = get_top_k_positive_indices(mcs, k, users=users)
        top_pcc = get_top_k_positive_indices(pcc, k, users=users)

        neighbors_cache["Raw_Cosine"][uid] = top_raw
        neighbors_cache["MCS"][uid] = top_mcs
        neighbors_cache["PCC"][uid] = top_pcc

        raw_ids = [users[i] for i, _ in top_raw]
        mcs_ids = [users[i] for i, _ in top_mcs]
        pcc_ids = [users[i] for i, _ in top_pcc]

        if raw_ids != mcs_ids or mcs_ids != pcc_ids:
            reversal_cases.append({
                "target_user_id": int(uid),
                "target_mean_rating": float(user_means[t_idx]),
                "target_rated_count": int(np.sum(~np.isnan(R[t_idx]))),
                "top10_raw_cosine": [(int(users[i]), float(s)) for i, s in top_raw],
                "top10_mcs": [(int(users[i]), float(s)) for i, s in top_mcs],
                "top10_pcc": [(int(users[i]), float(s)) for i, s in top_pcc],
            })

    sim_build_time = time.perf_counter() - t0

    five_cases = reversal_cases[:5]
    with open(results_dir / "s2_p1_ranking_reversals_5cases.json", "w", encoding="utf-8") as f:
        json.dump(five_cases, f, indent=2)

    # Save 2 detailed numerical examples
    detailed_rows = []
    for case in five_cases[:2]:
        u_id = case["target_user_id"]
        u_idx = u2idx[u_id]
        u_vec = R[u_idx]
        for method_name, key in [("Raw_Cosine", "top10_raw_cosine"), ("MCS", "top10_mcs"), ("PCC", "top10_pcc")]:
            if not case[key]:
                continue
            v_id, sim_val = case[key][0]
            v_idx = u2idx[v_id]
            v_vec = R[v_idx]
            common = (~np.isnan(u_vec)) & (~np.isnan(v_vec))
            detailed_rows.append({
                "target_user_id": u_id,
                "target_mean": float(user_means[u_idx]),
                "method": method_name,
                "top1_neighbor_id": v_id,
                "similarity": float(sim_val),
                "co_rated_count": int(np.sum(common)),
                "neighbor_mean": float(user_means[v_idx]),
                "sample_u_ratings": u_vec[common][:5].tolist(),
                "sample_v_ratings": v_vec[common][:5].tolist(),
            })
    pd.DataFrame(detailed_rows).to_csv(results_dir / "s2_p1_detailed_reversal_2cases.csv", index=False)

    print(f"\n=== CASE STUDY 1: RANKING REVERSALS (POSITIVE NEIGHBORS ONLY, sim_build={sim_build_time:.2f}s) ===")
    print(f"Target users with changed Top-{k} rankings: {len(reversal_cases)} / {len(target_user_ids)}")

    # Evaluate prediction accuracy (no discount)
    summary_rows = []
    total_cases = len(target_eval)
    for method in ["Raw_Cosine", "MCS", "PCC"]:
        t_p = time.perf_counter()
        errors = []
        for row in target_eval.itertuples(index=False):
            uid, bid, actual = int(row.user_id), int(row.book_id), float(row.rating)
            if bid not in b2idx:
                continue
            pred = predict_by_method(method, R, user_means, u2idx[uid], b2idx[bid], neighbors_cache[method][uid])
            if not np.isnan(pred):
                errors.append(pred - actual)
        pred_time = time.perf_counter() - t_p

        err_arr = np.array(errors, dtype=np.float64)
        summary_rows.append({
            "similarity_method": method,
            "k": k,
            "beta": "None",
            "requested_pairs": total_cases,
            "predicted_pairs": int(len(err_arr)),
            "MAE": float(np.mean(np.abs(err_arr))) if len(err_arr) > 0 else np.nan,
            "RMSE": float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) > 0 else np.nan,
            "Coverage_percent": float((len(err_arr) / total_cases) * 100.0) if total_cases > 0 else 0.0,
            "pred_time_sec": float(pred_time),
        })

    df_case1 = pd.DataFrame(summary_rows)
    df_case1.to_csv(results_dir / "s2_p1_case1_similarity_comparison.csv", index=False)
    print("\n=== CASE STUDY 1: PREDICTION COMPARISON (k=10, NO DISCOUNT) ===")
    print(df_case1.round(4).to_string(index=False))

    return R, users, books, u2idx, b2idx, user_means, base_sims, neighbors_cache


def run_case_study_2_discounting(
    R, user_means, u2idx, b2idx, base_sims, baseline_top10,
    val_df: pd.DataFrame, target_user_ids: list, results_dir: Path,
    betas=(5, 10, 20, 40), k: int = 10, users: list = None,
):
    """Case Study 2: Tests discount factors beta in {5, 10, 20, 40} on validation set."""
    target_val = val_df[val_df["user_id"].isin(target_user_ids)].copy()
    total_cases = len(target_val)

    # Baseline predictions for MCS to extract helped/hurt examples
    baseline_mcs_preds = {}
    for row in target_val.itertuples(index=False):
        uid, bid = int(row.user_id), int(row.book_id)
        if bid in b2idx:
            baseline_mcs_preds[(uid, bid)] = predict_by_method(
                "MCS", R, user_means, u2idx[uid], b2idx[bid], baseline_top10["MCS"][uid]
            )

    rows = []
    example_preds = {}

    for method in ["Raw_Cosine", "MCS", "PCC"]:
        for beta in betas:
            replaced_counts = []
            top_discounted = {}

            for uid in target_user_ids:
                disc_arr = apply_discount(base_sims[uid][method], base_sims[uid]["overlaps"], beta)
                top_d = get_top_k_positive_indices(disc_arr, k, users=users)
                top_discounted[uid] = top_d

                old_set = {idx for idx, _ in baseline_top10[method][uid]}
                new_set = {idx for idx, _ in top_d}
                replaced_counts.append(len(old_set - new_set))

            t_p = time.perf_counter()
            errors = []
            for row in target_val.itertuples(index=False):
                uid, bid, actual = int(row.user_id), int(row.book_id), float(row.rating)
                if bid not in b2idx:
                    continue
                pred = predict_by_method(method, R, user_means, u2idx[uid], b2idx[bid], top_discounted[uid])
                if method == "MCS" and beta == 10:
                    example_preds[(uid, bid)] = (pred, actual)
                if not np.isnan(pred):
                    errors.append(pred - actual)
            pred_time = time.perf_counter() - t_p

            avg_replaced = float(np.mean(replaced_counts)) if replaced_counts else 0.0
            err_arr = np.array(errors, dtype=np.float64)
            rows.append({
                "method": method,
                "beta": beta,
                "k": k,
                "avg_neighbors_replaced": avg_replaced,
                "pct_neighbors_replaced": (avg_replaced / k) * 100.0,
                "requested_pairs": total_cases,
                "predicted_pairs": int(len(err_arr)),
                "MAE": float(np.mean(np.abs(err_arr))) if len(err_arr) > 0 else np.nan,
                "RMSE": float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) > 0 else np.nan,
                "Coverage_percent": float((len(err_arr) / total_cases) * 100.0) if total_cases > 0 else 0.0,
                "pred_time_sec": float(pred_time),
            })

    df_case2 = pd.DataFrame(rows)
    df_case2.to_csv(results_dir / "s2_p1_case2_discount_factor.csv", index=False)
    print("\n=== CASE STUDY 2: DISCOUNT FACTOR RESULTS (VALIDATION SET, k=10) ===")
    print(df_case2.round(4).to_string(index=False))

    # Save helped & hurt examples (MCS, beta=10 vs no discount) with deterministic tie-breaking
    helped, hurt = [], []
    for (uid, bid), (new_p, actual) in example_preds.items():
        old_p = baseline_mcs_preds.get((uid, bid), np.nan)
        if not np.isnan(old_p) and not np.isnan(new_p):
            diff = abs(old_p - actual) - abs(new_p - actual)
            rec = {
                "user_id": uid,
                "book_id": bid,
                "actual": actual,
                "pred_no_discount": float(old_p),
                "pred_beta_10": float(new_p),
                "error_reduction": float(diff),
            }
            if diff > 0:
                helped.append(rec)
            elif diff < 0:
                hurt.append(rec)

    helped.sort(key=lambda x: (-x["error_reduction"], x["user_id"], x["book_id"]))
    hurt.sort(key=lambda x: (x["error_reduction"], x["user_id"], x["book_id"]))
    with open(results_dir / "s2_p1_discount_helped_hurt_examples.json", "w", encoding="utf-8") as f:
        json.dump({"helped_top5": helped[:5], "hurt_top5": hurt[:5]}, f, indent=2)

    return df_case2


def run_case_study_3_k_sensitivity(
    R, user_means, u2idx, b2idx, base_sims,
    val_df: pd.DataFrame, target_user_ids: list, results_dir: Path,
    method: str = "MCS", beta: int = 10, k_values=(5, 10, 20, 40), users: list = None,
):
    """Case Study 3: Tests k in {5, 10, 20, 40} and tracks users harmed by larger k."""
    target_val = val_df[val_df["user_id"].isin(target_user_ids)].copy()
    total_cases = len(target_val)

    sorted_neighbors = {}
    for uid in target_user_ids:
        disc_arr = apply_discount(base_sims[uid][method], base_sims[uid]["overlaps"], beta)
        sorted_neighbors[uid] = get_top_k_positive_indices(disc_arr, max(k_values), users=users)

    rows = []
    user_errors_by_k = {k: {uid: [] for uid in target_user_ids} for k in k_values}

    for k in k_values:
        t_p = time.perf_counter()
        errors = []
        evidence_counts = []
        for row in target_val.itertuples(index=False):
            uid, bid, actual = int(row.user_id), int(row.book_id), float(row.rating)
            if bid not in b2idx:
                continue
            b_idx = b2idx[bid]
            top_k = sorted_neighbors[uid][:k]
            n_evid = sum(1 for v_idx, s in top_k if s > 0 and not np.isnan(R[v_idx, b_idx]))
            evidence_counts.append(n_evid)
            pred = predict_by_method(method, R, user_means, u2idx[uid], b_idx, top_k)
            if not np.isnan(pred):
                errors.append(pred - actual)
                user_errors_by_k[k][uid].append(abs(pred - actual))
        pred_time = time.perf_counter() - t_p

        err_arr = np.array(errors, dtype=np.float64)
        rows.append({
            "method": method,
            "beta": beta,
            "k": k,
            "avg_rating_evidence_per_pair": float(np.mean(evidence_counts)) if evidence_counts else 0.0,
            "requested_pairs": total_cases,
            "predicted_pairs": int(len(err_arr)),
            "MAE": float(np.mean(np.abs(err_arr))) if len(err_arr) > 0 else np.nan,
            "RMSE": float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) > 0 else np.nan,
            "Coverage_percent": float((len(err_arr) / total_cases) * 100.0) if total_cases > 0 else 0.0,
            "pred_time_sec": float(pred_time),
        })

    df_case3 = pd.DataFrame(rows)
    df_case3.to_csv(results_dir / f"s2_p1_case3_k_sensitivity_{method}.csv", index=False)
    print(f"\n=== CASE STUDY 3: k SENSITIVITY ({method}, beta={beta}) ===")
    print(df_case3.round(4).to_string(index=False))

    # Save users harmed when increasing k from 10 to 40 with deterministic tie-breaking
    harmed = []
    if 10 in user_errors_by_k and 40 in user_errors_by_k:
        for uid in target_user_ids:
            e10, e40 = user_errors_by_k[10][uid], user_errors_by_k[40][uid]
            if e10 and e40:
                m10, m40 = float(np.mean(e10)), float(np.mean(e40))
                if m40 > m10:
                    harmed.append({"user_id": uid, "MAE_k10": m10, "MAE_k40": m40, "degradation": m40 - m10})
    harmed.sort(key=lambda x: (-x["degradation"], x["user_id"]))
    pd.DataFrame(harmed).to_csv(results_dir / f"s2_p1_harmed_users_k40_{method}.csv", index=False)

    # Select best k using 3-metric rule (Coverage >= 90%, then lowest MAE, RMSE, k)
    high_cov = df_case3[df_case3["Coverage_percent"] >= 90.0]
    pool = high_cov if len(high_cov) > 0 else df_case3
    best_k = int(pool.dropna(subset=["MAE"]).sort_values(by=["MAE", "RMSE", "k"]).iloc[0]["k"])
    return best_k, df_case3


def evaluate_final_test_suite(
    train_full_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_user_ids: list,
    results_dir: Path,
    selected_configs: list,
):
    """
    Evaluates frozen configurations (before & after discounting) on test.csv.
    Also writes s2_p1_final_test_baseline.json for MCS (beta=10, k=40) for Section 3.
    """
    R_full, users, books, u2idx, b2idx = build_rating_matrix(train_full_df)
    user_means = np.nanmean(R_full, axis=1)
    target_test = test_df[test_df["user_id"].isin(target_user_ids)].copy()
    total_cases = len(target_test)

    # Precompute full similarities once for the 30 target users
    full_sims = {}
    for uid in target_user_ids:
        raw_cos, mcs, pcc, overlaps = compute_user_similarities(R_full, u2idx[uid])
        full_sims[uid] = {"Raw_Cosine": raw_cos, "MCS": mcs, "PCC": pcc, "overlaps": overlaps}

    rows = []
    for method, beta, k in selected_configs:
        t_p = time.perf_counter()
        errors = []
        per_pair = {}
        for uid in target_user_ids:
            arr = full_sims[uid][method]
            if beta is not None:
                arr = apply_discount(arr, full_sims[uid]["overlaps"], beta)
            top_k = get_top_k_positive_indices(arr, k, users=users)

            user_rows = target_test[target_test["user_id"] == uid]
            for row in user_rows.itertuples(index=False):
                bid, actual = int(row.book_id), float(row.rating)
                if bid not in b2idx:
                    continue
                pred = predict_by_method(method, R_full, user_means, u2idx[uid], b2idx[bid], top_k)
                if not np.isnan(pred):
                    errors.append(pred - actual)
                    per_pair[(uid, bid)] = (pred, actual)
        pred_time = time.perf_counter() - t_p

        err_arr = np.array(errors, dtype=np.float64)
        res = {
            "method": method,
            "beta": beta if beta is not None else "None",
            "k": k,
            "test_total_pairs": total_cases,
            "test_predicted_pairs": int(len(err_arr)),
            "test_MAE": float(np.mean(np.abs(err_arr))) if len(err_arr) > 0 else np.nan,
            "test_RMSE": float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) > 0 else np.nan,
            "test_Coverage_percent": float((len(err_arr) / total_cases) * 100.0) if total_cases > 0 else 0.0,
            "pred_time_sec": float(pred_time),
        }
        rows.append(res)

        if method == "MCS" and beta == 10 and k == 40:
            baseline_json = {
                "best_similarity_method": method,
                "best_beta": beta,
                "best_k": k,
                "test_total_pairs": total_cases,
                "test_predicted_pairs": int(len(err_arr)),
                "test_MAE": round(res["test_MAE"], 4) if not np.isnan(res["test_MAE"]) else None,
                "test_RMSE": round(res["test_RMSE"], 4) if not np.isnan(res["test_RMSE"]) else None,
                "test_Coverage_percent": round(res["test_Coverage_percent"], 2),
            }
            with open(results_dir / "s2_p1_final_test_baseline.json", "w", encoding="utf-8") as f:
                json.dump(baseline_json, f, indent=2)
            # Save per-pair predictions for identical-pair comparison with Item-Based CF
            pd.DataFrame([
                {"user_id": u, "book_id": b, "actual": a, "user_cf_pred": p}
                for (u, b), (p, a) in sorted(per_pair.items())
            ]).to_csv(results_dir / "s2_p1_mcs_beta10_k40_test_predictions.csv", index=False)

    df_test = pd.DataFrame(rows)
    df_test.to_csv(results_dir / "s2_p1_final_test_comparison.csv", index=False)
    print("\n=== FINAL TEST SET COMPARISON (train_full -> test.csv) ===")
    print(df_test.round(4).to_string(index=False))
    return df_test


if __name__ == "__main__":
    root = get_project_root()
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_sub = pd.read_csv(root / "dataset" / "train_sub.csv")
    val_df = pd.read_csv(root / "dataset" / "validation.csv")
    train_full = pd.read_csv(root / "dataset" / "train_full.csv")
    test_df = pd.read_csv(root / "dataset" / "test.csv")

    target_users = load_target_user_ids(out_dir)

    R_sub, users_list, books_list, u2idx, b2idx, u_means, base_sims, baseline_top10 = run_case_study_1(
        train_sub, val_df, target_users, out_dir, k=10
    )

    run_case_study_2_discounting(
        R_sub, u_means, u2idx, b2idx, base_sims, baseline_top10,
        val_df, target_users, out_dir, betas=(5, 10, 20, 40), k=10, users=users_list,
    )

    best_k_mcs, _ = run_case_study_3_k_sensitivity(
        R_sub, u_means, u2idx, b2idx, base_sims, val_df, target_users, out_dir,
        method="MCS", beta=10, k_values=(5, 10, 20, 40), users=users_list,
    )
    best_k_raw, _ = run_case_study_3_k_sensitivity(
        R_sub, u_means, u2idx, b2idx, base_sims, val_df, target_users, out_dir,
        method="Raw_Cosine", beta=20, k_values=(5, 10, 20, 40), users=users_list,
    )

    frozen_configs = [
        ("Raw_Cosine", None, 10),
        ("MCS", None, 10),
        ("PCC", None, 10),
        ("Raw_Cosine", 20, best_k_raw),
        ("MCS", 10, best_k_mcs),
        ("PCC", 10, 10),
    ]
    evaluate_final_test_suite(train_full, test_df, target_users, out_dir, frozen_configs)