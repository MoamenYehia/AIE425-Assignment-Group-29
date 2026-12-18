"""
Author: Moamen Yehia
Student ID: 222101702
Course: AIE425 - Intelligent Recommender Systems
Module: section2_neighborhood_cf/significance_weighting/significance_weighting_analysis.py
Purpose: Unified Significance Weighting (discount factor) analysis across BOTH
         User-Based CF (Raw Cosine, MCS, PCC) and Item-Based CF (Adjusted Cosine)
         at fixed k=10 for beta in {None, 5, 10, 20, 40}:
         - Neighbor replacement rates & overlap statistics
         - Stability breakdown by user activity group and item popularity group
         - Prediction accuracy (MAE, RMSE, Coverage) & deltas vs. undiscounted baseline
         - Negative similarity discounting numerical evidence
         - Explicit documentation of 90% coverage fallback selection rule
         - Helped vs. hurt prediction case logs with deterministic tie-breaking
"""

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd


def _bootstrap_project_root() -> Path:
    current = Path(__file__).resolve().parent
    for parent in [current, *current.parents]:
        if (parent / "dataset").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise FileNotFoundError("Could not find project root containing 'dataset/'")


PROJECT_ROOT = _bootstrap_project_root()

from section2_neighborhood_cf.user_based.part1_user_based_cf import (
    apply_discount,
    build_rating_matrix,
    compute_user_similarities,
    get_top_k_positive_indices,
    predict_by_method,
)
from section2_neighborhood_cf.item_based.part2_item_based_cf import (
    apply_item_discount,
    compute_item_similarity_and_overlaps,
    get_top_k_positive_items,
    predict_rating_item_based,
    select_20_target_items,
)


def load_target_users_and_groups(results_dir: Path):
    with open(results_dir / "target_users.json", "r", encoding="utf-8") as f:
        target_data = json.load(f)
    user_ids = []
    group_map = {}
    for group in ["low_activity", "medium_activity", "high_activity"]:
        for user in target_data[group]:
            uid = int(user["user_id"])
            user_ids.append(uid)
            group_map[uid] = group
    return user_ids, group_map


def _select_best_beta(df_method: pd.DataFrame) -> dict:
    high_cov = df_method[df_method["Coverage_percent"] >= 90.0]
    fallback_used = len(high_cov) == 0
    pool = (high_cov if not fallback_used else df_method).dropna(subset=["MAE"]).copy()
    max_cov = float(df_method["Coverage_percent"].max()) if len(df_method) > 0 else 0.0
    if len(pool) == 0:
        return {
            "best_beta": None,
            "MAE": None,
            "RMSE": None,
            "Coverage_percent": 0.0,
            "max_validation_coverage_percent": round(max_cov, 2),
            "fallback_used_at_k10": True,
        }
    pool["_beta_order"] = pool["beta"].apply(lambda b: 0 if b == "None" else int(b))
    best = pool.sort_values(
        by=["RMSE", "MAE", "_beta_order"],
        ascending=[True, True, True],
    ).iloc[0]
    return {
        "best_beta": None if best["beta"] == "None" else int(best["beta"]),
        "MAE": round(float(best["MAE"]), 4),
        "RMSE": round(float(best["RMSE"]), 4),
        "Coverage_percent": round(float(best["Coverage_percent"]), 2),
        "max_validation_coverage_percent": round(max_cov, 2),
        "fallback_used_at_k10": bool(fallback_used),
    }


def _extract_helped_hurt(base_preds: dict, disc_preds: dict, top_n: int = 5) -> dict:
    helped, hurt = [], []
    for (uid, bid), (new_p, actual) in disc_preds.items():
        base_entry = base_preds.get((uid, bid))
        if base_entry is None:
            continue
        old_p, _ = base_entry
        if np.isnan(old_p) or np.isnan(new_p):
            continue
        err_red = abs(old_p - actual) - abs(new_p - actual)
        rec = {
            "user_id": int(uid),
            "book_id": int(bid),
            "actual": float(actual),
            "pred_no_discount": float(old_p),
            "pred_discounted": float(new_p),
            "error_reduction": float(err_red),
        }
        if err_red > 0:
            helped.append(rec)
        elif err_red < 0:
            hurt.append(rec)

    helped.sort(key=lambda x: (-x["error_reduction"], x["user_id"], x["book_id"]))
    hurt.sort(key=lambda x: (x["error_reduction"], x["user_id"], x["book_id"]))
    return {
        "helped_count": len(helped),
        "hurt_count": len(hurt),
        "helped_top": helped[:top_n],
        "hurt_top": hurt[:top_n],
    }


def save_negative_similarity_examples(
    base_sims: dict,
    users: list,
    target_user_ids: list,
    results_dir: Path,
    betas=(5, 10, 20, 40),
):
    """Logs real negative-similarity discounting examples for Audit Issue 5 (Q2.4 / Q2.8)."""
    neg_rows = []
    for uid in target_user_ids:
        overlaps = base_sims[uid]["overlaps"]
        for method in ["MCS", "PCC"]:
            sim_arr = base_sims[uid][method]
            valid_neg = np.where((~np.isnan(sim_arr)) & (sim_arr < 0) & (overlaps >= 2) & (overlaps < 5))[0]
            if len(valid_neg) == 0:
                continue
            cand_idx = int(valid_neg[0])
            orig_sim = float(sim_arr[cand_idx])
            n_ov = int(overlaps[cand_idx])
            row = {
                "target_user_id": int(uid),
                "candidate_user_id": int(users[cand_idx]),
                "method": method,
                "common_ratings": n_ov,
                "original_sim": round(orig_sim, 6),
                "remains_negative_and_excluded": True,
            }
            for b in betas:
                row[f"discounted_beta_{b}"] = round(orig_sim * (min(n_ov, b) / float(b)), 6)
            neg_rows.append(row)
            if len(neg_rows) >= 6:
                break
        if len(neg_rows) >= 6:
            break

    df_neg = pd.DataFrame(neg_rows)
    df_neg.to_csv(results_dir / "s2_sw_negative_similarity_examples.csv", index=False)
    print("\n=== NEGATIVE SIMILARITY DISCOUNTING EXAMPLES (AUDIT ISSUE 5 / Q2.4) ===")
    print(df_neg.to_string(index=False))
    return df_neg


def run_user_based_sw_analysis(
    R: np.ndarray,
    users: list,
    user_means: np.ndarray,
    u2idx: dict,
    b2idx: dict,
    val_df: pd.DataFrame,
    target_user_ids: list,
    user_group_map: dict,
    results_dir: Path,
    betas=(None, 5, 10, 20, 40),
    k: int = 10,
):
    """Runs unified Significance Weighting analysis for User-Based CF (Raw Cosine, MCS, PCC)."""
    target_val = val_df[val_df["user_id"].isin(target_user_ids)].copy()
    total_cases = len(target_val)
    methods = ["Raw_Cosine", "MCS", "PCC"]

    base_sims = {}
    baseline_top = {m: {} for m in methods}
    for uid in target_user_ids:
        t_idx = u2idx[uid]
        raw_cos, mcs, pcc, overlaps = compute_user_similarities(R, t_idx)
        base_sims[uid] = {
            "Raw_Cosine": raw_cos,
            "MCS": mcs,
            "PCC": pcc,
            "overlaps": overlaps,
        }
        for m in methods:
            baseline_top[m][uid] = get_top_k_positive_indices(base_sims[uid][m], k, users=users)

    # Save negative similarity discounting evidence (Audit Issue 5)
    save_negative_similarity_examples(base_sims, users, target_user_ids, results_dir, betas=(5, 10, 20, 40))

    summary_rows = []
    activity_rows = []
    helped_hurt_logs = {}

    for method in methods:
        base_preds = {}
        base_mae = np.nan
        base_rmse = np.nan

        for beta in betas:
            top_curr = {}
            replaced_per_user = []
            overlap_before_all = []
            overlap_after_all = []

            for uid in target_user_ids:
                overlaps = base_sims[uid]["overlaps"]
                base_list = baseline_top[method][uid]
                base_set = {idx for idx, _ in base_list}

                if beta is None:
                    curr_list = base_list
                else:
                    disc_arr = apply_discount(base_sims[uid][method], overlaps, beta)
                    curr_list = get_top_k_positive_indices(disc_arr, k, users=users)

                top_curr[uid] = curr_list
                curr_set = {idx for idx, _ in curr_list}
                replaced = len(base_set - curr_set)
                avg_ov_before = float(np.mean([int(overlaps[i]) for i, _ in base_list])) if base_list else 0.0
                avg_ov_after = float(np.mean([int(overlaps[i]) for i, _ in curr_list])) if curr_list else 0.0

                replaced_per_user.append(replaced)
                overlap_before_all.append(avg_ov_before)
                overlap_after_all.append(avg_ov_after)

                activity_rows.append({
                    "method": method,
                    "activity_group": user_group_map[uid],
                    "user_id": uid,
                    "beta": beta if beta is not None else "None",
                    "neighbors_replaced_out_of_k": replaced,
                    "pct_neighbors_replaced": (replaced / k) * 100.0,
                    "avg_overlap_before": avg_ov_before,
                    "avg_overlap_after": avg_ov_after,
                })

            t_p = time.perf_counter()
            errors = []
            curr_preds = {}
            for row in target_val.itertuples(index=False):
                uid, bid, actual = int(row.user_id), int(row.book_id), float(row.rating)
                if bid not in b2idx:
                    continue
                pred = predict_by_method(method, R, user_means, u2idx[uid], b2idx[bid], top_curr[uid])
                curr_preds[(uid, bid)] = (pred, actual)
                if not np.isnan(pred):
                    errors.append(pred - actual)
            pred_time = time.perf_counter() - t_p

            err_arr = np.array(errors, dtype=np.float64)
            mae = float(np.mean(np.abs(err_arr))) if len(err_arr) > 0 else np.nan
            rmse = float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) > 0 else np.nan
            cov = float((len(err_arr) / total_cases) * 100.0) if total_cases > 0 else 0.0

            if beta is None:
                base_preds = curr_preds
                base_mae = mae
                base_rmse = rmse
            else:
                helped_hurt_logs[f"{method}_beta_{beta}"] = _extract_helped_hurt(base_preds, curr_preds, top_n=5)

            avg_rep = float(np.mean(replaced_per_user)) if replaced_per_user else 0.0
            summary_rows.append({
                "family": "User-Based",
                "method": method,
                "beta": beta if beta is not None else "None",
                "k": k,
                "avg_neighbors_replaced": avg_rep,
                "pct_neighbors_replaced": (avg_rep / k) * 100.0,
                "avg_common_before": float(np.mean(overlap_before_all)) if overlap_before_all else 0.0,
                "avg_common_after": float(np.mean(overlap_after_all)) if overlap_after_all else 0.0,
                "requested_pairs": total_cases,
                "predicted_pairs": int(len(err_arr)),
                "MAE": mae,
                "RMSE": rmse,
                "MAE_delta_vs_none": (mae - base_mae) if (not np.isnan(mae) and not np.isnan(base_mae)) else np.nan,
                "RMSE_delta_vs_none": (rmse - base_rmse) if (not np.isnan(rmse) and not np.isnan(base_rmse)) else np.nan,
                "Coverage_percent": cov,
                "pred_time_sec": float(pred_time),
            })

    df_user_sw = pd.DataFrame(summary_rows)
    df_act_detail = pd.DataFrame(activity_rows)
    df_act_summary = df_act_detail.groupby(["method", "activity_group", "beta"], sort=False).agg(
        users_count=("user_id", "count"),
        avg_replaced=("neighbors_replaced_out_of_k", "mean"),
        avg_pct_replaced=("pct_neighbors_replaced", "mean"),
        avg_overlap_before=("avg_overlap_before", "mean"),
        avg_overlap_after=("avg_overlap_after", "mean"),
    ).reset_index()

    df_act_summary.to_csv(results_dir / "s2_sw_user_activity_stability.csv", index=False)
    with open(results_dir / "s2_sw_user_helped_hurt_examples.json", "w", encoding="utf-8") as f:
        json.dump(helped_hurt_logs, f, indent=2)

    return df_user_sw, df_act_summary


def run_item_based_sw_analysis(
    R: np.ndarray,
    books: list,
    user_means: np.ndarray,
    u2idx: dict,
    b2idx: dict,
    train_sub_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_user_ids: list,
    results_dir: Path,
    betas=(None, 5, 10, 20, 40),
    k: int = 10,
):
    """Runs unified Significance Weighting analysis for Item-Based CF (Adjusted Cosine)."""
    target_val = val_df[val_df["user_id"].isin(target_user_ids)].copy()
    total_cases = len(target_val)

    target_items_path = results_dir / "s2_p2_target_items_20.csv"
    if target_items_path.exists():
        target_items_df = pd.read_csv(target_items_path)
    else:
        target_items_df = select_20_target_items(train_sub_df, results_dir)

    S_raw, C = compute_item_similarity_and_overlaps(R)

    item_counts = np.sum(~np.isnan(R), axis=0)
    median_count = float(np.median(item_counts))

    base_top_items = {}
    for row in target_items_df.itertuples(index=False):
        bid = int(row.book_id)
        if bid in b2idx:
            base_top_items[bid] = get_top_k_positive_items(S_raw, C, b2idx[bid], books, k=k)

    summary_rows = []
    pop_stability_rows = []
    helped_hurt_logs = {}
    base_preds = {}
    base_mae = np.nan
    base_rmse = np.nan

    for beta in betas:
        S_curr = apply_item_discount(S_raw, C, beta)
        replaced_all = []
        ov_before_all = []
        ov_after_all = []

        for row in target_items_df.itertuples(index=False):
            bid = int(row.book_id)
            if bid not in b2idx:
                continue
            group = row.item_group
            base_list = base_top_items[bid]
            base_ids = {x["book_id"] for x in base_list}
            curr_list = base_list if beta is None else get_top_k_positive_items(S_curr, C, b2idx[bid], books, k=k)
            curr_ids = {x["book_id"] for x in curr_list}

            replaced = len(base_ids - curr_ids)
            ov_before = float(np.mean([x["common_raters"] for x in base_list])) if base_list else 0.0
            ov_after = float(np.mean([x["common_raters"] for x in curr_list])) if curr_list else 0.0

            replaced_all.append(replaced)
            ov_before_all.append(ov_before)
            ov_after_all.append(ov_after)

            pop_stability_rows.append({
                "item_group": group,
                "book_id": bid,
                "beta": beta if beta is not None else "None",
                "neighbors_replaced_out_of_k": replaced,
                "pct_neighbors_replaced": (replaced / k) * 100.0,
                "avg_common_before": ov_before,
                "avg_common_after": ov_after,
            })

        t_p = time.perf_counter()
        errors = []
        pop_errs, infreq_errs = [], []
        curr_preds = {}

        for row in target_val.itertuples(index=False):
            uid, bid, actual = int(row.user_id), int(row.book_id), float(row.rating)
            if bid not in b2idx:
                continue
            i_idx = b2idx[bid]
            pred = predict_rating_item_based(
                R, S_curr, user_means, u2idx[uid], i_idx, k=k, books=books
            )
            curr_preds[(uid, bid)] = (pred, actual)
            if not np.isnan(pred):
                err = pred - actual
                errors.append(err)
                if item_counts[i_idx] >= median_count:
                    pop_errs.append(abs(err))
                else:
                    infreq_errs.append(abs(err))
        pred_time = time.perf_counter() - t_p

        err_arr = np.array(errors, dtype=np.float64)
        mae = float(np.mean(np.abs(err_arr))) if len(err_arr) > 0 else np.nan
        rmse = float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) > 0 else np.nan
        cov = float((len(err_arr) / total_cases) * 100.0) if total_cases > 0 else 0.0

        if beta is None:
            base_preds = curr_preds
            base_mae = mae
            base_rmse = rmse
        else:
            helped_hurt_logs[f"Item_Adjusted_Cosine_beta_{beta}"] = _extract_helped_hurt(
                base_preds, curr_preds, top_n=5
            )

        avg_rep = float(np.mean(replaced_all)) if replaced_all else 0.0
        summary_rows.append({
            "family": "Item-Based",
            "method": "Item_Adjusted_Cosine",
            "beta": beta if beta is not None else "None",
            "k": k,
            "avg_neighbors_replaced": avg_rep,
            "pct_neighbors_replaced": (avg_rep / k) * 100.0,
            "avg_common_before": float(np.mean(ov_before_all)) if ov_before_all else 0.0,
            "avg_common_after": float(np.mean(ov_after_all)) if ov_after_all else 0.0,
            "requested_pairs": total_cases,
            "predicted_pairs": int(len(err_arr)),
            "MAE": mae,
            "RMSE": rmse,
            "MAE_delta_vs_none": (mae - base_mae) if (not np.isnan(mae) and not np.isnan(base_mae)) else np.nan,
            "RMSE_delta_vs_none": (rmse - base_rmse) if (not np.isnan(rmse) and not np.isnan(base_rmse)) else np.nan,
            "Coverage_percent": cov,
            "pred_time_sec": float(pred_time),
            "popular_items_MAE": float(np.mean(pop_errs)) if pop_errs else np.nan,
            "infrequent_items_MAE": float(np.mean(infreq_errs)) if infreq_errs else np.nan,
        })

    df_item_sw = pd.DataFrame(summary_rows)
    df_pop_detail = pd.DataFrame(pop_stability_rows)
    df_pop_summary = df_pop_detail.groupby(["item_group", "beta"], sort=False).agg(
        items_count=("book_id", "count"),
        avg_replaced=("neighbors_replaced_out_of_k", "mean"),
        avg_pct_replaced=("pct_neighbors_replaced", "mean"),
        avg_common_before=("avg_common_before", "mean"),
        avg_common_after=("avg_common_after", "mean"),
    ).reset_index()

    df_pop_summary.to_csv(results_dir / "s2_sw_item_popularity_stability.csv", index=False)
    with open(results_dir / "s2_sw_item_helped_hurt_examples.json", "w", encoding="utf-8") as f:
        json.dump(helped_hurt_logs, f, indent=2)

    return df_item_sw, df_pop_summary


if __name__ == "__main__":
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_sub = pd.read_csv(PROJECT_ROOT / "dataset" / "train_sub.csv")
    val_df = pd.read_csv(PROJECT_ROOT / "dataset" / "validation.csv")

    target_users, group_map = load_target_users_and_groups(out_dir)
    R_sub, users_list, books_list, u2idx, b2idx = build_rating_matrix(train_sub)
    u_means_sub = np.nanmean(R_sub, axis=1)

    betas_grid = (None, 5, 10, 20, 40)
    fixed_k = 10

    df_user_sw, df_act_sum = run_user_based_sw_analysis(
        R_sub, users_list, u_means_sub, u2idx, b2idx,
        val_df, target_users, group_map, out_dir,
        betas=betas_grid, k=fixed_k,
    )

    df_item_sw, df_pop_sum = run_item_based_sw_analysis(
        R_sub, books_list, u_means_sub, u2idx, b2idx,
        train_sub, val_df, target_users, out_dir,
        betas=betas_grid, k=fixed_k,
    )

    common_cols = [
        "family", "method", "beta", "k",
        "avg_neighbors_replaced", "pct_neighbors_replaced",
        "avg_common_before", "avg_common_after",
        "requested_pairs", "predicted_pairs",
        "MAE", "RMSE", "MAE_delta_vs_none", "RMSE_delta_vs_none",
        "Coverage_percent", "pred_time_sec",
    ]
    df_unified = pd.concat([df_user_sw[common_cols], df_item_sw[common_cols]], ignore_index=True)
    df_unified.to_csv(out_dir / "s2_sw_unified_comparison_k10.csv", index=False)

    best_by_method = {
        method: _select_best_beta(df_unified[df_unified["method"] == method])
        for method in ["Raw_Cosine", "MCS", "PCC", "Item_Adjusted_Cosine"]
    }
    sw_summary = {
        "fixed_k": fixed_k,
        "betas_tested": ["None", 5, 10, 20, 40],
        "formula": "discounted_sim = sim * min(|overlap|, beta) / beta",
        "selection_rule": (
            "1. Prioritize configurations with Coverage >= 90%. "
            "2. Fallback: if no configuration reaches 90% coverage (as occurs at fixed k=10 for all four methods), "
            "evaluate all valid configurations and select the lowest RMSE, resolving ties by MAE then smallest beta."
        ),
        "best_beta_at_k10": best_by_method,
    }
    with open(out_dir / "s2_sw_summary.json", "w", encoding="utf-8") as f:
        json.dump(sw_summary, f, indent=2)

    print("\n=== UNIFIED SIGNIFICANCE WEIGHTING COMPARISON (ALL METHODS, k=10) ===")
    print(df_unified.round(4).to_string(index=False))

    print("\n=== USER ACTIVITY STABILITY SUMMARY (k=10) ===")
    print(df_act_sum.round(2).to_string(index=False))

    print("\n=== ITEM POPULARITY STABILITY SUMMARY (k=10) ===")
    print(df_pop_sum.round(2).to_string(index=False))

    print("\n=== BEST BETA PER METHOD (FIXED k=10) ===")
    print(json.dumps(sw_summary, indent=2))