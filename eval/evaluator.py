import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.tree import DecisionTreeClassifier
from eval.baselines import (
    random_scores,
    rule_scores_v1,
    rule_scores_v2,
    graph_only_scores,
)
from config import FEATURE_COLS, SEED


def precision_at_k(y_true, scores, k=20):
    k = min(k, len(y_true))
    order = np.argsort(-scores)[:k]
    return float(np.mean(y_true[order]))


def _eval_block(y_true, scores, threshold=0.5):
    preds = (scores >= threshold).astype(int)
    auc = (
        float(roc_auc_score(y_true, scores))
        if len(set(y_true)) > 1
        else 0.0
    )
    return {
        "P@10": round(precision_at_k(y_true, scores, 10), 3),
        "P@20": round(precision_at_k(y_true, scores, 20), 3),
        "Precision": round(float(precision_score(y_true, preds, zero_division=0)), 3),
        "Recall": round(float(recall_score(y_true, preds, zero_division=0)), 3),
        "F1": round(float(f1_score(y_true, preds, zero_division=0)), 3),
        "ROC-AUC": round(auc, 3),
    }


def compute_time_to_detection(test_df, transfers):
    """
    Realistic Time-to-Detection per ring:
    Minutes from ring's FIRST transaction to first suspicious trigger
    (pass-through / structuring / beneficiary payout) on any flagged member.
    """
    rows = []
    test_rings = sorted(set(test_df["ring_id"]) - {""})
    for rid in test_rings:
        ring_tr = transfers[transfers["ring_id"] == rid].sort_values("timestamp")
        if len(ring_tr) == 0:
            continue
        first_ts = ring_tr["timestamp"].min()
        tier = test_df.loc[test_df["ring_id"] == rid, "tier"].iloc[0]
        flagged_members = set(
            test_df.loc[
                (test_df["ring_id"] == rid) & (test_df["flagged"] == 1),
                "account_id",
            ].astype(str)
        )

        if not flagged_members:
            ttd_min = np.nan
        else:
            trig_mask = (
                ring_tr["sender"].astype(str).isin(flagged_members)
                | ring_tr["receiver"].astype(str).isin(flagged_members)
            )
            suspicious_mask = (
                (ring_tr.get("passthrough_within_window", 0) == 1)
                | (ring_tr.get("just_below_threshold", 0) == 1)
                | (ring_tr.get("just_below_high", 0) == 1)
                | (ring_tr.get("receiver_type", "") == "beneficiary")
            )
            triggers = ring_tr[trig_mask & suspicious_mask]
            if len(triggers) > 0:
                trig_ts = (
                    triggers.iloc[1]["timestamp"]
                    if len(triggers) > 1
                    else triggers.iloc[0]["timestamp"]
                )
            else:
                involved = ring_tr[trig_mask]
                trig_ts = involved["timestamp"].min() if len(involved) else first_ts
            ttd_min = round(max((trig_ts - first_ts).total_seconds() / 60.0, 0.0), 2)

        rows.append({"ring_id": rid, "tier": tier, "time_to_detection_min": ttd_min})

    per_ring = pd.DataFrame(rows)
    if len(per_ring) == 0:
        return per_ring, pd.DataFrame()

    per_tier = (
        per_ring.groupby("tier")["time_to_detection_min"]
        .agg(["median", "max"])
        .round(2)
        .reset_index()
    )
    return per_ring, per_tier


def run_ablation(feats):
    graph_cols = [
        "in_cycle", "cycle_count", "betweenness",
        "out_degree", "in_degree", "cluster_size", "cluster_density",
    ]
    time_cols = [
        "fast_passthrough_count", "velocity_score",
        "passthrough_ratio", "is_dormant_hard", "dormancy_score",
    ]
    struct_cols = [
        "below_10k_count", "below_high_count", "structuring_score",
    ]
    stages = [
        ("graph_only", graph_cols),
        ("graph_plus_time", graph_cols + time_cols),
        ("graph_plus_time_plus_structuring", graph_cols + time_cols + struct_cols),
        ("full_model", FEATURE_COLS),
    ]

    train = feats[feats["eval_split"] == "train"]
    test = feats[feats["eval_split"] == "test"]
    y_train = train["is_mule"].astype(int)
    y_test = test["is_mule"].astype(int).values

    rows = []
    for name, cols in stages:
        clf = DecisionTreeClassifier(
            max_depth=7,
            min_samples_leaf=2,
            random_state=SEED,
            class_weight="balanced",
        )
        clf.fit(train[cols].astype(float), y_train)
        probs = clf.predict_proba(test[cols].astype(float))[:, 1]
        preds = (probs >= 0.5).astype(int)
        rows.append({
            "stage": name,
            "n_features": len(cols),
            "P@20": round(precision_at_k(y_test, probs, 20), 3),
            "Recall": round(float(recall_score(y_test, preds, zero_division=0)), 3),
            "F1": round(float(f1_score(y_test, preds, zero_division=0)), 3),
        })
    return pd.DataFrame(rows)


def evaluate_models(test_df, y_test, transfers, feats):
    dt_scores = test_df["dt_score"].values
    rf_scores = test_df["rf_score"].values
    rand_scores = random_scores(len(y_test))
    r1 = rule_scores_v1(test_df)
    r2 = rule_scores_v2(test_df)
    g_only = graph_only_scores(test_df)

    model_results = {
        "DecisionTree (Production)": _eval_block(y_test, dt_scores, 0.5),
        "RandomForest (Ceiling Ref)": _eval_block(y_test, rf_scores, 0.5),
        "RuleBaseline_v2 (7 rules)": _eval_block(y_test, r2, 1.0),
        "RuleBaseline_v1 (4 rules)": _eval_block(y_test, r1, 1.0),
        "GraphOnlyBaseline": _eval_block(y_test, g_only, 2.0),
        "RandomBaseline": {
            "P@10": round(precision_at_k(y_test, rand_scores, 10), 3),
            "P@20": round(precision_at_k(y_test, rand_scores, 20), 3),
            "Precision": "-", "Recall": "-", "F1": "-", "ROC-AUC": "-",
        },
    }

    # Per-tier recall WITH counts (caught / total mules)
    tier_recall = {}
    for tier in ["easy", "medium", "hard", "stealth"]:
        sub = test_df[test_df["tier"] == tier]
        total_mules = int(sub["is_mule"].sum())
        caught = int(sub[sub["flagged"] == 1]["is_mule"].sum()) if total_mules > 0 else 0
        rec = round(caught / total_mules, 3) if total_mules > 0 else None
        tier_recall[tier] = {
            "caught": caught,
            "total_mules": total_mules,
            "recall": rec,
        }

    # Decoy false positive counts
    decoy_kinds = ["shared-phone", "shop", "family", "employer"]
    decoy_fp = {}
    for k in decoy_kinds:
        sub = test_df[test_df["kind"] == k]
        if len(sub) > 0:
            decoy_fp[k] = {
                "n_test": int(len(sub)),
                "false_positives": int(sub["flagged"].sum()),
                "fp_rate": round(float(sub["flagged"].mean()), 3),
            }
        else:
            decoy_fp[k] = {"n_test": 0, "false_positives": 0, "fp_rate": 0.0}

    decoy_fp["overall_negative_fp_rate"] = round(
        float(test_df.loc[test_df["is_mule"] == 0, "flagged"].mean()), 3
    )

    _, ttd_tier = compute_time_to_detection(test_df, transfers)
    ablation_df = run_ablation(feats)

    return model_results, tier_recall, decoy_fp, ttd_tier, ablation_df