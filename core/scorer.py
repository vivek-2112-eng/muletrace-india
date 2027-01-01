import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from config import FEATURE_COLS, SEED


def get_decision_path_text(dt, feature_names, row):
    """
    Extract a human-readable, simple-English decision path for one account row.
    Formats INR amounts, binary flags (Yes/No), and friendly feature names.
    """
    friendly = {
        "out_amount": "Money sent out",
        "in_amount": "Money received",
        "out_degree": "Outgoing transfers count",
        "in_degree": "Incoming transfers count",
        "passthrough_ratio": "Money passed-through ratio (out/in)",
        "below_10k_count": "Transfers just under INR 10k",
        "below_high_count": "Transfers just under INR 50k",
        "structuring_score": "Structuring ratio",
        "device_shared_count": "Accounts sharing same phone/device",
        "ip_shared_count": "Accounts sharing same IP",
        "fast_passthrough_count": "Fast pass-throughs (<60 min)",
        "is_dormant_hard": "Woke up after long dormancy",
        "dormancy_score": "Dormant days score",
        "unique_senders": "Unique senders",
        "unique_receivers": "Unique receivers",
        "fan_in_score": "Fan-in hub score",
        "velocity_score": "Max transfers in 24h",
        "in_cycle": "Part of a money loop",
        "cycle_count": "Number of money loops",
        "betweenness": "Network bridge score (betweenness)",
        "cluster_size": "Number of accounts in group",
        "cluster_density": "Group tightness (density)",
        "beneficiary_fanin_count": "Accounts converging on beneficiary",
        "roundtrip_within_48h": "Money returned within 48h",
    }

    binary_feats = {"in_cycle", "is_dormant_hard", "roundtrip_within_48h"}
    amount_feats = {"out_amount", "in_amount"}

    def fmt_val(fname, v):
        if fname in amount_feats:
            return f"INR {int(round(v)):,}"
        if fname in binary_feats:
            return "Yes" if v > 0.5 else "No"
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.3g}"

    tree = dt.tree_
    node = 0
    steps = []
    step_no = 1

    while tree.children_left[node] != tree.children_right[node]:
        feat_idx = tree.feature[node]
        thresh = tree.threshold[node]
        fname = feature_names[feat_idx]
        label = friendly.get(fname, fname.replace("_", " ").title())
        val = float(row.get(fname, 0.0))

        val_s = fmt_val(fname, val)
        thr_s = fmt_val(fname, thresh)

        if fname in binary_feats:
            if val <= thresh:
                steps.append(f"{step_no}. {label}: {val_s} (no loop/flag)")
                node = tree.children_left[node]
            else:
                steps.append(f"{step_no}. {label}: {val_s} (triggered)")
                node = tree.children_right[node]
        else:
            if val <= thresh:
                steps.append(f"{step_no}. {label}: {val_s} (below/equal to {thr_s})")
                node = tree.children_left[node]
            else:
                steps.append(f"{step_no}. {label}: {val_s} (above {thr_s})")
                node = tree.children_right[node]
        step_no += 1

    leaf_samples = int(tree.n_node_samples[node])

    X_one = pd.DataFrame([{c: float(row.get(c, 0.0)) for c in feature_names}])
    prob = float(dt.predict_proba(X_one)[0, 1])
    return " -> ".join(steps), leaf_samples, prob


def train_models(feats, max_depth=5):
    """
    Production scorer = DecisionTreeClassifier (explainable).
    RandomForest = black-box ceiling reference ONLY (not used for alerts).
    Ring-level split with hard zero-leakage assertion.
    """
    train = feats[feats["eval_split"] == "train"].copy()
    test = feats[feats["eval_split"] == "test"].copy()

    train_rings = set(train.loc[train["ring_id"] != "", "ring_id"])
    test_rings = set(test.loc[test["ring_id"] != "", "ring_id"])
    assert train_rings.isdisjoint(test_rings), (
        f"Ring leakage! overlap={train_rings.intersection(test_rings)}"
    )

    X_train = train[FEATURE_COLS].astype(float)
    y_train = train["is_mule"].astype(int)
    X_test = test[FEATURE_COLS].astype(float)
    y_test = test["is_mule"].astype(int).values

    dt = DecisionTreeClassifier(
        max_depth=max_depth,
        random_state=SEED,
        class_weight="balanced",
    )
    dt.fit(X_train, y_train)
    dt_probs = dt.predict_proba(X_test)[:, 1]

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=SEED,
        n_jobs=-1,
        class_weight="balanced",
    )
    rf.fit(X_train, y_train)
    rf_probs = rf.predict_proba(X_test)[:, 1]

    leaf_ids = dt.apply(X_test)
    leaf_samples = dt.tree_.n_node_samples[leaf_ids]
    confidence = np.where(leaf_samples < 5, "low", "high")

    test_out = test.copy()
    test_out["dt_score"] = dt_probs.round(4)
    test_out["rf_score"] = rf_probs.round(4)
    test_out["score"] = test_out["dt_score"]
    test_out["flagged"] = (dt_probs >= 0.5).astype(int)
    test_out["leaf_samples"] = leaf_samples.astype(int)
    test_out["confidence"] = confidence

    rules_text = export_text(dt, feature_names=FEATURE_COLS)

    importances = sorted(
        zip(FEATURE_COLS, rf.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )[:10]

    return dt, rf, test_out, y_test, rules_text, importances