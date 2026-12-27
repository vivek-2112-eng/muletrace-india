import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from config import FEATURE_COLS, SEED


def get_decision_path_text(dt, feature_names, row):
    """
    Extract human-readable decision path for a single account row.
    E.g.:
      in_cycle > 0.5 (val=1)
        -> betweenness > 0.012 (val=0.045) => MULE
    """
    tree = dt.tree_
    node = 0
    steps = []
    while tree.children_left[node] != tree.children_right[node]:
        feat_idx = tree.feature[node]
        thresh = tree.threshold[node]
        fname = feature_names[feat_idx]
        val = float(row.get(fname, 0.0))
        if val <= thresh:
            steps.append(f"{fname} <= {thresh:.4g}  (actual={val:.4g})")
            node = tree.children_left[node]
        else:
            steps.append(f"{fname} > {thresh:.4g}  (actual={val:.4g})")
            node = tree.children_right[node]
    leaf_samples = int(tree.n_node_samples[node])
    leaf_value = tree.value[node][0]
    probs = leaf_value / leaf_value.sum() if leaf_value.sum() > 0 else [0, 0]
    return " -> ".join(steps), leaf_samples, float(probs[1])


def train_models(feats, max_depth=5):
    """
    Production scorer = DecisionTreeClassifier (explainable).
    RandomForest = black-box ceiling reference ONLY (not used for alerts).
    Ring-level split with hard zero-leakage assertion.
    """
    train = feats[feats["eval_split"] == "train"].copy()
    test = feats[feats["eval_split"] == "test"].copy()

    # Hard zero-leakage assertion on ring IDs
    train_rings = set(train.loc[train["ring_id"] != "", "ring_id"])
    test_rings = set(test.loc[test["ring_id"] != "", "ring_id"])
    assert train_rings.isdisjoint(test_rings), (
        f"Ring leakage! overlap={train_rings.intersection(test_rings)}"
    )

    X_train = train[FEATURE_COLS].astype(float)
    y_train = train["is_mule"].astype(int)
    X_test = test[FEATURE_COLS].astype(float)
    y_test = test["is_mule"].astype(int).values

    # Explainable production model
    dt = DecisionTreeClassifier(
        max_depth=max_depth,
        random_state=SEED,
        class_weight="balanced",
    )
    dt.fit(X_train, y_train)
    dt_probs = dt.predict_proba(X_test)[:, 1]

    # Black-box ceiling reference (eval only)
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=SEED,
        n_jobs=-1,
        class_weight="balanced",
    )
    rf.fit(X_train, y_train)
    rf_probs = rf.predict_proba(X_test)[:, 1]

    # Leaf sample count & confidence calibration
    leaf_ids = dt.apply(X_test)
    leaf_samples = dt.tree_.n_node_samples[leaf_ids]
    confidence = np.where(leaf_samples < 5, "low", "high")

    test_out = test.copy()
    test_out["dt_score"] = dt_probs.round(4)
    test_out["rf_score"] = rf_probs.round(4)
    test_out["score"] = test_out["dt_score"]  # DT is the production scorer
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