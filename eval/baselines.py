import numpy as np


def random_scores(n, seed=42):
    return np.random.RandomState(seed).rand(n)


def rule_scores_v1(feats):
    """Naive 4-rule bank baseline."""
    return (
        (feats["out_amount"] > 40000).astype(int).values
        + (feats["out_degree"] > 20).astype(int).values
        + (feats["device_shared_count"] > 1).astype(int).values
        + (feats["below_10k_count"] > 10).astype(int).values
    ).astype(float)


def rule_scores_v2(feats):
    """Stronger 7-rule baseline so beating it is meaningful."""
    return (
        (feats["out_amount"] > 40000).astype(int).values
        + (feats["out_degree"] > 20).astype(int).values
        + (feats["device_shared_count"] > 1).astype(int).values
        + (feats["below_10k_count"] > 10).astype(int).values
        + (feats["velocity_score"] > 15).astype(int).values
        + (feats["is_dormant_hard"] > 0).astype(int).values
        + (feats["passthrough_ratio"] > 0.9).astype(int).values
    ).astype(float)


def graph_only_scores(feats):
    """Ablation baseline: graph structure only (no time/amount structuring)."""
    return (
        feats["in_cycle"].astype(float) * 3.0
        + (feats["out_degree"] > 10).astype(float)
        + (feats["in_degree"] > 10).astype(float)
        + (feats["betweenness"] > 0.01).astype(float)
    ).values