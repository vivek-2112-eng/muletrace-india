import numpy as np
import pandas as pd
import networkx as nx
from core.graph_builder import money_only_digraph
from config import SEED


def extract_features(
    accounts,
    transfers,
    G,
    vel_map,
    cycle_counts,
    acc_to_comm,
    comm_sizes,
    comm_density,
):
    """
    Build the 24-feature per-account table used by our explainable model.
    """
    feats = accounts.set_index("account_id").copy()
    tr = transfers.copy()

    # 1-2. Degrees
    out_deg = tr.groupby("sender").size()
    in_deg = tr.groupby("receiver").size()
    feats["out_degree"] = feats.index.map(out_deg).fillna(0).astype(int)
    feats["in_degree"] = feats.index.map(in_deg).fillna(0).astype(int)

    # 3. Amounts + pass-through ratio
    out_amt = tr.groupby("sender")["amount"].sum()
    in_amt = tr.groupby("receiver")["amount"].sum()
    feats["out_amount"] = feats.index.map(out_amt).fillna(0.0).round(2)
    feats["in_amount"] = feats.index.map(in_amt).fillna(0.0).round(2)
    feats["passthrough_ratio"] = np.where(
        feats["in_amount"] > 0,
        (feats["out_amount"] / feats["in_amount"]).round(4),
        0.0,
    )

    # 4-5. Structuring counts
    below_10k = tr[tr["just_below_threshold"] == 1].groupby("sender").size()
    below_high = tr[tr["just_below_high"] == 1].groupby("sender").size()
    feats["below_10k_count"] = feats.index.map(below_10k).fillna(0).astype(int)
    feats["below_high_count"] = feats.index.map(below_high).fillna(0).astype(int)
    feats["structuring_score"] = (
        feats["below_10k_count"] / (feats["out_degree"] + 1)
    ).round(4)

    # 6-7. Shared devices & shared IPs (ignore "NA")
    acc_only = accounts.copy()
    valid_dev = acc_only[acc_only["device_id"].astype(str) != "NA"]
    dev_counts = valid_dev.groupby("device_id").size()
    feats["device_shared_count"] = (
        feats["device_id"].astype(str).map(dev_counts).fillna(0).astype(int)
    )

    valid_ip = acc_only[acc_only["ip"].astype(str) != "NA"]
    ip_counts = valid_ip.groupby("ip").size()
    feats["ip_shared_count"] = (
        feats["ip"].astype(str).map(ip_counts).fillna(0).astype(int)
    )

    # 8. Fast pass-through (<60 min)
    if "passthrough_within_window" in tr.columns:
        pt = tr[tr["passthrough_within_window"] == 1].groupby("receiver").size()
        feats["fast_passthrough_count"] = (
            feats.index.map(pt).fillna(0).astype(int)
        )
    else:
        feats["fast_passthrough_count"] = 0

    # 9-10. Dormancy
    feats["is_dormant_hard"] = (
        feats["tier"].isin(["hard", "stealth"]) & (feats["dormant_days"] > 15)
    ).astype(int)
    feats["dormancy_score"] = (feats["dormant_days"] / 30.0).round(4)

    # 11-13. Uniques + fan-in score
    us = tr.groupby("receiver")["sender"].nunique()
    ur = tr.groupby("sender")["receiver"].nunique()
    feats["unique_senders"] = feats.index.map(us).fillna(0).astype(int)
    feats["unique_receivers"] = feats.index.map(ur).fillna(0).astype(int)
    feats["fan_in_score"] = (
        feats["unique_senders"] / (feats["out_degree"] + 1)
    ).round(4)

    # 14. Velocity (rolling 24h max)
    feats["velocity_score"] = feats.index.map(vel_map).fillna(0).astype(int)

    # 15-16. Cycles
    feats["in_cycle"] = feats.index.map(
        lambda a: int(cycle_counts.get(a, 0) > 0)
    ).astype(int)
    feats["cycle_count"] = (
        feats.index.map(cycle_counts).fillna(0).astype(int)
    )

    # 17. Betweenness centrality on money graph
    DG = money_only_digraph(G)
    if DG.number_of_nodes() > 1:
        n_nodes = DG.number_of_nodes()
        if n_nodes > 200:
            bc = nx.betweenness_centrality(DG, k=200, seed=SEED)
        else:
            bc = nx.betweenness_centrality(DG)
        feats["betweenness"] = (
            feats.index.map(bc).fillna(0.0).round(5)
        )
    else:
        feats["betweenness"] = 0.0

    # 18-19. Community cluster size & density
    feats["cluster_size"] = feats.index.map(
        lambda a: comm_sizes.get(acc_to_comm.get(a, -1), 0)
    ).astype(int)
    feats["cluster_density"] = feats.index.map(
        lambda a: comm_density.get(acc_to_comm.get(a, -1), 0.0)
    ).astype(float)

    # 20. Beneficiary fan-in (distinct senders paying into a beneficiary)
    ben_txns = tr[tr["receiver_type"] == "beneficiary"]
    ben_fanin = ben_txns.groupby("receiver")["sender"].nunique()
    feats["beneficiary_fanin_count"] = (
        feats.index.map(ben_fanin).fillna(0).astype(int)
    )

    # 21. Roundtrip within 48h
    if "roundtrip_within_48h" in tr.columns:
        rt_sender = tr.groupby("sender")["roundtrip_within_48h"].max()
        rt_receiver = tr.groupby("receiver")["roundtrip_within_48h"].max()
        rt_any = pd.concat([rt_sender, rt_receiver], axis=1).max(axis=1)
        feats["roundtrip_within_48h"] = (
            feats.index.map(rt_any).fillna(0).astype(int)
        )
    else:
        feats["roundtrip_within_48h"] = 0

    # Ensure all numeric feature cols exist and are clean
    feats = feats.fillna(0)
    return feats.reset_index()