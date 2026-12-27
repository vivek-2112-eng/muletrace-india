import pandas as pd
import networkx as nx
from config import FREEZE_TOP_K


def recommend_freeze(transfers, flagged_accounts, top_k=FREEZE_TOP_K):
    """
    Simulate removing each flagged account from ring transfers.
    Score = rings_broken * 10 + betweenness * 5.
    Returns top_k recommendations.
    """
    ring_txns = transfers[transfers["is_ring"] == 1].copy()
    if len(ring_txns) == 0 or len(flagged_accounts) == 0:
        return pd.DataFrame(
            columns=["account_id", "rings_broken", "txns_removed",
                     "betweenness", "freeze_priority"]
        )

    baseline_rings = ring_txns["ring_id"].nunique()

    # Betweenness on directed ring graph
    DG = nx.DiGraph()
    for _, r in ring_txns.iterrows():
        DG.add_edge(str(r["sender"]), str(r["receiver"]))
    bc = nx.betweenness_centrality(DG) if DG.number_of_nodes() > 1 else {}

    rows = []
    seen = set()
    for acc in flagged_accounts:
        acc = str(acc)
        if acc in seen:
            continue
        seen.add(acc)
        rem = ring_txns[
            (ring_txns["sender"].astype(str) != acc)
            & (ring_txns["receiver"].astype(str) != acc)
        ]
        remaining_rings = rem["ring_id"].nunique()
        broken = baseline_rings - remaining_rings
        txns_removed = len(ring_txns) - len(rem)
        b = float(bc.get(acc, 0.0))
        priority = broken * 10.0 + b * 5.0
        rows.append({
            "account_id": acc,
            "rings_broken": int(broken),
            "txns_removed": int(txns_removed),
            "betweenness": round(b, 4),
            "freeze_priority": round(priority, 3),
        })

    df = pd.DataFrame(rows).sort_values(
        ["freeze_priority", "rings_broken", "txns_removed"],
        ascending=False,
    )
    return df.head(top_k).reset_index(drop=True)