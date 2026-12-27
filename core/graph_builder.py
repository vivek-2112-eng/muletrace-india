import networkx as nx


def build_graph(accounts, transfers):
    """
    Multi-modal graph:
    - Account/beneficiary nodes (ACCxxxx, BENxxx, SBENxxx)
    - Device nodes (DEV::DEVxxxx)
    - IP nodes (IP::10.x.x.x)
    Edges:
    - kind='money' (directed money flow)
    - kind='device' / kind='ip' (shared entity links)
    """
    G = nx.MultiDiGraph()

    # 1. Account & entity nodes from accounts table
    for _, row in accounts.iterrows():
        acc = str(row["account_id"])
        G.add_node(
            acc,
            node_type=row.get("kind", "normal"),
            is_mule=int(row.get("is_mule", 0)),
            ring_id=str(row.get("ring_id", "")),
            tier=str(row.get("tier", "")),
            city=str(row.get("city", "NA")),
        )
        dev = str(row.get("device_id", "NA"))
        if dev and dev != "NA":
            dev_node = f"DEV::{dev}"
            G.add_node(dev_node, node_type="device", is_mule=0)
            G.add_edge(acc, dev_node, kind="device", weight=0.0)

        ip = str(row.get("ip", "NA"))
        if ip and ip != "NA":
            ip_node = f"IP::{ip}"
            G.add_node(ip_node, node_type="ip", is_mule=0)
            G.add_edge(acc, ip_node, kind="ip", weight=0.0)

    # 2. Directed money flow edges
    for _, r in transfers.iterrows():
        sender = str(r["sender"])
        receiver = str(r["receiver"])

        # Ensure beneficiary or external nodes exist
        if sender not in G:
            G.add_node(sender, node_type="account", is_mule=0)
        if receiver not in G:
            G.add_node(receiver, node_type=str(r.get("receiver_type", "account")), is_mule=0)

        G.add_edge(
            sender,
            receiver,
            kind="money",
            amount=float(r["amount"]),
            timestamp=r["timestamp"],
            ring_id=str(r.get("ring_id", "")),
            is_ring=int(r.get("is_ring", 0)),
            channel=str(r.get("channel", "imps")),
            receiver_type=str(r.get("receiver_type", "account")),
            weight=float(r["amount"]),
        )

    return G


def subgraph_for_ring(G, transfers, ring_id):
    """Return subgraph containing all accounts/beneficiaries in a given ring."""
    rt = transfers[transfers["ring_id"] == ring_id]
    nodes = set(rt["sender"].astype(str)).union(set(rt["receiver"].astype(str)))
    nodes = [n for n in nodes if n in G]
    return G.subgraph(nodes).copy()


def money_only_digraph(G):
    """Simple DiGraph of money edges only (for cycles, betweenness, communities)."""
    DG = nx.DiGraph()
    for u, v, data in G.edges(data=True):
        if data.get("kind") != "money":
            continue
        if DG.has_edge(u, v):
            # Keep aggregate weight if multiple transfers exist
            DG[u][v]["weight"] += float(data.get("amount", 0.0))
            DG[u][v]["txn_count"] += 1
        else:
            DG.add_edge(
                u,
                v,
                weight=float(data.get("amount", 0.0)),
                txn_count=1,
            )
    return DG