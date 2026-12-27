import networkx as nx
from core.graph_builder import money_only_digraph
from config import SEED


def _candidate_money_digraph(G, min_amount=5000.0):
    """
    Build a filtered DiGraph of material money edges (>= min_amount)
    so we don't waste time enumerating millions of tiny background loops.
    """
    DG = nx.DiGraph()
    for u, v, data in G.edges(data=True):
        if data.get("kind") != "money":
            continue
        amt = float(data.get("amount", 0.0))
        if amt < min_amount:
            continue
        if DG.has_edge(u, v):
            DG[u][v]["weight"] += amt
            DG[u][v]["txn_count"] += 1
        else:
            DG.add_edge(u, v, weight=amt, txn_count=1)
    return DG


def find_cycles(G, max_len=6, min_amount=5000.0, max_cycles=2000):
    """Find directed material money cycles of length 2..max_len."""
    DG = _candidate_money_digraph(G, min_amount=min_amount)
    cycles = []
    if DG.number_of_nodes() == 0:
        return cycles

    try:
        # NetworkX 3.x supports length_bound; fallback if not available
        gen = nx.simple_cycles(DG, length_bound=max_len)
    except TypeError:
        gen = nx.simple_cycles(DG)

    for c in gen:
        if 2 <= len(c) <= max_len:
            cycles.append(c)
            if len(cycles) >= max_cycles:
                break
    return cycles


def cycle_membership(G, min_amount=5000.0):
    """
    Returns:
      cycle_counts: dict account -> number of cycles it participates in
      cycles: list of cycles
    """
    cycles = find_cycles(G, min_amount=min_amount)
    counts = {}
    for c in cycles:
        for node in c:
            counts[node] = counts.get(node, 0) + 1
    return counts, cycles


def find_hubs(transfers, top_k=10):
    """Accounts with highest unique senders (fan-in) vs unique receivers (fan-out)."""
    in_uniq = transfers.groupby("receiver")["sender"].nunique()
    out_uniq = transfers.groupby("sender")["receiver"].nunique()
    hubs = in_uniq.sort_values(ascending=False).head(top_k)
    return [
        {
            "account_id": acc,
            "unique_senders": int(v),
            "unique_receivers": int(out_uniq.get(acc, 0)),
        }
        for acc, v in hubs.items()
    ]


def find_communities(G, min_amount=5000.0):
    """
    Louvain community detection on the material money graph (undirected).
    Filtering to >= 5000 removes random background noise so real rings form tight clusters.
    Returns:
      acc_to_comm: dict node -> community_id
      comm_sizes: dict community_id -> size
      comm_density: dict community_id -> internal edge density
    """
    DG = _candidate_money_digraph(G, min_amount=min_amount)
    U = DG.to_undirected()

    if U.number_of_nodes() == 0:
        return {}, {}, {}

    try:
        communities = nx.algorithms.community.louvain_communities(U, seed=SEED)
    except Exception:
        communities = nx.algorithms.community.greedy_modularity_communities(U)

    acc_to_comm = {}
    comm_sizes = {}
    comm_density = {}

    for cid, comm in enumerate(communities):
        comm_set = set(comm)
        for node in comm_set:
            acc_to_comm[node] = cid
        comm_sizes[cid] = len(comm_set)
        sub = U.subgraph(comm_set)
        n = sub.number_of_nodes()
        possible = n * (n - 1) / 2 if n > 1 else 1
        comm_density[cid] = round(sub.number_of_edges() / possible, 4)

    return acc_to_comm, comm_sizes, comm_density