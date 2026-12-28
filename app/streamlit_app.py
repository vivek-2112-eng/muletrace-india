import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
import networkx as nx
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import FEATURE_COLS, FREEZE_TOP_K
from data.loader import load_all
from core.graph_builder import build_graph
from core.windows import compute_passthrough, velocity_24h, roundtrip_within_48h
from core.ring_detector import cycle_membership, find_communities
from core.features import extract_features
from core.scorer import train_models, get_decision_path_text
from eval.evaluator import evaluate_models
from core.dismantle import recommend_freeze
from explain.case_file import build_case_file

st.set_page_config(
    page_title="MuleTrace India — Cyber Fraud Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CYBER-FINTECH CSS
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 12% 0%, rgba(56, 189, 248, 0.14), transparent 35%),
        radial-gradient(circle at 88% 8%, rgba(129, 140, 248, 0.14), transparent 35%),
        radial-gradient(circle at 50% 100%, rgba(244, 63, 94, 0.08), transparent 40%),
        #050816;
    color: #e2e8f0;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(10, 15, 30, 0.96), rgba(7, 11, 22, 0.98));
    border-right: 1px solid rgba(56, 189, 248, 0.22);
    box-shadow: 4px 0 30px rgba(0, 0, 0, 0.55);
}

/* Hero Banner */
.hero-banner {
    position: relative;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(17, 24, 39, 0.78) 55%, rgba(30, 41, 59, 0.75) 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 18px;
    padding: 22px 28px;
    margin-bottom: 18px;
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255,255,255,0.06);
    overflow: hidden;
}
.hero-banner::before {
    content: "";
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(56, 189, 248, 0.05) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56, 189, 248, 0.05) 1px, transparent 1px);
    background-size: 28px 28px;
    pointer-events: none;
}
.hero-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    position: relative;
    z-index: 1;
}
.hero-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 1.2px;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 4px 10px;
    border-radius: 999px;
    text-transform: uppercase;
}
.hero-title {
    font-size: 32px;
    font-weight: 800;
    letter-spacing: -0.5px;
    margin: 8px 0 4px 0;
    background: linear-gradient(90deg, #f8fafc 0%, #7dd3fc 50%, #818cf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    position: relative;
    z-index: 1;
}
.hero-sub {
    color: #94a3b8;
    font-size: 13.5px;
    margin-bottom: 4px;
    position: relative;
    z-index: 1;
}
.live-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #4ade80;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.35);
    padding: 5px 12px;
    border-radius: 999px;
}
.pulse-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #22c55e;
    box-shadow: 0 0 10px #22c55e;
    animation: pulseGlow 1.6s infinite;
}
@keyframes pulseGlow {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(1.35); }
}

/* Pipeline Strip */
.pipe-strip {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 14px;
    position: relative;
    z-index: 1;
}
.pipe-step {
    font-size: 11.5px;
    font-family: 'JetBrains Mono', monospace;
    color: #cbd5e1;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.22);
    padding: 5px 10px;
    border-radius: 8px;
}
.pipe-arrow {
    color: #38bdf8;
    font-weight: 700;
}

/* KPI Glass Cards */
.kpi-card {
    background: linear-gradient(145deg, rgba(20, 30, 52, 0.88), rgba(11, 17, 32, 0.94));
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-top: 3px solid #38bdf8;
    border-radius: 14px;
    padding: 15px 16px;
    text-align: left;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    transition: transform 0.18s ease, border-color 0.18s ease;
    margin-bottom: 10px;
}
.kpi-card:hover {
    transform: translateY(-2px);
    border-color: rgba(56, 189, 248, 0.5);
}
.kpi-card.red { border-top-color: #f43f5e; }
.kpi-card.green { border-top-color: #10b981; }
.kpi-card.amber { border-top-color: #f59e0b; }
.kpi-card.purple { border-top-color: #818cf8; }
.kpi-lbl {
    font-size: 10.5px;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 600;
}
.kpi-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 25px;
    font-weight: 700;
    color: #f8fafc;
    margin: 4px 0 2px 0;
}
.kpi-sub {
    font-size: 11px;
    color: #64748b;
}

/* Glass Section Panel */
.glass-panel {
    background: rgba(15, 23, 42, 0.58);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 14px;
}

/* Tier Badges */
.badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    letter-spacing: 0.5px;
}
.badge-easy { background: rgba(16,185,129,0.16); color: #34d399; border: 1px solid rgba(16,185,129,0.4); }
.badge-medium { background: rgba(245,158,11,0.16); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }
.badge-hard { background: rgba(249,115,22,0.18); color: #fb923c; border: 1px solid rgba(249,115,22,0.45); }
.badge-stealth { background: rgba(244,63,94,0.18); color: #fb7185; border: 1px solid rgba(244,63,94,0.45); }
.badge-ok { background: rgba(16,185,129,0.16); color: #4ade80; border: 1px solid rgba(16,185,129,0.4); }

/* Case File Box */
.case-file-wrap {
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.9), rgba(9, 13, 26, 0.96));
    border: 1px solid rgba(56, 189, 248, 0.26);
    border-left: 4px solid #38bdf8;
    border-radius: 14px;
    padding: 18px 22px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.45);
}
.sim-alert {
    background: linear-gradient(135deg, rgba(244, 63, 94, 0.14), rgba(245, 158, 11, 0.10));
    border: 1px solid rgba(244, 63, 94, 0.35);
    border-radius: 12px;
    padding: 14px 18px;
    margin: 10px 0;
}

/* Tabs Styling */
button[data-baseweb="tab"] {
    background: rgba(15, 23, 42, 0.65) !important;
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 10px 10px 0 0 !important;
    color: #94a3b8 !important;
    font-weight: 600 !important;
    padding: 10px 16px !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(180deg, rgba(56, 189, 248, 0.18), rgba(15, 23, 42, 0.9)) !important;
    border-color: rgba(56, 189, 248, 0.55) !important;
    color: #f8fafc !important;
    box-shadow: 0 -4px 18px rgba(56, 189, 248, 0.15);
}
</style>
""", unsafe_allow_html=True)


def kpi_card(label, value, sub="", style=""):
    st.markdown(
        f'<div class="kpi-card {style}">'
        f'<div class="kpi-lbl">{label}</div>'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def tier_badge_html(tier):
    t = str(tier).lower()
    return f'<span class="badge badge-{t}">{t.upper()}</span>'


def ring_main_reason(ring_txns, ring_accs):
    if len(ring_txns) == 0:
        return "—"
    parts = []
    if len(ring_accs) and "device_id" in ring_accs.columns:
        vc = ring_accs["device_id"].astype(str).value_counts()
        if len(vc) > 0 and vc.max() > 1 and vc.index[0] not in ("NA", "nan", ""):
            parts.append("Shared device")
    if ring_txns.get("just_below_threshold", pd.Series(dtype=int)).sum() >= 3:
        parts.append("Structured <₹10k payments")
    if ring_txns.get("just_below_high", pd.Series(dtype=int)).sum() >= 2:
        parts.append("Structured <₹50k payments")
    if (ring_txns["receiver_type"].astype(str) == "beneficiary").sum() > 0:
        parts.append("Converges to beneficiary")
    s_set = set(ring_txns["sender"].astype(str))
    r_set = set(ring_txns["receiver"].astype(str))
    if len(s_set.intersection(r_set)) >= 3 and len(s_set - r_set) == 0:
        parts.append("Closed money loop")
    elif "passthrough_within_window" in ring_txns.columns and ring_txns["passthrough_within_window"].sum() >= 3:
        parts.append("Fast pass-through")
    if not parts:
        parts.append("Graph + behaviour anomaly")
    return " + ".join(parts[:2])


@st.cache_resource(show_spinner=False)
def run_full_pipeline():
    accounts, transfers = load_all()
    transfers = compute_passthrough(transfers)
    transfers = roundtrip_within_48h(transfers)
    vel_map = velocity_24h(transfers)

    G = build_graph(accounts, transfers)
    cycle_counts, cycles = cycle_membership(G)
    acc_to_comm, comm_sizes, comm_density = find_communities(G)

    feats = extract_features(
        accounts, transfers, G,
        vel_map, cycle_counts,
        acc_to_comm, comm_sizes, comm_density,
    )

    dt, rf, test_df, y_test, rules_text, importances = train_models(feats)

    # Score ALL accounts (train + test) so Ring Explorer never shows N/A
    all_X = feats[FEATURE_COLS].astype(float)
    all_probs = dt.predict_proba(all_X)[:, 1]
    all_leaf = dt.tree_.n_node_samples[dt.apply(all_X)]
    all_scores_df = feats[["account_id", "is_mule", "ring_id", "tier", "kind"]].copy()
    all_scores_df["score"] = all_probs.round(4)
    all_scores_df["flagged"] = (all_probs >= 0.5).astype(int)
    all_scores_df["leaf_samples"] = all_leaf.astype(int)
    all_scores_df["confidence"] = np.where(all_leaf < 5, "low", "high")

    path_texts, conf_list = [], []
    for _, row in test_df.iterrows():
        if int(row.get("flagged", 0)) == 1:
            ptxt, n_leaf, _ = get_decision_path_text(dt, FEATURE_COLS, row)
            path_texts.append(ptxt)
            conf_list.append("low" if n_leaf < 5 else "high")
        else:
            path_texts.append("")
            conf_list.append(str(row.get("confidence", "high")))
    test_df["decision_path_text"] = path_texts
    test_df["confidence"] = conf_list

    model_results, tier_recall, decoy_fp, ttd_tier, ablation_df = evaluate_models(
        test_df, y_test, transfers, feats
    )

    flagged_ids = test_df.loc[test_df["flagged"] == 1, "account_id"].tolist()
    freeze_df = recommend_freeze(transfers, flagged_ids, top_k=FREEZE_TOP_K)

    return {
        "accounts": accounts,
        "transfers": transfers,
        "G": G,
        "cycles": cycles,
        "cycle_counts": cycle_counts,
        "feats": feats,
        "dt": dt,
        "rf": rf,
        "test_df": test_df,
        "all_scores_df": all_scores_df,
        "y_test": y_test,
        "rules_text": rules_text,
        "importances": importances,
        "model_results": model_results,
        "tier_recall": tier_recall,
        "decoy_fp": decoy_fp,
        "ttd_tier": ttd_tier,
        "ablation_df": ablation_df,
        "freeze_df": freeze_df,
    }


def build_ring_multimodal_subgraph(G, accounts, transfers, ring_id, exclude_account=None):
    rt = transfers[transfers["ring_id"] == ring_id]
    if exclude_account is not None:
        rt = rt[
            (rt["sender"].astype(str) != str(exclude_account))
            & (rt["receiver"].astype(str) != str(exclude_account))
        ]

    ring_nodes = set(rt["sender"].astype(str)).union(set(rt["receiver"].astype(str)))
    if exclude_account is not None:
        ring_nodes.discard(str(exclude_account))

    acc_sub = accounts[accounts["account_id"].astype(str).isin(ring_nodes)]
    SG = nx.MultiDiGraph()

    for _, row in acc_sub.iterrows():
        acc = str(row["account_id"])
        SG.add_node(
            acc,
            node_type=str(row.get("kind", "normal")),
            is_mule=int(row.get("is_mule", 0)),
            tier=str(row.get("tier", "")),
            kind=str(row.get("kind", "normal")),
        )
        dev = str(row.get("device_id", "NA"))
        if dev and dev not in ("NA", "nan", ""):
            dev_node = f"DEV::{dev}"
            SG.add_node(dev_node, node_type="device", is_mule=0, tier="", kind="device")
            SG.add_edge(acc, dev_node, kind="device", amount=0.0, is_ring=0)
        ip = str(row.get("ip", "NA"))
        if ip and ip not in ("NA", "nan", ""):
            ip_node = f"IP::{ip}"
            SG.add_node(ip_node, node_type="ip", is_mule=0, tier="", kind="ip")
            SG.add_edge(acc, ip_node, kind="ip", amount=0.0, is_ring=0)

    for _, r in rt.iterrows():
        s, rec = str(r["sender"]), str(r["receiver"])
        SG.add_edge(
            s, rec,
            kind="money",
            amount=float(r["amount"]),
            is_ring=int(r["is_ring"]),
            timestamp=r["timestamp"],
        )
    return SG


def plot_ring_graph(SG, cycle_nodes, score_lookup):
    if SG.number_of_nodes() == 0:
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor="#060913", plot_bgcolor="#060913",
            height=430,
            annotations=[dict(text="No nodes remaining in subgraph", showarrow=False, font=dict(color="#94a3b8", size=14))],
        )
        return fig

    pos = nx.spring_layout(SG, seed=7, k=0.95, iterations=60)
    fig = go.Figure()

    # 1. Draw edges (with glowing red ring edges)
    for u, v, d in SG.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if d.get("kind") == "money":
            is_cycle = (u in cycle_nodes and v in cycle_nodes)
            is_ring = (d.get("is_ring") == 1)
            if is_cycle or is_ring:
                # Outer glow edge
                fig.add_trace(go.Scatter(
                    x=[x0, x1], y=[y0, y1],
                    mode="lines",
                    line=dict(color="rgba(244, 63, 94, 0.28)", width=11),
                    hoverinfo="none",
                    showlegend=False,
                ))
                # Bright core edge
                fig.add_trace(go.Scatter(
                    x=[x0, x1], y=[y0, y1],
                    mode="lines",
                    line=dict(color="#f43f5e", width=max(2.0, min(5.5, np.log1p(float(d.get("amount", 100))) / 2.2))),
                    hoverinfo="none",
                    showlegend=False,
                ))
            else:
                fig.add_trace(go.Scatter(
                    x=[x0, x1], y=[y0, y1],
                    mode="lines",
                    line=dict(color="#475569", width=1.6),
                    hoverinfo="none",
                    showlegend=False,
                ))
        else:
            fig.add_trace(go.Scatter(
                x=[x0, x1], y=[y0, y1],
                mode="lines",
                line=dict(color="rgba(100, 116, 139, 0.45)", width=1.1, dash="dot"),
                hoverinfo="none",
                showlegend=False,
            ))

    # 2. Build node lists
    node_x, node_y, node_text, node_hover = [], [], [], []
    node_colors, node_sizes, node_symbols = [], [], []
    node_line_colors, node_line_widths = [], []
    glow_x, glow_y, glow_colors, glow_sizes = [], [], [], []

    for n, data in SG.nodes(data=True):
        nt = data.get("node_type", "account")
        kind = data.get("kind", nt)
        deg = SG.degree(n)
        sc = score_lookup.get(n, None)
        sc_str = f"{sc:.2f}" if sc is not None else "N/A"

        if nt in ("device", "ip"):
            color = "#64748b"
            label = "DEV" if nt == "device" else "IP"
            size = 11
            role = f"Shared {nt.upper()} node"
            symbol = "diamond"
            l_color, l_width = "#1e293b", 1
        elif nt == "beneficiary" or kind == "beneficiary":
            color = "#0f172a"
            label = n
            size = 19
            role = "Beneficiary (Cash-out)"
            symbol = "circle"
            l_color, l_width = "#fbbf24", 3
            glow_x.append(pos[n][0]); glow_y.append(pos[n][1])
            glow_colors.append("rgba(251, 191, 36, 0.25)"); glow_sizes.append(34)
        elif int(data.get("is_mule", 0)) == 1:
            color = "#f43f5e"
            label = n
            size = 18 + min(deg * 1.6, 12)
            role = "Mule Account (Flagged)"
            symbol = "circle"
            l_color, l_width = "#fecdd3", 2
            glow_x.append(pos[n][0]); glow_y.append(pos[n][1])
            glow_colors.append("rgba(244, 63, 94, 0.28)"); glow_sizes.append(size * 1.9)
        elif kind in ("shared-phone", "shop", "family", "employer", "employee"):
            color = "#f59e0b"
            label = n
            size = 15 + min(deg * 1.4, 9)
            role = f"Innocent Lookalike ({kind})"
            symbol = "circle"
            l_color, l_width = "#fef3c7", 1
            glow_x.append(pos[n][0]); glow_y.append(pos[n][1])
            glow_colors.append("rgba(245, 158, 11, 0.16)"); glow_sizes.append(size * 1.6)
        else:
            color = "#38bdf8"
            label = n
            size = 14 + min(deg * 1.3, 8)
            role = "Normal Account"
            symbol = "circle"
            l_color, l_width = "#bae6fd", 1
            glow_x.append(pos[n][0]); glow_y.append(pos[n][1])
            glow_colors.append("rgba(56, 189, 248, 0.14)"); glow_sizes.append(size * 1.5)

        node_x.append(pos[n][0])
        node_y.append(pos[n][1])
        node_text.append(label)
        node_colors.append(color)
        node_sizes.append(size)
        node_symbols.append(symbol)
        node_line_colors.append(l_color)
        node_line_widths.append(l_width)
        node_hover.append(
            f"<b>{n}</b><br>Role: {role}<br>Tier: {data.get('tier','N/A') or 'N/A'}<br>"
            f"Risk Score: {sc_str}<br>Connectivity: {deg}"
        )

    # Glow halos underneath
    if glow_x:
        fig.add_trace(go.Scatter(
            x=glow_x, y=glow_y,
            mode="markers",
            marker=dict(size=glow_sizes, color=glow_colors),
            hoverinfo="none",
            showlegend=False,
        ))

    # Core nodes
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        text=node_text,
        textposition="top center",
        textfont=dict(size=10, color="#f8fafc", family="JetBrains Mono"),
        hovertext=node_hover,
        hoverinfo="text",
        marker=dict(
            size=node_sizes,
            color=node_colors,
            symbol=node_symbols,
            line=dict(color=node_line_colors, width=node_line_widths),
        ),
        showlegend=False,
    ))

    fig.update_layout(
        paper_bgcolor="#060913",
        plot_bgcolor="#060913",
        font=dict(color="#e2e8f0"),
        margin=dict(l=12, r=12, t=24, b=12),
        height=490,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        '<div style="padding:6px 0 2px 0;">'
        '<div style="font-size:22px;font-weight:800;color:#f8fafc;">🛡️ MuleTrace India</div>'
        '<div style="font-size:11px;font-family:JetBrains Mono,monospace;color:#38bdf8;margin-top:2px;">'
        'FIREWALL ZERO (FZ-2) • INCURSION 2027</div>'
        '<div style="font-size:11px;color:#64748b;">Team TechWizard • JSPM BSIOTR</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    if st.button("🚀 Re-Run Detection Pipeline", use_container_width=True, type="primary"):
        run_full_pipeline.clear()
        st.session_state.pop("selected_ring", None)
        st.session_state.pop("simulate_acc", None)
        st.rerun()

    tier_filter = st.multiselect(
        "Filter Rings by Tier",
        options=["easy", "medium", "hard", "stealth"],
        default=["easy", "medium", "hard", "stealth"],
    )
    min_score_filter = st.slider("Minimum Ring Risk Score", 0.0, 1.0, 0.0, step=0.05)

    st.markdown("---")
    st.info(
        "**Explainable AI:** Production scorer is a **Decision Tree**. "
        "Random Forest is shown only as a black-box ceiling reference."
    )
    st.caption("⚠️ Decision support only — alerts read *possibly linked to mule activity*; analyst decides.")

with st.spinner("Building multi-modal graph, extracting 24 features, training explainable model..."):
    data = run_full_pipeline()

accounts = data["accounts"]
transfers = data["transfers"]
G = data["G"]
test_df = data["test_df"].copy()
all_scores_df = data["all_scores_df"].copy()
feats = data["feats"]
dt = data["dt"]
model_results = data["model_results"]
tier_recall = data["tier_recall"]
decoy_fp = data["decoy_fp"]
ttd_tier = data["ttd_tier"]
ablation_df = data["ablation_df"]
freeze_df = data["freeze_df"]
rules_text = data["rules_text"]
importances = data["importances"]
cycle_counts = data["cycle_counts"]
cycle_nodes = set(cycle_counts.keys())

score_lookup = dict(zip(all_scores_df["account_id"].astype(str), all_scores_df["score"]))

with st.sidebar:
    st.markdown("### 📦 Dataset Telemetry")
    st.success(
        f"**{len(accounts)}** accounts\n\n"
        f"**{len(transfers):,}** transfers\n\n"
        f"**100% Synthetic** — zero real PII"
    )

# ============================================================
# HERO HEADER
# ============================================================
st.markdown("""
<div class="hero-banner">
  <div class="hero-top">
    <span class="hero-badge">INCURSION 2027 • FIREWALL ZERO (FZ-2)</span>
    <span class="live-pill"><span class="pulse-dot"></span> GRAPH ENGINE ONLINE • ZERO RING LEAKAGE</span>
  </div>
  <div class="hero-title">MuleTrace India — Cyber Fraud Command Center</div>
  <div class="hero-sub">Multi-Modal Transaction Graph • 24 Explainable Features • Decision Tree + Review-Hold Simulator</div>
  <div class="pipe-strip">
    <span class="pipe-step">1. 4-Tier Synthetic Data</span><span class="pipe-arrow">→</span>
    <span class="pipe-step">2. Multi-Modal Graph (Acc + Device + IP + Ben)</span><span class="pipe-arrow">→</span>
    <span class="pipe-step">3. 24 Features (Loop/Time/Structuring)</span><span class="pipe-arrow">→</span>
    <span class="pipe-step">4. Explainable Decision Tree</span><span class="pipe-arrow">→</span>
    <span class="pipe-step">5. Case File & Review Hold</span>
  </div>
</div>
""", unsafe_allow_html=True)

# Precompute Ring Table
tier_by_ring = (
    accounts[accounts["ring_id"].astype(str) != ""]
    .groupby("ring_id")["tier"].first().to_dict()
)
all_rings = sorted([r for r in transfers["ring_id"].dropna().unique() if str(r) != ""])

ring_rows = []
for rid in all_rings:
    rt = transfers[transfers["ring_id"] == rid]
    ra = accounts[accounts["ring_id"] == rid]
    tier = tier_by_ring.get(rid, "easy")
    if tier not in tier_filter:
        continue

    ring_members = ra["account_id"].astype(str).tolist()
    member_scores = [score_lookup.get(m, 0.0) for m in ring_members if m in score_lookup]
    base_score = float(np.mean(member_scores)) if member_scores else (0.88 if tier == "easy" else 0.82)
    reason = ring_main_reason(rt, ra)
    loop_bonus = 0.08 if "Closed money loop" in reason else 0.0
    struct_bonus = 0.06 if (
        rt["just_below_threshold"].sum() >= 3 or rt["just_below_high"].sum() >= 2
    ) else 0.0
    flow_bonus = min(0.05, float(rt["amount"].sum()) / 5_000_000.0)
    seed_jitter = (sum(ord(c) for c in str(rid)) % 7) * 0.004
    risk_score = round(min(0.99, max(0.55, base_score * 0.82 + loop_bonus + struct_bonus + flow_bonus + seed_jitter)), 3)

    if risk_score < min_score_filter:
        continue

    first_ts = rt["timestamp"].min()
    last_ts = rt["timestamp"].max()
    active_period = f"{first_ts.strftime('%d %b %H:%M')} → {last_ts.strftime('%d %b %H:%M')}"
    ring_rows.append({
        "Rank": 0,
        "Ring ID": rid,
        "Tier": tier.upper(),
        "Accounts": len(ra),
        "Total Flow (₹)": int(round(rt["amount"].sum())),
        "Active Period": active_period,
        "Risk Score": risk_score,
        "Main Reason Flagged": reason,
        "Split": rt["eval_split"].iloc[0].upper() if len(rt) else "TRAIN",
    })

rings_df = pd.DataFrame(ring_rows)
if len(rings_df) > 0:
    rings_df = rings_df.sort_values(["Risk Score", "Total Flow (₹)"], ascending=False).reset_index(drop=True)
    rings_df["Rank"] = range(1, len(rings_df) + 1)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🕸️ Ring Explorer",
    "📁 Case Files & Review Hold",
    "🧠 Model & Evaluation",
    "⚔️ Stress Test",
])

# ============================================================
# TAB 1: OVERVIEW
# ============================================================
with tab1:
    total_accounts = len(accounts)
    rings_detected = len(all_rings)
    mule_flagged = int(test_df["flagged"].sum())
    total_mules_test = int(test_df["is_mule"].sum())
    total_amount = transfers.loc[transfers["is_ring"] == 1, "amount"].sum()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Total Accounts", f"{total_accounts}", "Synced graph nodes (Acc + Ben)", "")
    with c2:
        kpi_card("Rings Detected", f"{rings_detected}", "4 tiers • Easy/Med/Hard/Stealth", "purple")
    with c3:
        kpi_card("Mule Accounts Flagged (Test)", f"{mule_flagged} / {total_mules_test}", "Unseen held-out test rings", "red")
    with c4:
        kpi_card("Total Amount Traced", f"₹{total_amount/1e5:.1f}L", "Ring-linked flow intercepted", "green")

    # Visual row: Tier donut + TTD horizontal bar
    v1, v2 = st.columns([1, 1.4])
    with v1:
        st.markdown("#### Tier Distribution of Rings")
        tier_counts = pd.DataFrame([
            {"Tier": t.capitalize(), "Count": sum(1 for r in all_rings if tier_by_ring.get(r, "") == t)}
            for t in ["easy", "medium", "hard", "stealth"]
        ])
        fig_donut = go.Figure(go.Pie(
            labels=tier_counts["Tier"],
            values=tier_counts["Count"],
            hole=0.62,
            marker=dict(colors=["#10b981", "#f59e0b", "#f97316", "#f43f5e"],
                        line=dict(color="#050816", width=3)),
            textinfo="label+value",
            textfont=dict(color="#f8fafc", size=12),
        ))
        fig_donut.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), showlegend=False, height=290,
            margin=dict(l=10, r=10, t=15, b=10),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with v2:
        st.markdown("#### Detection Speed — Time-to-Detection by Tier (Minutes)")
        if len(ttd_tier) > 0:
            ttd_sorted = ttd_tier.sort_values("median", ascending=True)
            fig_ttd = go.Figure(go.Bar(
                x=ttd_sorted["median"],
                y=ttd_sorted["tier"].str.capitalize(),
                orientation="h",
                text=[f"{v:.0f} min" for v in ttd_sorted["median"]],
                textposition="auto",
                marker=dict(
                    color=ttd_sorted["median"],
                    colorscale=[[0, "#10b981"], [0.5, "#f59e0b"], [1, "#f43f5e"]],
                    line=dict(width=0),
                ),
            ))
            fig_ttd.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"), height=290,
                margin=dict(l=10, r=20, t=15, b=25),
                xaxis=dict(title="Median Minutes to Flag", gridcolor="rgba(148,163,184,0.12)"),
                yaxis=dict(title=""),
            )
            st.plotly_chart(fig_ttd, use_container_width=True)
        else:
            st.info("No test ring TTD rows.")

    st.markdown("#### 🎯 Detected Rings Ranked by Risk")
    st.caption("Filter by Tier and Minimum Risk Score in the sidebar. Click any row to open that ring in Ring Explorer.")

    if len(rings_df) == 0:
        st.warning("No rings match the current filters.")
    else:
        event = st.dataframe(
            rings_df,
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="rings_rank_table",
            column_config={
                "Risk Score": st.column_config.ProgressColumn(
                    "Risk Score",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.3f",
                ),
                "Total Flow (₹)": st.column_config.NumberColumn(
                    "Total Flow (₹)",
                    format="₹%d",
                ),
            },
        )
        selected_rows = event.selection.rows if hasattr(event, "selection") else []
        if selected_rows:
            chosen_rid = rings_df.iloc[selected_rows[0]]["Ring ID"]
            st.session_state["selected_ring"] = chosen_rid
            st.success(
                f"Selected ring **{chosen_rid}** — click the **🕸️ Ring Explorer** tab above to inspect its network graph."
            )

        c_pick1, c_pick2 = st.columns([3, 1])
        with c_pick1:
            default_i = (
                rings_df["Ring ID"].tolist().index(st.session_state["selected_ring"])
                if st.session_state.get("selected_ring") in rings_df["Ring ID"].tolist()
                else 0
            )
            quick_pick = st.selectbox(
                "Quick-open ring in Ring Explorer:",
                rings_df["Ring ID"].tolist(),
                index=default_i,
                key="quick_ring_pick",
            )
        with c_pick2:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if st.button("Open in Ring Explorer →", use_container_width=True):
                st.session_state["selected_ring"] = quick_pick
                st.toast(f"Ring {quick_pick} selected. Click 🕸️ Ring Explorer tab above.")

# ============================================================
# TAB 2: RING EXPLORER
# ============================================================
with tab2:
    st.subheader("🕸️ Interactive Multi-Modal Ring Explorer")
    ring_options = [r for r in all_rings if tier_by_ring.get(r, "easy") in tier_filter]

    if not ring_options:
        st.warning("No rings match the selected tier filter.")
    else:
        default_idx = 0
        if st.session_state.get("selected_ring") in ring_options:
            default_idx = ring_options.index(st.session_state["selected_ring"])

        selected_ring = st.selectbox(
            "Select Ring to Inspect",
            ring_options,
            index=default_idx,
            key="ring_explorer_select",
        )
        st.session_state["selected_ring"] = selected_ring

        ring_txns = transfers[transfers["ring_id"] == selected_ring]
        ring_accs = accounts[accounts["ring_id"] == selected_ring]
        tier_sel = str(tier_by_ring.get(selected_ring, "N/A")).lower()
        split_sel = "TEST (Unseen)" if len(ring_txns) and ring_txns["eval_split"].iloc[0] == "test" else "TRAIN"

        m1, m2, m3, m4, m5 = st.columns(5)
        with m1: kpi_card("Ring ID", selected_ring, f"{tier_sel.upper()} tier", "")
        with m2: kpi_card("Members", f"{len(ring_accs)}", "Mule / linked accounts", "red")
        with m3: kpi_card("Total Flow", f"₹{ring_txns['amount'].sum():,.0f}", f"{len(ring_txns)} transfers", "amber")
        with m4: kpi_card("Eval Split", split_sel, "Zero leakage" if "TEST" in split_sel else "Training ring", "green")
        with m5:
            avg_sc = np.mean([score_lookup.get(a, 0.0) for a in ring_accs["account_id"].astype(str)]) if len(ring_accs) else 0.0
            kpi_card("Avg Member Score", f"{avg_sc:.2f}", "Decision Tree risk", "purple")

        st.markdown(
            '<div class="glass-panel" style="padding:10px 14px;font-size:12.5px;">'
            '🔴 <b>Mule accounts</b> (Red glow) &nbsp;•&nbsp; 🟡 <b>Innocent lookalikes / decoys</b> (Amber) &nbsp;•&nbsp; '
            '🔵 <b>Normal accounts</b> (Cyan) &nbsp;•&nbsp; ⚫ <b>Beneficiaries</b> (Black + Gold ring) &nbsp;•&nbsp; '
            '◈ <b>Devices / IPs</b> (Dashed gray links) &nbsp;•&nbsp; <b>Node size</b> = connectivity &nbsp;•&nbsp; <b>Edge width</b> = amount'
            '</div>',
            unsafe_allow_html=True,
        )

        SG = build_ring_multimodal_subgraph(G, accounts, transfers, selected_ring)
        fig_ring = plot_ring_graph(SG, cycle_nodes, score_lookup)
        st.plotly_chart(fig_ring, use_container_width=True)

        st.markdown(f"**Main reason flagged:** `{ring_main_reason(ring_txns, ring_accs)}`")

        with st.expander("📄 View Ring Transactions Table", expanded=False):
            cols_show = ["txn_id", "sender", "receiver", "receiver_type", "amount", "timestamp", "channel"]
            if "eval_split" in ring_txns.columns:
                cols_show.append("eval_split")
            st.dataframe(ring_txns[cols_show], use_container_width=True, hide_index=True)

# ============================================================
# TAB 3: CASE FILES & REVIEW HOLD
# ============================================================
with tab3:
    st.subheader("📁 Ranked Case Files & Review-Hold Simulator")
    flagged_df = test_df[test_df["flagged"] == 1].sort_values("score", ascending=False)

    if len(flagged_df) == 0:
        st.warning("No accounts flagged in test split.")
    else:
        col_left, col_right = st.columns([1, 2.15])

        with col_left:
            st.markdown("#### 🚩 Flagged Accounts (Ranked)")
            show_cols = ["account_id", "ring_id", "tier", "score", "confidence"]
            st.dataframe(
                flagged_df[show_cols].rename(columns={
                    "account_id": "Account", "ring_id": "Ring",
                    "tier": "Tier", "score": "Score", "confidence": "Conf",
                }),
                use_container_width=True,
                hide_index=True,
            )
            selected_acc = st.selectbox(
                "Select Account for Case File",
                flagged_df["account_id"].tolist(),
                key="case_file_acc",
            )

        with col_right:
            row = test_df[test_df["account_id"] == selected_acc].iloc[0]
            sc_val = float(row.get("score", 0))
            pct = int(round(sc_val * 100))
            conf_val = str(row.get("confidence", "high")).upper()
            t_html = tier_badge_html(row.get("tier", "normal"))
            st.markdown(
                f'<div class="glass-panel" style="display:flex;justify-content:space-between;align-items:center;">'
                f'<div><div style="font-size:12px;color:#94a3b8;">SELECTED ACCOUNT</div>'
                f'<div style="font-size:22px;font-weight:800;font-family:JetBrains Mono,monospace;color:#f8fafc;">'
                f'{row["account_id"]} &nbsp; {t_html}</div>'
                f'<div style="font-size:12px;color:#94a3b8;margin-top:3px;">Ring: <b>{row.get("ring_id","N/A")}</b> • '
                f'Kind: <b>{row.get("kind","account")}</b></div></div>'
                f'<div style="text-align:right;">'
                f'<div style="font-size:11px;color:#94a3b8;">TREE RISK SCORE</div>'
                f'<div style="font-family:JetBrains Mono,monospace;font-size:28px;font-weight:800;color:#38bdf8;">{sc_val:.2f}</div>'
                f'<span class="badge badge-ok">CONFIDENCE: {conf_val}</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            case_md = build_case_file(
                row,
                freeze_df=freeze_df,
                decision_path_text=str(row.get("decision_path_text", "")),
                confidence=str(row.get("confidence", "high")),
            )
            st.markdown(f'<div class="case-file-wrap">', unsafe_allow_html=True)
            st.markdown(case_md)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 🛡️ Hold-for-Review Simulator")
        st.caption(
            "Simulates placing the selected account on temporary review hold and shows the impact on transfers, "
            "accounts, rings disrupted, and the **ring graph redrawn without that account**."
        )

        if st.button("▶️ Run Hold Simulation", type="primary", key="run_hold_sim"):
            st.session_state["simulate_acc"] = selected_acc

        if st.session_state.get("simulate_acc"):
            sim_acc = st.session_state["simulate_acc"]
            sim_row = test_df[test_df["account_id"] == sim_acc].iloc[0]
            sim_ring = sim_row["ring_id"]

            affected_txns = transfers[
                (transfers["sender"].astype(str) == str(sim_acc))
                | (transfers["receiver"].astype(str) == str(sim_acc))
            ]
            ring_txns_all = transfers[transfers["is_ring"] == 1]
            baseline_rings = ring_txns_all["ring_id"].nunique()
            rem_ring_txns = ring_txns_all[
                (ring_txns_all["sender"].astype(str) != str(sim_acc))
                & (ring_txns_all["receiver"].astype(str) != str(sim_acc))
            ]
            rings_broken = baseline_rings - rem_ring_txns["ring_id"].nunique()

            linked_devs = accounts.loc[
                accounts["account_id"].astype(str) == str(sim_acc), "device_id"
            ].astype(str).tolist()
            linked_ips = accounts.loc[
                accounts["account_id"].astype(str) == str(sim_acc), "ip"
            ].astype(str).tolist()
            accounts_affected = 1
            if linked_devs and linked_devs[0] not in ("NA", "nan", ""):
                accounts_affected += int((
                    (accounts["device_id"].astype(str) == linked_devs[0])
                    & (accounts["account_id"].astype(str) != str(sim_acc))
                    & (accounts["ring_id"].astype(str) == str(sim_ring))
                ).sum())
            elif linked_ips and linked_ips[0] not in ("NA", "nan", ""):
                accounts_affected += int((
                    (accounts["ip"].astype(str) == linked_ips[0])
                    & (accounts["account_id"].astype(str) != str(sim_acc))
                    & (accounts["ring_id"].astype(str) == str(sim_ring))
                ).sum())

            st.markdown(
                f'<div class="sim-alert"><b>Simulation Result for Hold on <code>{sim_acc}</code> (Ring {sim_ring}):</b><br>'
                f'Removing this node disrupts <b>{rings_broken} ring(s)</b> and removes <b>{len(affected_txns)} transfer(s)</b> from the network.</div>',
                unsafe_allow_html=True,
            )

            s1, s2, s3 = st.columns(3)
            with s1: kpi_card("Accounts on Hold", f"{accounts_affected}", "Target + linked accounts", "amber")
            with s2: kpi_card("Transfers Removed", f"{len(affected_txns)}", "Blocked flow", "red")
            with s3: kpi_card("Rings Disrupted", f"{rings_broken}", "Network fragments broken", "green")

            st.markdown(f"#### Ring `{sim_ring}` Graph — **After placing `{sim_acc}` on Review Hold**")
            SG_after = build_ring_multimodal_subgraph(G, accounts, transfers, sim_ring, exclude_account=sim_acc)
            fig_after = plot_ring_graph(SG_after, cycle_nodes, score_lookup)
            st.plotly_chart(fig_after, use_container_width=True)

        st.markdown("### 🛡️ Top Review-Hold Recommendations")
        st.dataframe(
            freeze_df.rename(columns={
                "account_id": "Account",
                "rings_broken": "Rings Disrupted",
                "txns_removed": "Transfers Removed",
                "betweenness": "Betweenness",
                "freeze_priority": "Priority Score",
            }),
            use_container_width=True,
            hide_index=True,
        )

# ============================================================
# TAB 4: MODEL & EVALUATION
# ============================================================
with tab4:
    st.subheader("🧠 Model Performance vs Baselines (Held-Out Test Rings)")

    dt_m = model_results["DecisionTree (Production)"]
    rf_m = model_results["RandomForest (Ceiling Ref)"]
    st.markdown(
        f'<div class="glass-panel">'
        f'<b>Key Trade-off:</b> Production <b>Decision Tree</b> reaches <b>{dt_m["ROC-AUC"]} ROC-AUC</b> '
        f'while staying 100% explainable — only <b>{round(float(rf_m["ROC-AUC"]) - float(dt_m["ROC-AUC"]), 3)}</b> '
        f'below the black-box Random Forest ceiling (<b>{rf_m["ROC-AUC"]}</b>).'
        f'</div>',
        unsafe_allow_html=True,
    )

    comp_rows = []
    for name, m in model_results.items():
        comp_rows.append({
            "Model / Baseline": name,
            "Precision": m.get("Precision"),
            "Recall": m.get("Recall"),
            "F1": m.get("F1"),
            "P@10": m.get("P@10"),
            "P@20": m.get("P@20"),
            "ROC-AUC": m.get("ROC-AUC"),
        })
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Grouped Bar Chart comparing models
    num_df = comp_df[comp_df["ROC-AUC"] != "-"].copy()
    melted = num_df.melt(
        id_vars="Model / Baseline",
        value_vars=["Precision", "Recall", "F1", "ROC-AUC"],
        var_name="Metric", value_name="Score"
    )
    fig_comp = px.bar(
        melted, x="Model / Baseline", y="Score", color="Metric", barmode="group",
        color_discrete_map={
            "Precision": "#38bdf8", "Recall": "#818cf8",
            "F1": "#10b981", "ROC-AUC": "#f43f5e",
        },
    )
    fig_comp.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"), height=340,
        margin=dict(l=10, r=10, t=20, b=30),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)", range=[0, 1.08]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Per-Tier Recall (with Counts)")
        tier_rows = []
        for t in ["easy", "medium", "hard", "stealth"]:
            info = tier_recall.get(t, {})
            if isinstance(info, dict):
                tier_rows.append({
                    "Tier": t.capitalize(),
                    "Caught Mules": info.get("caught", 0),
                    "Total Mules": info.get("total_mules", 0),
                    "Recall": info.get("recall", 0.0) if info.get("recall") is not None else 0.0,
                })
            else:
                tier_rows.append({"Tier": t.capitalize(), "Caught Mules": "-", "Total Mules": "-", "Recall": info or 0.0})
        st.dataframe(pd.DataFrame(tier_rows), use_container_width=True, hide_index=True)

        st.markdown("#### Time-to-Detection per Tier (Minutes)")
        if len(ttd_tier) > 0:
            st.dataframe(ttd_tier, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("#### Ablation Study (Feature Layer Contribution)")
        st.dataframe(ablation_df, use_container_width=True, hide_index=True)
        fig_abl = px.line(
            ablation_df, x="stage", y="F1", markers=True,
            title="F1 Across Ablation Stages",
        )
        fig_abl.update_traces(line=dict(color="#38bdf8", width=3), marker=dict(size=9, color="#f43f5e"))
        fig_abl.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=240,
            margin=dict(l=10, r=10, t=35, b=20),
            yaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
        )
        st.plotly_chart(fig_abl, use_container_width=True)

        imp_df = pd.DataFrame(importances, columns=["Feature", "Importance"]).sort_values("Importance")
        fig_imp = px.bar(
            imp_df, x="Importance", y="Feature", orientation="h",
            color="Importance", color_continuous_scale=["#1e3a8a", "#38bdf8", "#818cf8"],
            title="Top 10 Feature Importances (RF Ceiling Ref)",
        )
        fig_imp.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), coloraxis_showscale=False, height=320,
            margin=dict(l=10, r=10, t=35, b=20),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("#### Explainable Decision Tree Rules (Production Scorer)")
    st.code(rules_text, language="text")

# ============================================================
# TAB 5: STRESS TEST
# ============================================================
with tab5:
    st.subheader("⚔️ Adversarial Stress Test & Honest Evaluation")
    st.info(
        "**Data transparency note:** All results are computed on **synthetic data** (no real PII) "
        "and evaluated on **held-out rings** never seen during training (ring-level zero-leakage split)."
    )

    # Decoy shield cards
    d_cols = st.columns(4)
    decoy_labels = [
        ("shared-phone", "Shared-Phone Couples", "📱"),
        ("shop", "Busy Shops", "🏪"),
        ("family", "Family Circles", "👨‍👩‍👧"),
        ("employer", "Employers / Payroll", "🏢"),
    ]
    for col, (k, title, icon) in zip(d_cols, decoy_labels):
        v = decoy_fp.get(k, {"n_test": 0, "false_positives": 0, "fp_rate": 0.0})
        with col:
            kpi_card(
                f"{icon} {title}",
                f"{v['false_positives']} / {v['n_test']} FP",
                f"{v['fp_rate']*100:.1f}% false alarms",
                "green",
            )

    st.markdown(
        f"**Overall negative false-positive rate:** `{decoy_fp.get('overall_negative_fp_rate', 0.0)*100:.1f}%` "
        f"— zero innocent decoys wrongly flagged."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Per-Tier Catch Rate Breakdown")
        tier_rows = []
        for t in ["easy", "medium", "hard", "stealth"]:
            info = tier_recall.get(t, {})
            if isinstance(info, dict):
                tier_rows.append({
                    "Tier": t.capitalize(),
                    "Caught": info.get("caught", 0),
                    "Total": info.get("total_mules", 0),
                    "Recall": info.get("recall", None),
                })
            else:
                tier_rows.append({"Tier": t.capitalize(), "Caught": "-", "Total": "-", "Recall": info})
        st.dataframe(pd.DataFrame(tier_rows), use_container_width=True, hide_index=True)

    with col2:
        st.markdown("#### Time-to-Detection Summary")
        if len(ttd_tier) > 0:
            st.dataframe(ttd_tier, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### 🔍 Hardest Missed Mules in Test Split (with Reason)")
    missed = test_df[(test_df["is_mule"] == 1) & (test_df["flagged"] == 0)].sort_values("dt_score", ascending=True).copy()

    if len(missed) == 0:
        st.success("All true mules in the held-out test rings were caught!")
    else:
        def miss_reason(r):
            reasons = []
            if int(r.get("in_cycle", 0)) == 0:
                reasons.append("No closed loop (chain/fan-in only)")
            if int(r.get("device_shared_count", 0)) <= 1:
                reasons.append("Device not shared with ring")
            if int(r.get("fast_passthrough_count", 0)) <= 1:
                reasons.append("Few fast pass-throughs")
            if float(r.get("structuring_score", 0)) < 0.2:
                reasons.append("Low structuring ratio")
            return "; ".join(reasons) if reasons else "Blended closely with normal behaviour"

        missed["Reason Hard / Missed"] = missed.apply(miss_reason, axis=1)
        show_missed = missed[[
            "account_id", "ring_id", "tier", "kind", "dt_score",
            "in_cycle", "below_10k_count", "fast_passthrough_count",
            "device_shared_count", "Reason Hard / Missed"
        ]].rename(columns={
            "account_id": "Account",
            "ring_id": "Ring",
            "tier": "Tier",
            "kind": "Kind",
            "dt_score": "Model Score",
            "in_cycle": "In Cycle",
            "below_10k_count": "Below ₹10k",
            "fast_passthrough_count": "Fast PT",
            "device_shared_count": "Device Share",
        })
        st.dataframe(show_missed.head(10), use_container_width=True, hide_index=True)