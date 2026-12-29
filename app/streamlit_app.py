"""MuleTrace India. Run: python -m streamlit run app/streamlit_app.py --theme.base dark"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import base64
import re
import networkx as nx
import numpy as np
import pandas as pd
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

DECOY_KINDS = ("shared-phone", "shop", "family", "employer", "employee")
RED, AMBER, CYAN, GOLD, GREY, GREEN = "#ff4d6d", "#ffb020", "#38bdf8", "#e8c268", "#72809b", "#34d399"
SYMBOLS = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F]")
ALERT = (
    "ALERT: Possibly linked to mule activity. Decision support only, NOT an accusation; "
    "final decision rests with the analyst."
)

st.set_page_config(page_title="MuleTrace India", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
.stApp{background:radial-gradient(800px 450px at 90% -10%,#0e3a5c,transparent 60%),
radial-gradient(700px 500px at -10% 30%,#27215a,transparent 60%),radial-gradient(600px 400px at 60% 110%,#43152e,transparent 60%),
linear-gradient(#ffffff06 1px,transparent 1px) 0 0/32px 32px,linear-gradient(90deg,#ffffff06 1px,transparent 1px) 0 0/32px 32px,#070b16}
.stApp p,.stApp label,h1,h2,h3,.ui{font-family:Inter,sans-serif}
code,pre,.mono{font-family:'JetBrains Mono',monospace!important}
header[data-testid="stHeader"]{background:transparent}
section[data-testid="stSidebar"]{background:#0a1122;border-right:1px solid #1d2a47}
.card{background:#111a30cc;border:1px solid #25365c;border-top:2px solid var(--c);border-radius:12px;padding:12px 16px;margin-bottom:10px}
.card b{display:block;font:700 1.4rem 'JetBrains Mono',monospace;color:var(--c)}
.card span{color:#9fb0cc;font-size:.8rem}
.pill{display:inline-block;padding:3px 11px;border-radius:99px;border:1px solid var(--c);color:var(--c);margin:0 6px 6px 0;font-size:.8rem;box-shadow:0 0 14px -5px var(--c)}
.banner{border-left:4px solid var(--c);background:#111a30;padding:12px 16px;border-radius:8px;margin:8px 0;color:#e6edf7}
.seg{display:flex;gap:4px;margin:6px 0}.seg div{flex:1;text-align:center;padding:8px;font-size:.75rem;border:1px solid var(--c);color:var(--c);opacity:.3;border-radius:6px}
.seg div.on{opacity:1;background:var(--c);color:#070b16;font-weight:800}
.steps{display:flex;margin:12px 0}.steps div{flex:1;text-align:center;font-size:.75rem;color:#9fb0cc;border-top:2px solid #25365c;padding-top:14px;position:relative}
.steps div:before{content:'';position:absolute;top:-8px;left:calc(50% - 7px);width:14px;height:14px;border-radius:50%;background:var(--c)}
</style>""", unsafe_allow_html=True)


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def cards(items):
    for col, (label, value, color) in zip(st.columns(len(items)), items):
        col.markdown(
            f'<div class="card" style="--c:{color}"><b>{value}</b><span>{label}</span></div>',
            unsafe_allow_html=True,
        )


def pill(text, color):
    return f'<span class="pill mono" style="--c:{color}">{text}</span>'


def banner(text, color):
    html(f'<div class="banner ui" style="--c:{color}">{text}</div>')


def comma(x):
    n = str(int(round(x)))
    if len(n) <= 3:
        return n
    head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", n[:-3])
    return f"{head},{n[-3:]}"


def inr(x):
    if x >= 1e7:
        return f"INR {x / 1e7:.2f}Cr"
    return f"INR {x / 1e5:.1f}L" if x >= 1e5 else f"INR {comma(x)}"


def span(minutes):
    if minutes < 90:
        return f"{minutes:.0f} mins"
    return f"{minutes / 60:.1f} hrs" if minutes < 2880 else f"{minutes / 1440:.1f} days"


def chart(fig, height=330, key=None):
    fig.update_layout(
        height=height,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=36, b=8),
        font_family="Inter",
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig, width="stretch", key=key)


def table(df):
    st.dataframe(df, width="stretch", hide_index=True)


@st.cache_resource(show_spinner="Tracing money trails...")
def pipeline():
    accounts, tx = load_all()
    tx = compute_passthrough(tx)
    tx = roundtrip_within_48h(tx)
    vel = velocity_24h(tx)
    G = build_graph(accounts, tx)
    counts, _ = cycle_membership(G)
    feats = extract_features(accounts, tx, G, vel, counts, *find_communities(G))
    if "account_id" not in feats.columns:
        feats = feats.rename_axis("account_id").reset_index()
    dt, _, test_df, y_test, rules, imps = train_models(feats)
    return accounts, tx, feats, dt, test_df, rules, imps, evaluate_models(test_df, y_test, tx, feats)


def proba(dt, df):
    X = df[FEATURE_COLS] if hasattr(dt, "feature_names_in_") else df[FEATURE_COLS].values
    classes = list(dt.classes_)
    return dt.predict_proba(X)[:, classes.index(1)] if 1 in classes else np.zeros(len(df))


shield = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" fill="none" stroke="#38bdf8" stroke-width="2.5">'
    '<path d="M24 4l17 7v12c0 11-7 18-17 21C14 41 7 34 7 23V11z"/><path d="M24 16l-8 14h16z"/>'
    '<g fill="#ff4d6d" stroke="none"><circle cx="24" cy="16" r="4"/><circle cx="16" cy="30" r="4"/><circle cx="32" cy="30" r="4"/></g></svg>'
)
ICON = "data:image/svg+xml;base64," + base64.b64encode(shield.encode()).decode()
side = st.sidebar
side.markdown(
    f'<img src="{ICON}" width="44"> <b class="ui">MuleTrace India</b><br><span class="ui">TechWizard | FZ-2</span>',
    unsafe_allow_html=True,
)
if side.button("Run Detection Pipeline", type="primary", width="stretch"):
    pipeline.clear()
    st.session_state.pop("held", None)

accounts, tx, feats, dt, test_df, rules_text, imps, ev = pipeline()
model_results, tier_recall, decoy_fp, ttd_tier, ablation = ev

view = accounts.copy()
for c in ("kind", "tier", "ring_id", "eval_split"):
    view[c] = view[c].fillna("").astype(str)
view["score"] = view.account_id.map(dict(zip(feats.account_id, proba(dt, feats)))).fillna(0)
view["flagged"] = view.score > 0.5
info = view.set_index("account_id").to_dict("index")
tx = tx.copy()
tx["ring_id"] = tx.ring_id.fillna("").astype(str)
tx["timestamp"] = pd.to_datetime(tx.timestamp)
ring_tx = tx[(tx.ring_id != "") & (tx.is_ring == 1)]
flagged = view[view.flagged].sort_values("score", ascending=False)


def loop_of(t):
    if t.empty:
        return None
    first = t.sort_values("timestamp").drop_duplicates(["sender", "receiver"]).set_index(["sender", "receiver"])
    D = nx.DiGraph(list(first.index))
    try:
        cycles = list(nx.simple_cycles(D, length_bound=6))
    except TypeError:
        cycles = [c for c in nx.simple_cycles(D) if len(c) <= 6]
    if not cycles:
        return None
    c = max(cycles, key=len)
    edges = [(c[i], c[(i + 1) % len(c)]) for i in range(len(c))]
    k = min(range(len(edges)), key=lambda i: first.loc[edges[i], "timestamp"])
    edges = edges[k:] + edges[:k]
    hop = first.loc[edges]
    return dict(
        edges=edges,
        minutes=(hop.timestamp.max() - hop.timestamp.min()).total_seconds() / 60,
        amount=hop.amount.sum(),
        count=len(cycles),
    )


rows = []
for rid, g in ring_tx.groupby("ring_id"):
    m = view[view.ring_id == rid]
    reasons = []
    lp = loop_of(g)
    if lp:
        reasons.append(f"Closed money loop ({len(lp['edges'])} hops)")
    if g.just_below_threshold.mean() > 0.5:
        reasons.append("Structuring under INR 10k")
    if m.dormant_days.max() > 15:
        reasons.append("Dormant accounts reactivated")
    if m.ip.duplicated().any():
        reasons.append("Shared IP")
    if m.device_id.duplicated().any():
        reasons.append("Shared device")
    if (g.receiver_type == "beneficiary").any():
        reasons.append("Funds converge on beneficiary")
    rows.append({
        "Ring ID": rid,
        "Tier": m.tier.mode().iloc[0] if len(m) else "",
        "Accounts": len(m),
        "flow": g.amount.sum(),
        "start": g.timestamp.min(),
        "end": g.timestamp.max(),
        "Risk Score": float(m.score.mean()) if len(m) else 0.0,
        "Main Reason Flagged": "; ".join(reasons[:2]) or "Unusual flow pattern",
        "Split": m.eval_split.mode().iloc[0] if len(m) else "",
    })

rings = pd.DataFrame(rows).sort_values(["Risk Score", "flow"], ascending=False).reset_index(drop=True)
rings.insert(0, "Rank", range(1, len(rings) + 1))
rings["Total Flow (INR)"] = rings.flow.map(comma)
rings["Active Period"] = rings.start.dt.strftime("%d %b %H:%M") + " -> " + rings.end.dt.strftime("%d %b %H:%M")
ring_info = rings.set_index("Ring ID").to_dict("index")

tier_pick = side.multiselect("Tiers", sorted(rings.Tier.unique()), sorted(rings.Tier.unique()))
min_risk = side.slider("Minimum ring risk score", 0.0, 1.0, 0.0, 0.05)
demo = side.checkbox("Demo Mode (focus unseen test rings)")

if demo and not st.session_state.get("demo_on"):
    cand = rings[rings.Split == "test"].assign(o=lambda d: d.Tier.map({"stealth": 0, "hard": 1}).fillna(2))
    if len(cand):
        pick = cand.sort_values(["o", "Risk Score"], ascending=[True, False])["Ring ID"].iloc[0]
        st.session_state.group = pick
        top = flagged[flagged.ring_id == pick]
        if len(top):
            st.session_state.acc = top.account_id.iloc[0]
st.session_state.demo_on = demo

side.info("Explainable AI: a decision tree scores every account, and each score has a readable rule path.")
side.markdown(
    f'<div class="card mono" style="--c:{CYAN}"><span>Dataset telemetry<br>{comma(len(view))} accounts<br>'
    f'{comma(len(tx))} transfers<br>100% synthetic, zero real PII</span></div>',
    unsafe_allow_html=True,
)
side.caption(ALERT)


def network(t, key, hold=None, removed=None, height=580):
    if removed:
        t = t[(t.sender != removed) & (t.receiver != removed)]
    if t.empty:
        st.info("No transfers remain after removing this account.")
        return
    D = nx.DiGraph()
    for (s, r), g in t.groupby(["sender", "receiver"]):
        D.add_edge(s, r, amount=g.amount.sum(), tx=g.sort_values("timestamp"))
    lp = loop_of(t)
    hops = {e: i + 1 for i, e in enumerate(lp["edges"])} if lp else {}
    try:
        looped = {(c[i], c[(i + 1) % len(c)]) for c in nx.simple_cycles(D, length_bound=6) for i in range(len(c))}
    except TypeError:
        looped = set()
        for c in nx.simple_cycles(D):
            if len(c) <= 6:
                for i in range(len(c)):
                    looped.add((c[i], c[(i + 1) % len(c)]))
    H = D.to_undirected()
    members = view[view.account_id.isin(list(D.nodes))]
    for col, tag in (("device_id", "DEV::"), ("ip", "IP::")):
        for val, g in members.dropna(subset=[col]).groupby(col):
            if len(g) > 1:
                H.add_edges_from((f"{tag}{val}", a) for a in g.account_id)
    pos = nx.spring_layout(H, seed=7, k=1.6 / max(len(H), 1) ** 0.5, iterations=120)
    fig = go.Figure()

    def line(a, b, width, color, dash="solid"):
        fig.add_scatter(
            x=[pos[a][0], pos[b][0]],
            y=[pos[a][1], pos[b][1]],
            mode="lines",
            hoverinfo="skip",
            line=dict(width=width, color=color, dash=dash),
            showlegend=False,
        )

    for a, b in H.edges:
        if not (D.has_edge(a, b) or D.has_edge(b, a)):
            line(a, b, 1, GREY, "dot")

    top = max(d["amount"] for *_, d in D.edges(data=True))
    mids = []
    for a, b, d in D.edges(data=True):
        width = 1 + 5 * d["amount"] / top
        if (a, b) in looped:
            line(a, b, width + 10, "rgba(255,77,109,.22)")
        line(a, b, width, RED if (a, b) in looped else "#4b6190")
        (x0, y0), (x1, y1) = pos[a], pos[b]
        hop = hops.get((a, b))
        tip = "<br>".join(
            f"{r.sender} -> {r.receiver} | INR {comma(r.amount)} | {r.timestamp:%d %b %H:%M} | {r.channel}"
            for r in d["tx"].head(5).itertuples()
        ) + (f"<br>hop {hop}" if hop else "")
        mids.append(((x0 + x1) / 2, (y0 + y1) / 2, str(hop) if hop else "", tip))
        if D.number_of_edges() <= 60:
            fig.add_annotation(
                x=x0 + 0.76 * (x1 - x0),
                y=y0 + 0.76 * (y1 - y0),
                ax=x0 + 0.6 * (x1 - x0),
                ay=y0 + 0.6 * (y1 - y0),
                xref="x", yref="y", axref="x", ayref="y",
                text="", showarrow=True, arrowhead=2, arrowsize=1.5,
                arrowwidth=1.5, arrowcolor="#c5d4f5",
            )
    if mids:
        fig.add_scatter(
            x=[m[0] for m in mids],
            y=[m[1] for m in mids],
            text=[m[2] for m in mids],
            hovertext=[m[3] for m in mids],
            hoverinfo="text",
            mode="markers+text",
            showlegend=False,
            textfont=dict(color="#fff", size=11),
            marker=dict(
                size=[18 if m[2] else 8 for m in mids],
                color=[RED if m[2] else "#4b6190" for m in mids],
            ),
        )

    beneficiaries = set(t[t.receiver_type == "beneficiary"].receiver)
    groups = {}
    for n in H.nodes:
        a = info.get(n, {})
        if str(n).startswith(("DEV::", "IP::")):
            role = "Shared Device/IP"
        elif a.get("kind") == "beneficiary" or n in beneficiaries or str(n).startswith(("BEN", "SBEN")):
            role = "Beneficiary"
        elif a.get("kind") in DECOY_KINDS:
            role = "Innocent Decoy"
        elif a.get("is_mule") == 1:
            role = "Mule"
        else:
            role = "Normal"
        tip = f"<b>{n}</b><br>{role}<br>degree {H.degree(n)}"
        if a:
            tip += f"<br>tier {a['tier'] or 'none'}<br>risk score {a['score']:.2f}"
        groups.setdefault(role, []).append((n, tip))

    looks = {
        "Mule": (RED, "circle"),
        "Innocent Decoy": (AMBER, "circle"),
        "Normal": (CYAN, "circle"),
        "Beneficiary": ("#000000", "diamond"),
        "Shared Device/IP": (GREY, "diamond"),
    }
    for role, items in groups.items():
        color, symbol = looks[role]
        ids = [n for n, _ in items]
        labels = ["" if len(H) > 20 and role == "Shared Device/IP" else n for n in ids]
        fig.add_scatter(
            x=[pos[n][0] for n in ids],
            y=[pos[n][1] for n in ids],
            name=role,
            mode="markers+text",
            text=labels,
            textposition="top center",
            textfont=dict(size=10),
            hovertext=[x for _, x in items],
            hoverinfo="text",
            marker=dict(
                color=color,
                symbol=symbol,
                size=[min(18 + 3 * H.degree(n), 44) for n in ids],
                line=dict(width=2, color=GOLD if role == "Beneficiary" else "#dbe7ff"),
            ),
        )
    if hold in pos:
        fig.add_annotation(
            x=pos[hold][0], y=pos[hold][1], text=f"HOLD {hold}", ax=0, ay=45,
            font=dict(color=GOLD), arrowcolor=GOLD, bordercolor=GOLD,
        )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    chart(fig, height, key)


html(
    f'<h1><img src="{ICON}" width="42"> MuleTrace India</h1>'
    "<p>Uncovering coordinated mule-account networks and suspicious money trails.</p>"
    + pill("SYNTHETIC DATA", CYAN)
    + pill("HUMAN REVIEW REQUIRED", AMBER)
    + pill("INCURSION 2027 | FZ-2", GOLD)
)

t1, t2, t3, t4, t5 = st.tabs([
    "Overview",
    f"Ring Explorer ({len(rings)})",
    f"Case Files ({len(flagged)})",
    "Model & Evaluation",
    "Stress Test",
])

models = model_results if any(isinstance(v, dict) for v in model_results.values()) else {"Decision Tree": model_results}
rule_name = next((k for k in models if "rule" in k.lower()), None)
prod_name = next(
    (
        k for k in models
        if any(w in k.lower() for w in ("tree", "muletrace", "dt", "full"))
        and not any(w in k.lower() for w in ("rule", "forest"))
    ),
    None,
)
mules_test = view[(view.eval_split == "test") & (view.is_mule == 1)]

with t1:
    detected = sum(1 for r in ring_info if view[view.ring_id == r].flagged.mean() >= 0.5)
    cards([
        ("Total accounts", comma(len(view)), CYAN),
        ("Rings detected (half or more flagged)", f"{detected}/{len(rings)}", RED),
        ("Mule accounts flagged (test)", f"{int(mules_test.flagged.sum())}/{len(mules_test)}", AMBER),
        ("Total ring amount traced", inr(ring_tx.amount.sum()), GOLD),
    ])
    compare = [
        (f"{label}: {name} | Precision / P@20", f"{models[name]['Precision']} / {models[name]['P@20']}", color)
        for label, name, color in (("BASELINE", rule_name, GREY), ("PRODUCTION", prod_name, GREEN))
        if name
    ]
    if compare:
        cards(compare)

    a, b = st.columns(2)
    with a:
        chart(px.pie(rings, names="Tier", hole=0.65, title="Rings by tier", color_discrete_sequence=[CYAN, GOLD, AMBER, RED]), key="pie")
    with b:
        if len(ttd_tier) > 0 and "tier" in ttd_tier.columns:
            chart(
                px.bar(ttd_tier, x="tier", y=["median", "max"], barmode="group", title="Time to detection by tier"),
                key="ttd",
            )

    shown = rings[rings.Tier.isin(tier_pick) & (rings["Risk Score"] >= min_risk)].reset_index(drop=True)
    cols = ["Rank", "Ring ID", "Tier", "Accounts", "Total Flow (INR)", "Active Period", "Risk Score", "Main Reason Flagged", "Split"]
    sel = st.dataframe(
        shown[cols],
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={"Risk Score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")},
    )
    if sel.selection.rows:
        rid = shown["Ring ID"].iloc[sel.selection.rows[0]]
        if st.session_state.get("last") != rid:
            st.session_state.update(last=rid, group=rid)
        st.success(f"{rid} selected. Open the Ring Explorer tab.")
    st.download_button("Export Ranked Rings (.csv)", shown[cols].to_csv(index=False), "ranked_rings.csv", "text/csv")

with t2:
    kinds = [k for k in DECOY_KINDS if (view.kind == k).any()]
    options = list(rings["Ring ID"]) + [f"Decoy: {k}" for k in kinds]
    if st.session_state.get("group") not in options:
        st.session_state.group = options[0]
    group = st.selectbox("Ring or innocent group", options, key="group")

    if group.startswith("Decoy: "):
        kind = group[7:]
        pool = view[view.kind == kind].sort_values("account_id")
        ids = set(pool[pool.device_id == pool.device_id.iloc[0]].account_id) if len(pool) else set()
        t = tx[tx.sender.isin(ids) | tx.receiver.isin(ids)].head(40)
        n = int(pool.flagged.sum())
        banner(
            f"{'SAFE' if n == 0 else 'REVIEW'}: Innocent Lookalike ({kind}), average model score {pool.score.mean():.2f} "
            f"({'NOT FLAGGED' if n == 0 else f'{n} of {len(pool)} flagged'})",
            GREEN if n == 0 else AMBER,
        )
    else:
        t, r = ring_tx[ring_tx.ring_id == group], ring_info[group]
        m = view[view.ring_id == group]
        cards([
            ("Tier", r["Tier"].upper(), AMBER),
            ("Accounts", r["Accounts"], CYAN),
            ("Total flow", inr(r["flow"]), GOLD),
            ("Transfers", len(t), CYAN),
            ("Average risk score", f"{r['Risk Score']:.2f}", RED),
        ])
        timeline = (
            f"{r['start']:%d %b %H:%M} -> {r['end']:%d %b %H:%M} | active "
            f"{span((r['end'] - r['start']).total_seconds() / 60)}"
        )
        if r["Tier"] in ("hard", "stealth") and m.dormant_days.max() > 0:
            timeline += f" | DORMANT {int(m.dormant_days.max())} days then active"
        html(pill(timeline, CYAN))
        lp = loop_of(t)
        if lp:
            path = " -> ".join([e[0] for e in lp["edges"]] + [lp["edges"][0][0]])
            html(pill(f"Detected Loop: {path} ({len(lp['edges'])} hops, {span(lp['minutes'])}, INR {comma(lp['amount'])} across hops)", RED))
        banner(
            f"{'ALERT' if r['Risk Score'] > 0.5 else 'WATCH'}: {r['Main Reason Flagged']}. "
            f"Average score {r['Risk Score']:.2f}.",
            RED if r["Risk Score"] > 0.5 else AMBER,
        )

    network(t, "explore")
    with st.expander("Transfers in this view"):
        table(t[["txn_id", "sender", "receiver", "amount", "timestamp", "channel"]].sort_values("timestamp"))

with t3:
    if flagged.empty:
        st.info("No account scored above 0.5.")
    else:
        options = list(flagged.account_id)
        if st.session_state.get("acc") not in options:
            st.session_state.acc = options[0]
        freeze = recommend_freeze(tx, options, top_k=FREEZE_TOP_K)

        left, right = st.columns([1, 2.4])
        with left:
            acc = st.selectbox("Flagged account", options, key="acc")
            table(flagged[["account_id", "score", "tier", "eval_split"]])

        source = test_df if ("account_id" in test_df.columns and (test_df.account_id == acc).any()) else feats
        row = source[source.account_id == acc].iloc[0].copy()
        path, leaf, p = get_decision_path_text(dt, FEATURE_COLS, feats[feats.account_id == acc].iloc[0])
        conf = "HIGH" if leaf >= 20 else "LOW" if leaf < 5 else "MEDIUM"
        for k, v in {**info[acc], "score": p, "leaf_samples": leaf, "confidence": conf}.items():
            row[k] = v

        try:
            case = SYMBOLS.sub("", build_case_file(row, freeze_df=freeze, decision_path_text=path, confidence=conf))
        except Exception as e:
            case = f"Case file builder failed: {e}\n\nAccount {acc}, score {p:.2f}\n\n{path}"

        with right:
            with st.container(border=True):
                level = 0 if p < 0.3 else 1 if p < 0.7 else 2
                html(
                    '<div class="seg ui">'
                    + "".join(
                        f'<div class="{"on" if i == level else ""}" style="--c:{c}">{n}</div>'
                        for i, (n, c) in enumerate([
                            ("LOW (0-0.30)", GREEN),
                            ("SUSPICIOUS (0.30-0.70)", AMBER),
                            ("CRITICAL (0.70-1.00)", RED),
                        ])
                    )
                    + "</div>"
                )
                html(
                    pill(f"Score {p:.2f}", RED)
                    + pill(f"Confidence {conf} ({int(leaf)} leaf samples)", CYAN)
                    + pill(f"Split {info[acc]['eval_split']}", GOLD)
                )
                held_rec = "account_id" in freeze.columns and (freeze.account_id == acc).any()
                html(
                    '<div class="steps ui">'
                    + "".join(
                        f'<div style="--c:{c}">{s}<br>[{x}]</div>'
                        for s, x, c in [
                            ("Auto-Flagged", "DONE", GREEN),
                            ("Linked Accounts", "DONE", GREEN),
                            ("Hold Recommended", "DONE" if held_rec else "NOT IN TOP LIST", GREEN if held_rec else GREY),
                            ("Analyst Review", "PENDING", AMBER),
                        ]
                    )
                    + "</div>"
                )
                st.markdown(case)
                st.code(path, language=None)
                banner(ALERT, AMBER)
                st.download_button("Download Case File (.md)", f"{case}\n\n{ALERT}\n", f"case_{acc}.md", "text/markdown")

        st.subheader("Hold-for-Review Simulator")
        if st.button("Run Hold Simulation", type="primary"):
            st.session_state.held = acc
        if st.session_state.get("held") == acc:
            hit = ring_tx[(ring_tx.sender == acc) | (ring_tx.receiver == acc)]
            if hit.empty:
                st.info("This account has no ring transfers, so a hold would disrupt no ring.")
            else:
                cards([
                    ("Accounts on Hold", 1, AMBER),
                    ("Transfers Removed", len(hit), CYAN),
                    ("Rings Disrupted", hit.ring_id.nunique(), RED),
                ])
                rid = hit.ring_id.value_counts().index[0]
                t = ring_tx[ring_tx.ring_id == rid]
                count = lambda d: (loop_of(d) or {}).get("count", 0)
                after = t[(t.sender != acc) & (t.receiver != acc)]
                a, b = st.columns(2)
                with a:
                    st.markdown(f"**Before Hold: Ring {rid}**")
                    network(t, "before", hold=acc, height=430)
                with b:
                    st.markdown(f"**After Hold: {acc} Removed**")
                    if count(after) < count(t):
                        html(pill("LOOP BROKEN", GREEN))
                    network(t, "after", removed=acc, height=430)
                st.caption("Simulation on past transfers. It does not show that money would have been recovered.")

        st.markdown("**Top Review-Hold Recommendations**")
        table(freeze)

with t4:
    banner(
        "Trade-off: the decision tree is used because every score can be explained. "
        "A random forest is only a black-box reference.",
        CYAN,
    )
    results = pd.DataFrame(models).T
    display_results = results.map(
        lambda v: f"{v:.3f}" if isinstance(v, (int, float, np.floating, np.integer)) else str(v)
    )
    st.dataframe(display_results, width="stretch")
    num_results = results.replace("-", np.nan).apply(pd.to_numeric, errors="coerce")
    chart(px.bar(num_results.dropna(how="all"), barmode="group", title="Model against baselines"), 380, "models")

    a, b = st.columns(2)
    with a:
        st.markdown("**Recall by tier**")
        st.dataframe(pd.DataFrame(tier_recall).T, width="stretch")
    with b:
        st.markdown("**Time to detection**")
        table(ttd_tier)

    table(ablation)
    chart(px.line(ablation, x="stage", y="F1", markers=True, title="F1 as layers are added"), key="abl")

    if isinstance(imps, pd.DataFrame):
        weights = imps.iloc[:, 0] if imps.shape[1] == 1 else imps.set_index(imps.columns[0]).iloc[:, 0]
    elif isinstance(imps, np.ndarray):
        weights = pd.Series(imps, index=FEATURE_COLS[: len(imps)])
    else:
        weights = pd.Series(dict(imps))
    weights = weights.sort_values(ascending=False).head(10)
    chart(px.bar(x=weights.values[::-1], y=weights.index[::-1], orientation="h", title="Top 10 feature importances"), 380, "imp")

    test = view[view.eval_split == "test"]
    cal = test.groupby(pd.cut(test.score, [0, 0.2, 0.4, 0.6, 0.8, 1], include_lowest=True), observed=True).agg(
        accounts=("is_mule", "size"),
        mean_score=("score", "mean"),
        actual_mule_rate=("is_mule", "mean"),
    )
    cal.index = cal.index.astype(str)
    st.markdown("**Calibration check, test split**")
    st.dataframe(cal, width="stretch")

    with st.expander("Readable tree rules"):
        st.code(rules_text, language=None)

    with st.expander("Live What-If simulator"):
        who = st.selectbox("Start from account", view.sort_values("score", ascending=False).account_id)
        sim = feats[feats.account_id == who].head(1).copy()
        for f in [f for f in weights.index if f in FEATURE_COLS][:5]:
            lo, hi = float(feats[f].min()), float(feats[f].max())
            if hi > lo:
                sim[f] = st.slider(f, lo, hi, float(sim[f].iloc[0]), key=f"{who}-{f}")
        st.metric("Tree score with these values", f"{proba(dt, sim)[0]:.2f}", f"{proba(dt, sim)[0] - info[who]['score']:+.2f}")

with t5:
    banner("Transparency: all results come from synthetic data with planted rings. Performance on real bank data is unknown.", AMBER)
    cards([
        (
            f"Decoy shield: {k} (test)",
            f"{decoy_fp.get(k, {}).get('false_positives', 0)}/{decoy_fp.get(k, {}).get('n_test', 0)} FP",
            GREEN if not decoy_fp.get(k, {}).get("false_positives") else RED,
        )
        for k in DECOY_KINDS[:4]
    ])
    overall = decoy_fp.get("overall_negative_fp_rate")
    if overall is not None:
        cards([("Overall false-positive rate on non-mules", f"{overall:.1%}", CYAN)])

    st.markdown("**Catch rate by tier**")
    st.dataframe(pd.DataFrame(tier_recall).T, width="stretch")

    st.markdown("**Time to detection**")
    table(ttd_tier)

    st.markdown("**Hardest mules (lowest test scores, including any missed)**")
    table(pd.DataFrame([
        {
            "account": r.account_id,
            "tier": r.tier,
            "ring": r.ring_id,
            "score": round(r.score, 2),
            "status": "caught" if r.flagged else "missed",
            "ring reason": ring_info.get(r.ring_id, {}).get("Main Reason Flagged", ""),
            "rule path": get_decision_path_text(dt, FEATURE_COLS, feats[feats.account_id == r.account_id].iloc[0])[0],
        }
        for r in mules_test.nsmallest(5, "score").itertuples()
    ]))