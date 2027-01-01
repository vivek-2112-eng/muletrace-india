# MuleTrace India — Uncovering Coordinated Mule-Account Networks and Suspicious Money Trails

**Event:** Incursion 2027 | **Track:** Firewall Zero (FZ-2) | **Team:** TechWizard (JSPM's BSIOTR, Wagholi, Pune)

- **Live Demo:** [https://muletrace-india.streamlit.app](https://muletrace-india.streamlit.app)
- **GitHub Repository:** [https://github.com/vivek-2112-eng/muletrace-india](https://github.com/vivek-2112-eng/muletrace-india)

---

## The Problem

Mule accounts move stolen money at industrial scale by splitting payments just below reporting thresholds (under ₹10,000) and passing funds rapidly through coordinated networks. Single-transaction rules (like `amount > ₹10,000`) fail because each transfer looks normal alone — the fraud is in the **structure across accounts and time** (loops, fan-in hubs, dormancy reactivation, fast pass-through, shared devices/IPs, and beneficiary convergence).

---

## Our Solution

**MuleTrace India** builds a **multi-modal, time-stamped transaction graph** across accounts, devices, IPs, and beneficiaries; extracts **24 explainable graph + behavioural features**; scores accounts using an **explainable Decision Tree** (no black-box alerts); and gives investigators plain-English case files plus a **Hold-for-Review Simulator** to disrupt the maximum number of rings.

```text
Synthetic 4-Tier Dataset (455 accounts, 4,329 transfers, 11 rings + decoys)
        │
        ▼
Multi-Modal Graph Engine (NetworkX MultiDiGraph: Accounts + Devices + IPs + Beneficiaries)
        │
        ▼
Time-Window Engine (60-min pass-through, 24h velocity, 48h round-trips)
        │
        ▼
Graph Structure Engine (Cycle detection, Louvain communities, Betweenness centrality)
        │
        ▼
24 Explainable Features per Account
        │
        ▼
Explainable Decision Tree (Production)  +  Random Forest (Black-box ceiling reference only)
        │
        ├──► Ring-Level Zero-Leakage Evaluation (5 baselines + 4-stage ablation + decoy FP + TTD)
        ├──► Hold-for-Review Simulator (Before/After ring graph + rings disrupted)
        └──► Plain-English Case Files + Live What-If Simulator (Streamlit + Plotly)