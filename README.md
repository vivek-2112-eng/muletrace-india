# MuleTrace India - Uncovering Coordinated Mule-Account Networks and Suspicious Money Trails

**Event:** Incursion 2027  
**Track & PS Code:** Firewall Zero (FZ-2)  
**Team:** TechWizard - JSPM's BSIOTR, Wagholi, Pune  

- **Live Demo:** [https://muletrace-india.streamlit.app](https://muletrace-india.streamlit.app)
- **GitHub Repository:** [https://github.com/vivek-2112-eng/muletrace-india](https://github.com/vivek-2112-eng/muletrace-india)

---

## 1. Overview

Mule accounts move stolen money at industrial scale by splitting payments just below reporting thresholds (e.g., under INR 10,000) and passing funds rapidly through coordinated networks. Single-transaction rules (such as `amount > INR 10,000`) fail because every individual transfer looks normal - the crime is in the **structure across accounts and time**: money loops, fan-in hubs, dormant reactivation, fast pass-through, shared devices/IPs, and beneficiary convergence.

**MuleTrace India** is an explainable graph-based anti-money-laundering prototype for Indian banking. It:
- Builds a **multi-modal, time-stamped transaction graph** across accounts, shared devices, shared IPs, and cash-out beneficiaries.
- Extracts **24 explainable graph and behavioural features** per account.
- Scores accounts with an **explainable Decision Tree** as the production scorer (Random Forest is shown only as a black-box ceiling reference).
- Evaluates strictly on **held-out rings** (zero ring leakage) across **4 difficulty tiers** (Easy, Medium, Hard, Stealth) plus innocent decoys.
- Generates plain-English **Case Files**, exact rule paths, confidence calibration, and a **Hold-for-Review Simulator** that redraws the ring without a held account and shows rings disrupted.

---

## 2. Key Features & USP

1. **Multi-Modal Graph Engine:** Nodes for accounts, shared devices (`DEV::`), shared IPs (`IP::`), and beneficiaries (`BEN` / `SBEN`); directed money edges plus shared-entity links.
2. **24 Explainable Features:** Money loops (`in_cycle`, `cycle_count`), Louvain community size/density, betweenness centrality, structuring under INR 10k / 50k, 60-min pass-through, 24h velocity, 48h round-trips, dormancy reactivation, fan-in/fan-out, shared device/IP, beneficiary convergence.
3. **4-Tier Adversarial Dataset + Innocent Decoys:** Easy closed loops, Medium structured loops (<INR 10k), Hard dormant fan-in hubs, Stealth slow IP-sharing chains - plus innocent shops, families, employers, and shared-phone pairs that must NOT be flagged (**0.0% false positives**).
4. **Explainable AI (No Black-Box Alerts):** Production Decision Tree achieves **1.000 Precision, 0.950 Recall, 0.974 F1, 0.950 P@20, 0.975 ROC-AUC** on unseen test rings - only 0.025 AUC below the black-box Random Forest ceiling. Every alert includes a plain-English decision path with INR amounts and leaf-sample confidence.
5. **Zero-Leakage Evaluation & Baselines:** Strict ring-level train/test split; compared against 5 baselines (Random, 4-Rule, 7-Rule, Graph-Only, RF Ceiling) and a 4-stage ablation (`graph_only` -> `graph_plus_time` -> `graph_plus_time_plus_structuring` -> `full_model`).
6. **Hold-for-Review Simulator (Dismantlement Advice):** Simulates temporary review hold on an account, shows accounts affected, transfers removed, rings disrupted, and redraws the ring graph side-by-side (`Before Hold` vs `After Hold` + `LOOP BROKEN`).
7. **Human-in-the-Loop Wording:** Non-accusatory alerts ("Possibly linked to mule activity - decision support only, final decision rests with the analyst").
8. **5-Tab Dashboard + FastAPI:** Dark cyber-fintech Streamlit/Plotly dashboard plus runnable FastAPI endpoints and smoke tests.

### Key Results (Held-Out Test Rings)

| Model / Baseline | P@10 | P@20 | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **DecisionTree (Production)** | **1.000** | **0.950** | **1.000** | **0.950** | **0.974** | **0.975** |
| RandomForest (Black-box ceiling ref) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| RuleBaseline_v2 (7 rules) | 0.900 | 0.700 | 0.220 | 1.000 | 0.360 | 0.931 |
| RuleBaseline_v1 (4 rules) | 0.900 | 0.600 | 0.538 | 0.700 | 0.609 | 0.817 |
| GraphOnlyBaseline | 0.900 | 0.450 | 0.409 | 0.450 | 0.429 | 0.599 |
| RandomBaseline | 0.100 | 0.050 | - | - | - | - |

- **Per-Tier Recall (Unseen Test Rings):** Easy `4/4 (100%)`, Medium `4/5 (80%)`, Hard `5/5 (100%)`, Stealth `6/6 (100%)`.
- **Decoy False-Positive Rate:** `0/4` shared-phone, `0/1` shop, `0/5` family, `0/1` employer -> **0.0% overall negative FP rate**.
- **Time-to-Detection (Median):** Easy `3 min`, Hard `19 min`, Medium `75 min`, Stealth `360 min (6 hrs)`.
- **Ablation:** `graph_only` (`F1 0.93`) -> `graph_plus_time` (`F1 0.976`) -> `graph_plus_time_plus_structuring` (`F1 0.927`) -> `full_model` (`F1 0.974`, `P@20 0.95`).

---

## 3. System Architecture

```text
Synthetic 4-Tier Dataset (455 accounts, 4,329 transfers, 11 rings + 5 beneficiaries + decoys)
        |
        v
Multi-Modal Graph Engine (NetworkX MultiDiGraph: Accounts + Devices + IPs + Beneficiaries)
        |
        v
Time-Window Engine (60-min pass-through, 24h velocity, 48h round-trips)
        |
        v
Graph Structure Engine (Cycle detection, Louvain communities, Betweenness centrality)
        |
        v
24 Explainable Features per Account
        |
        v
Explainable Decision Tree (Production) + Random Forest (Black-box ceiling reference only)
        |
        +--> Ring-Level Zero-Leakage Evaluation (5 baselines + 4-stage ablation + decoy FP + TTD)
        +--> Hold-for-Review Simulator (Before/After ring graph + rings disrupted)
        +--> Plain-English Case Files + Live What-If Simulator (Streamlit + Plotly)
```

### Dataset & Ring Tiers
- **455 accounts**, **4,329 transfers**, **11 planted rings** across 4 tiers + **5 beneficiaries** (`BENxxx` / `SBENxxx`).
- **Zero-leakage split:** Test rings: `E3` (Easy), `M3` (Medium), `H2` (Hard), `S1` (Stealth). Test accounts: 140 (20 mules, 120 negatives).

| Tier | Rings | Pattern | Key Signals |
|---|---|---|---|
| **Easy** | 3 (`E1-E3`) | Closed 4-account loop (`A -> B -> C -> D -> A`) | INR 30k-60k, shared device, 2-15 min hops, 5% decay, IMPS |
| **Medium** | 3 (`M1-M3`) | Loop twice | Structured INR 9,200-9,990 (<10k), 30-180 min hops, UPI |
| **Hard** | 3 (`H1-H3`) | No loop: fan-in -> hub -> 3 relays -> beneficiary | Dormant ~25 days then active 2.6 hrs, <10k deposits, shared IP, IMPS |
| **Stealth** | 2 (`S1-S2`) | Slow one-way chain + shared IP | 2-6 hr hops, INR 45k-49k (<50k), NEFT, final hop to `SBEN` |

**Innocent Decoys (must NOT be flagged):** `shared-phone` couples, `shop`, `family`, `employer`/`employee`.

---

## 4. Technology Stack

| Layer | Tools / Libraries |
|---|---|
| **Language & Data** | Python 3.10+ (tested on 3.14), pandas, NumPy, Faker (`en_IN`) |
| **Graph Analytics** | NetworkX (`MultiDiGraph`, `simple_cycles`, `louvain_communities`, `betweenness_centrality`) |
| **Explainable ML** | scikit-learn (`DecisionTreeClassifier`, `RandomForestClassifier`) |
| **Dashboard & Visuals** | Streamlit, Plotly (`graph_objects`, `express`) |
| **API** | FastAPI, Uvicorn |
| **Deployment & VCS** | Git, GitHub, GitHub Desktop, Streamlit Community Cloud |

---

## 5. Repository Structure

```text
muletrace-india/
+-- app/
|   +-- streamlit_app.py      # 5-tab dark cyber-fintech dashboard (v2 UI, no emojis)
|   +-- api.py                # FastAPI endpoints (/health, /rings, /case/{id}, /freeze)
+-- core/
|   +-- graph_builder.py      # MultiDiGraph (accounts, devices, IPs, beneficiaries)
|   +-- windows.py            # 60-min passthrough, 24h velocity, 48h roundtrip
|   +-- ring_detector.py      # Cycles, hubs, Louvain communities
|   +-- features.py           # 24 features per account
|   +-- scorer.py             # Explainable DecisionTree + RF ceiling + plain-English path
|   +-- dismantle.py          # Hold-for-Review recommendation engine
+-- data/
|   +-- loader.py             # Enrichment + ring-level zero-leakage split
+-- eval/
|   +-- baselines.py          # Random, Rule v1/v2, Graph-only baselines
|   +-- evaluator.py          # Metrics, decoy FP, TTD, 4-stage ablation
|   +-- results.json          # Saved evaluation output
+-- explain/
|   +-- case_file.py          # Plain-English case file generator
+-- tests/
|   +-- smoke_test.py         # End-to-end smoke tests
+-- .streamlit/config.toml    # Dark theme configuration
+-- accounts.csv              # Synthetic accounts (455)
+-- transfers.csv             # Synthetic transfers (4,329)
+-- config.py                 # Paths, thresholds, SEED, 24 FEATURE_COLS
+-- generate_data_v3.py       # Synthetic 4-tier adversarial data generator
+-- requirements.txt          # Dependencies
+-- run_pipeline.py           # One-command backend pipeline + evaluation
```

---

## 6. How to Run

### Step 1: Install dependencies
```bash
python -m pip install -r requirements.txt
```

### Step 2: Run the full backend pipeline & evaluation
```bash
python run_pipeline.py
```
Builds the graph, extracts 24 features, trains the explainable Decision Tree, prints model vs baselines, per-tier recall, ablation, decoy false positives, time-to-detection, freeze recommendations, and saves `eval/results.json`.

### Step 3: Launch the 5-Tab Dashboard locally
```bash
python -m streamlit run app/streamlit_app.py
```
Open `http://localhost:8501` in your browser. (On Windows, using `python -m streamlit` avoids PATH issues.)

### Step 4: Launch the FastAPI service (optional)
```bash
uvicorn app.api:app --reload
```
Endpoints:
- `GET /health`
- `GET /rings`
- `GET /case/{account_id}`
- `POST /freeze`

### Step 5: Run smoke tests
```bash
python tests/smoke_test.py
```
Expected output: `ALL SMOKE TESTS PASSED`.

### Live Demo (Cloud)
No installation needed - open:
**https://muletrace-india.streamlit.app**

---

## 7. Requirements

### System Requirements
- **OS:** Windows 10/11, macOS, or Linux
- **Python:** 3.10 or newer (prototype tested on Python 3.14)
- **RAM:** 4 GB minimum (8 GB recommended for smooth Plotly rendering)
- **Browser:** Chrome, Brave, Edge, or Firefox

### Python Dependencies (`requirements.txt`)
```txt
pandas>=2.0.0
numpy>=1.24.0
faker>=18.0.0
networkx>=3.0
scikit-learn>=1.3.0
streamlit>=1.28.0
plotly>=5.17.0
fastapi>=0.100.0
uvicorn>=0.23.0
```

### Data Requirements
- Uses **100% synthetic data** (`accounts.csv`, `transfers.csv`, no real PII).
- Can be regenerated anytime with:
```bash
python generate_data_v3.py
```

---

## Limitations & Disclaimer

- **Synthetic data:** Results are measured on synthetic held-out rings; validation on real bank data is required before production deployment.
- **Cross-bank blind spot:** Single-institution view; cross-bank sharing needs legal/federated infrastructure.
- **Human-in-the-loop:** Decision support only - alerts read "possibly linked to mule activity" and final action rests with the analyst.

---

## References

- CBI Operation Chakra-V (June 2025) - 8.5 lakh mule accounts, 700+ branches
- I4C Suspect Registry (30 June 2026) - INR 25,698 crore blocked, 32.08 lakh flagged accounts
- RBI Master Directions on KYC and fraud risk management; FIU-IND / PMLA CTR and STR provisions
- Blondel et al. (2008) - Fast unfolding of communities in large networks
- Breiman et al. (1984) - Classification and Regression Trees