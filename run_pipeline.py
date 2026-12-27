import json
import subprocess
import sys
from pathlib import Path

from config import ACCOUNTS_CSV, TRANSFERS_CSV, EVAL_DIR, FREEZE_TOP_K
from data.loader import load_all
from core.graph_builder import build_graph
from core.windows import compute_passthrough, velocity_24h, roundtrip_within_48h
from core.ring_detector import cycle_membership, find_communities
from core.features import extract_features
from core.scorer import train_models
from eval.evaluator import evaluate_models
from core.dismantle import recommend_freeze
from explain.case_file import build_case_file


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def main():
    # 1. Generate data if missing
    if not ACCOUNTS_CSV.exists() or not TRANSFERS_CSV.exists():
        print("[pipeline] CSVs missing — running generate_data_v3.py...")
        subprocess.run([sys.executable, "generate_data_v3.py"], check=True)

    # 2. Load + enrich
    accounts, transfers = load_all()

    # 3. Time-window features
    transfers = compute_passthrough(transfers)
    transfers = roundtrip_within_48h(transfers)
    vel_map = velocity_24h(transfers)

    # 4. Multi-modal graph
    G = build_graph(accounts, transfers)

    # 5. Cycles + communities
    cycle_counts, cycles = cycle_membership(G)
    acc_to_comm, comm_sizes, comm_density = find_communities(G)

    print(
        f"[pipeline] Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges | "
        f"Cycles: {len(cycles)} | Communities: {len(comm_sizes)}"
    )

    # 6. 24-feature extraction
    feats = extract_features(
        accounts, transfers, G,
        vel_map, cycle_counts,
        acc_to_comm, comm_sizes, comm_density,
    )

    # 7. Train explainable DecisionTree (+ RF ceiling reference)
    dt, rf, test_df, y_test, rules_text, importances = train_models(feats)

    # 8. Evaluation + baselines + ablation + time-to-detection + decoy FP
    model_results, tier_recall, decoy_fp, ttd_tier, ablation_df = evaluate_models(
        test_df, y_test, transfers, feats
    )

    # 9. Freeze recommendations on flagged test accounts
    flagged_ids = test_df.loc[test_df["flagged"] == 1, "account_id"].tolist()
    freeze_df = recommend_freeze(transfers, flagged_ids, top_k=FREEZE_TOP_K)

    # ---- Print readable tables ----
    print("\n================ MODEL vs BASELINES (TEST RING SPLIT) ================")
    for name, m in model_results.items():
        print(f"  {name:28s} | P@20={m['P@20']} | Prec={m['Precision']} | Rec={m['Recall']} | AUC={m['ROC-AUC']}")

    print("\n================ PER-TIER RECALL (UNSEEN TEST RINGS) ================")
    for tier, val in tier_recall.items():
        print(f"  {tier:10s}: {val}")

    print("\n================ ABLATION STUDY (EXACT PPT STAGES) ================")
    print(ablation_df.to_string(index=False))

    print("\n================ DECOY FALSE-POSITIVE CHECK ================")
    for k, v in decoy_fp.items():
        print(f"  {k:28s}: {v}")

    print("\n================ TIME-TO-DETECTION PER TIER (MINUTES) ================")
    if len(ttd_tier):
        print(ttd_tier.to_string(index=False))
    else:
        print("  No test rings flagged.")

    print("\n================ TOP FREEZE RECOMMENDATIONS ================")
    print(freeze_df.to_string(index=False) if len(freeze_df) else "None")

    # Sample case file for highest-scoring flagged test account
    if len(flagged_ids) > 0:
        top_row = test_df.sort_values("score", ascending=False).iloc[0]
        print("\n================ SAMPLE CASE FILE ================")
        print(build_case_file(
            top_row,
            freeze_df=freeze_df,
            decision_path_text="See Streamlit Tab 4 for full tree path",
            confidence=str(top_row["confidence"]),
        ))

    # 10. Save results JSON
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "model_results": model_results,
        "tier_recall": tier_recall,
        "ablation": ablation_df.to_dict(orient="records"),
        "decoy_fp": decoy_fp,
        "time_to_detection": ttd_tier.to_dict(orient="records"),
        "freeze_recommendations": freeze_df.to_dict(orient="records"),
        "top_rf_features": [{"feature": f, "importance": round(float(v), 4)} for f, v in importances],
    }
    results_path = EVAL_DIR / "results.json"
    with open(results_path, "w") as f:
        json.dump(to_jsonable(out), f, indent=2)
    print(f"\n[pipeline] Saved results to {results_path}")


if __name__ == "__main__":
    main()