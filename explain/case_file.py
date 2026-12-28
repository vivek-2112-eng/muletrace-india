def build_case_file(row, freeze_df=None, decision_path_text="", confidence="high"):
    reasons = []

    if int(row.get("in_cycle", 0)) == 1:
        reasons.append(f"🔁 Part of {int(row.get('cycle_count', 0))} money loop(s)")
    if int(row.get("device_shared_count", 0)) > 1:
        reasons.append(f"📱 Device shared with {int(row['device_shared_count']) - 1} other account(s)")
    if int(row.get("ip_shared_count", 0)) > 1:
        reasons.append(f"🌐 IP shared with {int(row['ip_shared_count']) - 1} other account(s)")
    if int(row.get("below_10k_count", 0)) > 0:
        reasons.append(f"💰 {int(row['below_10k_count'])} structuring transfer(s) under ₹10k")
    if int(row.get("fast_passthrough_count", 0)) > 0:
        reasons.append(f"⚡ {int(row['fast_passthrough_count'])} fast pass-through(s) under 60 min")
    if int(row.get("is_dormant_hard", 0)) == 1:
        reasons.append(f"😴 Dormant for {int(row.get('dormant_days', 0))} days then suddenly active")
    if float(row.get("betweenness", 0)) > 0.01:
        reasons.append(f"🌐 High network centrality (betweenness={float(row['betweenness']):.3f})")
    if int(row.get("beneficiary_fanin_count", 0)) > 0:
        reasons.append(f"🏦 Multiple accounts converge on same beneficiary ({int(row['beneficiary_fanin_count'])} senders)")
    if int(row.get("roundtrip_within_48h", 0)) == 1:
        reasons.append("🔄 Money returned within 48h (round-trip loop)")

    if not reasons:
        reasons.append("Flagged by combined graph + behaviour model rules")

    lines = [
        f"## Case File — `{row['account_id']}`",
        f"**Name:** {row.get('name', 'N/A')}  |  **Ring:** `{row.get('ring_id') or 'Unassigned'}`  |  **Tier:** `{row.get('tier') or 'normal'}`",
        f"**Model Score:** `{float(row.get('score', 0)):.2f}`  |  **Confidence:** `{confidence}` (`leaf_samples={int(row.get('leaf_samples', 0))}`)",
        "",
        "### Why flagged?",
    ]
    lines += [f"- {r}" for r in reasons]

    if decision_path_text:
        lines += ["", "### Decision Path (Explainable Tree)", f"`{decision_path_text}`"]

    lines += [
        "",
        "### Key Numbers",
        "| Metric | Value |",
        "|---|---|",
        f"| In-degree / Out-degree | {int(row.get('in_degree', 0))} / {int(row.get('out_degree', 0))} |",
        f"| In Amount / Out Amount | ₹{float(row.get('in_amount', 0)):,.0f} / ₹{float(row.get('out_amount', 0)):,.0f} |",
        f"| Pass-through Ratio | {float(row.get('passthrough_ratio', 0)):.2f} |",
        f"| Unique Senders / Receivers | {int(row.get('unique_senders', 0))} / {int(row.get('unique_receivers', 0))} |",
        f"| Max 24h Velocity | {int(row.get('velocity_score', 0))} txns |",
        f"| Structuring Score | {float(row.get('structuring_score', 0)):.2f} |",
        f"| Cluster Size / Density | {int(row.get('cluster_size', 0))} / {float(row.get('cluster_density', 0)):.3f} |",
    ]

    if freeze_df is not None and len(freeze_df) > 0:
        top = freeze_df.iloc[0]
        lines += [
            "",
            "### 🛡️ Recommended Action: Hold for Review",
            f"- **Suggested review hold:** `{top['account_id']}` (temporary review hold pending analyst check)",
            f"- **Potential rings disrupted:** {int(top['rings_broken'])}  |  **Transfers involving account:** {int(top['txns_removed'])}",
            f"- **Priority score:** {float(top['freeze_priority']):.2f}",
        ]

    lines.append(
        "\n> ⚠️ **Disclaimer:** *Possibly linked to mule activity based on automated graph + behaviour signals. This is decision support, not an accusation — the final decision rests with the human analyst.*"
    )
    return "\n".join(lines)