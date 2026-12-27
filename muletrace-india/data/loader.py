import random
import numpy as np
import pandas as pd
from config import (
    ACCOUNTS_CSV, TRANSFERS_CSV,
    THRESHOLD_10K, THRESHOLD_HIGH,
    SEED, TEST_RING_COUNT
)

START_DATE = pd.Timestamp("2026-11-01")


def _enrich_transfers(tr: pd.DataFrame) -> pd.DataFrame:
    tr = tr.copy()
    tr["timestamp"] = pd.to_datetime(tr["timestamp"])

    defaults = {
        "channel": "imps", "receiver_type": "account",
        "sender_city": "NA", "receiver_city": "NA",
        "sender_ip": "NA", "receiver_ip": "NA",
    }
    for col, val in defaults.items():
        if col not in tr.columns:
            tr[col] = val

    tr["hour"] = tr["timestamp"].dt.hour
    tr["is_weekend"] = (tr["timestamp"].dt.weekday >= 5).astype(int)
    tr["just_below_threshold"] = (
        (tr["amount"] >= 8000) & (tr["amount"] < THRESHOLD_10K)
    ).astype(int)
    tr["just_below_high"] = (
        (tr["amount"] >= THRESHOLD_HIGH - 5000) & (tr["amount"] < THRESHOLD_HIGH)
    ).astype(int)
    tr["same_city"] = (tr["sender_city"] == tr["receiver_city"]).astype(int)
    tr["same_ip"] = (tr["sender_ip"] == tr["receiver_ip"]).astype(int)

    tr["ring_id"] = tr["ring_id"].fillna("").astype(str)
    tr["is_ring"] = tr["is_ring"].astype(int)
    return tr


def _enrich_accounts(acc: pd.DataFrame, tr: pd.DataFrame) -> pd.DataFrame:
    acc = acc.copy()
    for col, val in [("city", "NA"), ("ip", "NA"), ("device_id", "NA")]:
        if col not in acc.columns:
            acc[col] = val
    acc["device_id"] = acc["device_id"].fillna("NA").astype(str)

    if "activation_ts" not in acc.columns or "dormant_days" not in acc.columns:
        first_out = tr.groupby("sender")["timestamp"].min()
        first_in = tr.groupby("receiver")["timestamp"].min()
        first_any = pd.concat([first_out, first_in], axis=1).min(axis=1)
        first_any = first_any.reindex(acc["account_id"]).fillna(START_DATE)
        acc["activation_ts"] = first_any.values
        acc["dormant_days"] = np.maximum((acc["activation_ts"] - START_DATE).dt.days, 0)
    else:
        acc["activation_ts"] = pd.to_datetime(acc["activation_ts"])
        acc["dormant_days"] = acc["dormant_days"].fillna(0).astype(int)

    acc["ring_id"] = acc["ring_id"].fillna("").astype(str)
    acc["tier"] = acc["tier"].fillna("").astype(str)
    acc["kind"] = acc["kind"].fillna("normal").astype(str)
    return acc


def _add_stratified_ring_split(accounts: pd.DataFrame, transfers: pd.DataFrame):
    """
    1) Pick test rings stratified across tiers (1 easy, 1 med, 1 hard, 1 stealth) so
       every difficulty tier is evaluated on unseen rings.
    2) Split non-ring normal/decoy accounts & background txns 70/30 train/test so
       test set contains both positives (test ring mules) and negatives (normal + decoys).
    """
    rng = random.Random(SEED)
    all_rings = sorted(set(transfers["ring_id"]) - {""})
    tier_by_ring = (
        accounts[accounts["ring_id"] != ""]
        .groupby("ring_id")["tier"].first().to_dict()
    )

    test_rings = set()
    by_tier = {}
    for r in all_rings:
        by_tier.setdefault(tier_by_ring.get(r, "other"), []).append(r)

    for tier in ["easy", "medium", "hard", "stealth"]:
        candidates = by_tier.get(tier, [])
        rng.shuffle(candidates)
        if candidates and len(test_rings) < TEST_RING_COUNT:
            test_rings.add(candidates[0])

    # fill remaining slots from leftover rings
    leftovers = [r for r in all_rings if r not in test_rings]
    rng.shuffle(leftovers)
    while len(test_rings) < min(TEST_RING_COUNT, len(all_rings)):
        test_rings.add(leftovers.pop())

    # Ring transactions: strictly held out by ring_id
    transfers["eval_split"] = np.where(
        transfers["ring_id"].isin(test_rings), "test", "train"
    )

    # Accounts: ring mules held out by ring_id; non-ring accounts split 70/30
    non_ring_ids = accounts.loc[accounts["ring_id"] == "", "account_id"].tolist()
    rng.shuffle(non_ring_ids)
    n_test_bg = int(len(non_ring_ids) * 0.30)
    test_bg_ids = set(non_ring_ids[:n_test_bg])

    def pick_split(row):
        if row["ring_id"] != "":
            return "test" if row["ring_id"] in test_rings else "train"
        return "test" if row["account_id"] in test_bg_ids else "train"

    accounts["eval_split"] = accounts.apply(pick_split, axis=1)

    # Background txns (ring_id == ""): test if either side in test_bg_ids (or random 30%)
    bg_mask = transfers["ring_id"] == ""
    transfers.loc[bg_mask, "eval_split"] = np.where(
        transfers.loc[bg_mask, "sender"].isin(test_bg_ids)
        | transfers.loc[bg_mask, "receiver"].isin(test_bg_ids),
        "test",
        "train",
    )

    # Hard leak check: no ring_id in both splits
    train_rings = set(transfers.loc[transfers["eval_split"] == "train", "ring_id"]) - {""}
    test_r = set(transfers.loc[transfers["eval_split"] == "test", "ring_id"]) - {""}
    assert train_rings.isdisjoint(test_r), "Ring leakage between train and test!"

    return accounts, transfers, test_rings


def load_all():
    accounts = pd.read_csv(ACCOUNTS_CSV)
    transfers = pd.read_csv(TRANSFERS_CSV)

    transfers = _enrich_transfers(transfers)
    accounts = _enrich_accounts(accounts, transfers)
    accounts, transfers, test_rings = _add_stratified_ring_split(accounts, transfers)

    print(f"[loader] Loaded dataset: {len(accounts)} accounts, {len(transfers)} transfers")
    print(f"[loader] Mule accounts: {int(accounts['is_mule'].sum())}")
    print(f"[loader] Test rings ({len(test_rings)}): {sorted(test_rings)}")
    test_acc = accounts[accounts["eval_split"] == "test"]
    print(
        f"[loader] Test accounts: {len(test_acc)} "
        f"(positives/mules={int(test_acc['is_mule'].sum())}, "
        f"negatives={int((test_acc['is_mule']==0).sum())})"
    )
    return accounts, transfers