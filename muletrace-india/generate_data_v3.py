import random
from datetime import datetime, timedelta
import pandas as pd
from faker import Faker

random.seed(7)
fake = Faker("en_IN")

START = datetime(2026, 11, 1)
DAYS = 30
N_ACCOUNTS = 450
N_BACKGROUND = 3500
THRESHOLD_10K = 10_000
THRESHOLD_HIGH = 50_000

CITIES = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Kolkata", "Hyderabad", "Pune"]
CHANNELS = ["upi", "imps", "neft"]


def rand_time(day_from=0, day_to=DAYS, business=False):
    if business:
        day = random.randint(day_from, day_to - 1)
        hour = random.choice([9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19])
        return START + timedelta(days=day, hours=hour, minutes=random.randint(0, 59))
    return START + timedelta(minutes=random.randint(day_from * 1440, day_to * 1440 - 1))


account_ids = [f"ACC{i:04d}" for i in range(N_ACCOUNTS)]
free = account_ids[:]
random.shuffle(free)


def take(n):
    return [free.pop() for _ in range(n)]


device_of = {a: f"DEV{i:04d}" for i, a in enumerate(account_ids)}
city_of = {a: random.choice(CITIES) for a in account_ids}
ip_of = {a: f"10.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}" for a in account_ids}
kind_of = {a: "normal" for a in account_ids}
ring_of = {a: "" for a in account_ids}
tier_of = {a: "" for a in account_ids}
activation_ts = {a: START for a in account_ids}
transfers = []


def add(sender, receiver, amount, when, ring_id="", receiver_type="account", channel="imps"):
    transfers.append({
        "sender": sender,
        "receiver": receiver,
        "receiver_type": receiver_type,
        "amount": round(amount, 2),
        "timestamp": when,
        "ring_id": ring_id,
        "channel": channel,
        "sender_city": city_of.get(sender, "NA"),
        "receiver_city": city_of.get(receiver, "NA"),
        "sender_ip": ip_of.get(sender, "NA"),
        "receiver_ip": ip_of.get(receiver, "NA"),
    })


# ---- Step A: Reserve HARD + STEALTH mules first (dormant until late)
hard_groups = [take(4) for _ in range(3)]
for k, members in enumerate(hard_groups, start=1):
    for m in members:
        kind_of[m], ring_of[m], tier_of[m] = "mule", f"H{k}", "hard"
        activation_ts[m] = START + timedelta(days=random.randint(22, DAYS - 3))
        city_of[m] = city_of[members[0]]
        ip_of[m] = ip_of[members[0]]

stealth_groups = [take(5) for _ in range(2)]
for k, members in enumerate(stealth_groups, start=1):
    for m in members:
        kind_of[m], ring_of[m], tier_of[m] = "mule", f"S{k}", "stealth"
        activation_ts[m] = START + timedelta(days=random.randint(18, DAYS - 5))
        city_of[m] = city_of[members[0]]
        ip_of[m] = ip_of[members[0]]

pool = [a for a in account_ids if tier_of[a] not in ("hard", "stealth")]

# ---- Step B: Ordinary background transfers
for _ in range(N_BACKGROUND):
    a, b = random.sample(pool, 2)
    amount = min(max(random.lognormvariate(7.3, 0.9), 50), 45000)
    ch = random.choice(CHANNELS)
    add(a, b, amount, rand_time(business=(random.random() < 0.8)), channel=ch)

# ---- Step C: Innocent decoys (must NOT be flagged)
# 1) Shared-phone couples/flatmates
for _ in range(8):
    p, q = take(2)
    device_of[q] = device_of[p]
    kind_of[p] = kind_of[q] = "shared-phone"
    for _ in range(6):
        add(p, q, random.uniform(300, 4000), rand_time(), channel="upi")

# 2) Busy shops
for _ in range(6):
    shop = take(1)[0]
    kind_of[shop] = "shop"
    supplier = take(1)[0]
    for _ in range(random.randint(60, 90)):
        customer = random.choice(pool)
        if customer != shop:
            add(customer, shop, random.uniform(80, 1500), rand_time(business=True), channel="upi")
    for _ in range(3):
        add(shop, supplier, random.uniform(15000, 40000), rand_time(5, DAYS), channel="imps")

# 3) Families (innocent small loops over days)
for _ in range(5):
    family = take(3)
    for m in family:
        kind_of[m] = "family"
        device_of[m] = device_of[family[0]]
    for _ in range(3):
        t = rand_time(0, DAYS - 8)
        amt = random.uniform(500, 3000)
        for i in range(3):
            t += timedelta(hours=random.randint(6, 48))
            add(family[i], family[(i + 1) % 3], amt, t, channel="upi")
            amt *= random.uniform(0.9, 1.0)

# 4) Employers (payroll on same day)
for _ in range(2):
    employer = take(1)[0]
    kind_of[employer] = "employer"
    payday = START + timedelta(days=26, hours=10)
    for s in take(15):
        kind_of[s] = "employee"
        add(employer, s, random.uniform(15000, 45000),
            payday + timedelta(minutes=random.randint(0, 30)), channel="neft")

# ---- Step D: Mule rings
# EASY: closed loop, big amounts, shared device, 2-15 min hops, 5% decay
for k in range(1, 4):
    rid = f"E{k}"
    members = take(4)
    for m in members:
        kind_of[m], ring_of[m], tier_of[m] = "mule", rid, "easy"
        device_of[m] = device_of[members[0]]
    t = rand_time(2, DAYS - 2)
    amount = random.uniform(30000, 60000)
    for i in range(4):
        t += timedelta(minutes=random.randint(2, 15))
        add(members[i], members[(i + 1) % 4], amount, t, rid, channel="imps")
        amount *= 0.95

# MEDIUM: loop twice, structured just under 10k (8500-9990), 30-180 min hops
for k in range(1, 4):
    rid = f"M{k}"
    members = take(5)
    for m in members:
        kind_of[m], ring_of[m], tier_of[m] = "mule", rid, "medium"
    device_of[members[1]] = device_of[members[0]]
    device_of[members[3]] = device_of[members[2]]
    t = rand_time(2, DAYS - 3)
    amount = random.uniform(9200, 9990)
    for _lap in range(2):
        for i in range(5):
            t += timedelta(minutes=random.randint(30, 180))
            add(members[i], members[(i + 1) % 5], amount, t, rid, channel="upi")
            amount *= 0.985
    # blend in normal-looking small payments
    for m in members:
        for _ in range(random.randint(4, 8)):
            other = random.choice(pool)
            if other != m:
                add(m, other, random.uniform(200, 3000), rand_time(), channel="upi")

# HARD: no loop. Dormant ~22 days, then fan-in -> hub -> 3 relays -> beneficiary
beneficiary_rows = []
for k, members in enumerate(hard_groups, start=1):
    rid = f"H{k}"
    hub, relays = members[0], members[1:]
    ben = f"BEN{k:03d}"
    city_of[ben] = city_of[hub]
    ip_of[ben] = ip_of[hub]
    beneficiary_rows.append({
        "account_id": ben, "name": fake.name(), "device_id": "NA",
        "city": city_of[ben], "ip": ip_of[ben],
        "is_mule": 1, "ring_id": rid, "tier": "hard", "kind": "beneficiary",
        "activation_ts": activation_ts[hub],
        "dormant_days": (activation_ts[hub] - START).days,
    })
    t = activation_ts[hub]
    # fan-in: many small deposits 8500-9900 into hub
    for _ in range(random.randint(10, 14)):
        payer = random.choice(pool)
        t += timedelta(minutes=random.randint(1, 20))
        add(payer, hub, random.uniform(8500, 9900), t, rid, channel="imps")
    # hub -> relays -> beneficiary within minutes
    for relay in relays:
        for _ in range(2):
            t += timedelta(minutes=random.randint(3, 15))
            amt = random.uniform(8500, 9900)
            add(hub, relay, amt, t, rid, channel="imps")
            add(relay, ben, amt * 0.97,
                t + timedelta(minutes=random.randint(2, 12)),
                rid, receiver_type="beneficiary", channel="imps")

# STEALTH: slow chain + shared IP + structured under 50k (45000-49000)
for k, members in enumerate(stealth_groups, start=1):
    rid = f"S{k}"
    ben = f"SBEN{k:03d}"
    city_of[ben] = city_of[members[0]]
    ip_of[ben] = ip_of[members[0]]
    beneficiary_rows.append({
        "account_id": ben, "name": fake.name(), "device_id": "NA",
        "city": city_of[ben], "ip": ip_of[ben],
        "is_mule": 1, "ring_id": rid, "tier": "stealth", "kind": "beneficiary",
        "activation_ts": activation_ts[members[0]],
        "dormant_days": (activation_ts[members[0]] - START).days,
    })
    t = activation_ts[members[0]]
    amount = random.uniform(45000, 49000)
    for i in range(4):
        t += timedelta(hours=random.randint(2, 6))
        add(members[i], members[i + 1], amount, t, rid, channel="neft")
        amount *= 0.992
    add(members[4], ben, amount * 0.98, t + timedelta(hours=2),
        rid, receiver_type="beneficiary", channel="neft")

# ---- Step E: Save CSVs
acc_rows = []
for a in account_ids:
    acc_rows.append({
        "account_id": a,
        "name": fake.name(),
        "device_id": device_of[a],
        "city": city_of[a],
        "ip": ip_of[a],
        "is_mule": 1 if kind_of[a] == "mule" else 0,
        "ring_id": ring_of[a],
        "tier": tier_of[a],
        "kind": kind_of[a],
        "activation_ts": activation_ts[a],
        "dormant_days": max((activation_ts[a] - START).days, 0),
    })
acc_rows.extend(beneficiary_rows)
accounts = pd.DataFrame(acc_rows)

tr = pd.DataFrame(transfers).sort_values("timestamp").reset_index(drop=True)
tr.insert(0, "txn_id", [f"TXN{i:06d}" for i in range(len(tr))])
tr["is_ring"] = (tr["ring_id"] != "").astype(int)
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

accounts.to_csv("accounts.csv", index=False)
tr.to_csv("transfers.csv", index=False)

print("Accounts:", len(accounts), "| mule accounts:", int(accounts["is_mule"].sum()))
print("Transfers:", len(tr), "| ring-related transfers:", int(tr["is_ring"].sum()))
print("Rings: 11 (3 easy, 3 medium, 3 hard, 2 stealth) + 5 beneficiaries")
print("Structuring (<10k) transfers:", int(tr["just_below_threshold"].sum()))
print("High-structuring (45k-50k) transfers:", int(tr["just_below_high"].sum()))
print("Shared-IP transfers:", int(tr["same_ip"].sum()))