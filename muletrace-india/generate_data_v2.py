import random
from datetime import datetime, timedelta
import pandas as pd
from faker import Faker

random.seed(7)
fake = Faker("en_IN")

START = datetime(2026, 11, 1)
DAYS = 30
N_ACCOUNTS = 400
N_BACKGROUND = 3000


def rand_time(day_from=0, day_to=DAYS):
    return START + timedelta(minutes=random.randint(day_from * 1440, day_to * 1440 - 1))


account_ids = [f"ACC{i:04d}" for i in range(N_ACCOUNTS)]
free = account_ids[:]
random.shuffle(free)


def take(n):
    return [free.pop() for _ in range(n)]


device_of = {a: f"DEV{i:04d}" for i, a in enumerate(account_ids)}
kind_of = {a: "normal" for a in account_ids}
ring_of = {a: "" for a in account_ids}
tier_of = {a: "" for a in account_ids}
transfers = []


def add(sender, receiver, amount, when, ring_id="", receiver_type="account"):
    transfers.append({
        "sender": sender, "receiver": receiver, "receiver_type": receiver_type,
        "amount": round(amount, 2), "timestamp": when, "ring_id": ring_id,
    })


# ---- Step A: reserve the "hard" mule accounts first, so they stay quiet until they activate
hard_groups = [take(4) for _ in range(3)]
for k, members in enumerate(hard_groups, start=1):
    for m in members:
        kind_of[m], ring_of[m], tier_of[m] = "mule", f"H{k}", "hard"

# Everyone else can take part in ordinary activity
pool = [a for a in account_ids if tier_of[a] != "hard"]

# ---- Step B: ordinary background transfers (amounts vary a lot, some are large)
for _ in range(N_BACKGROUND):
    a, b = random.sample(pool, 2)
    amount = min(max(random.lognormvariate(7.3, 0.9), 50), 45000)
    add(a, b, amount, rand_time())

# A few innocent pairs share one phone (couples, flatmates)
for _ in range(6):
    p, q = take(2)
    device_of[q] = device_of[p]
    kind_of[p] = kind_of[q] = "shared-phone"
    for _ in range(6):
        add(p, q, random.uniform(300, 4000), rand_time())

# ---- Step C: legitimate look-alikes (these must NOT be flagged)
# Busy shops: many small payments in, a few big transfers out to a supplier
for shop in take(6):
    kind_of[shop] = "shop"
    supplier = take(1)[0]
    for _ in range(random.randint(60, 90)):
        customer = random.choice(pool)
        if customer != shop:
            add(customer, shop, random.uniform(80, 1500), rand_time())
    for _ in range(3):
        add(shop, supplier, random.uniform(15000, 40000), rand_time(5, DAYS))

# Families: one shared phone, small money loops that take days
for _ in range(4):
    family = take(3)
    for m in family:
        kind_of[m] = "family"
        device_of[m] = device_of[family[0]]
    for _ in range(3):
        t = rand_time(0, DAYS - 8)
        amt = random.uniform(500, 3000)
        for i in range(3):
            t += timedelta(hours=random.randint(6, 48))
            add(family[i], family[(i + 1) % 3], amt, t)
            amt *= random.uniform(0.9, 1.0)

# Employers: pay many staff on the same day, amounts above 10,000
for _ in range(2):
    employer = take(1)[0]
    kind_of[employer] = "employer"
    payday = START + timedelta(days=26, hours=10)
    for s in take(15):
        kind_of[s] = "employee"
        add(employer, s, random.uniform(15000, 45000), payday + timedelta(minutes=random.randint(0, 30)))

# ---- Step D: mule rings
# EASY: a closed loop, big amounts, hops minutes apart, all accounts share one phone
for k in range(1, 4):
    rid = f"E{k}"
    members = take(4)
    for m in members:
        kind_of[m], ring_of[m], tier_of[m] = "mule", rid, "easy"
        device_of[m] = device_of[members[0]]
    t, amount = rand_time(2, DAYS - 2), random.uniform(30000, 60000)
    for i in range(4):
        t += timedelta(minutes=random.randint(2, 15))
        add(members[i], members[(i + 1) % 4], amount, t, rid)
        amount *= 0.95

# MEDIUM: loop goes round twice, every amount kept just under 10,000,
#         hops take an hour or so, and members also make ordinary-looking payments
for k in range(1, 4):
    rid = f"M{k}"
    members = take(5)
    for m in members:
        kind_of[m], ring_of[m], tier_of[m] = "mule", rid, "medium"
    device_of[members[1]] = device_of[members[0]]
    device_of[members[3]] = device_of[members[2]]
    t, amount = rand_time(2, DAYS - 3), random.uniform(8500, 9900)
    for lap in range(2):
        for i in range(5):
            t += timedelta(minutes=random.randint(30, 180))
            add(members[i], members[(i + 1) % 5], amount, t, rid)
            amount *= 0.985
    for m in members:
        for _ in range(random.randint(4, 8)):
            other = random.choice(pool)
            if other != m:
                add(m, other, random.uniform(200, 3000), rand_time())

# HARD: no loop. Quiet accounts wake up late: many small deposits into a hub,
#       the hub splits the money to 3 relays, each relay forwards it within
#       minutes to one shared outside payee (beneficiary). Every amount is under 10,000.
for k, members in enumerate(hard_groups, start=1):
    rid = f"H{k}"
    hub, relays = members[0], members[1:]
    ben = f"BEN{k:03d}"
    t = START + timedelta(days=random.randint(22, DAYS - 3), hours=random.randint(8, 14))
    for _ in range(random.randint(10, 14)):
        payer = random.choice(pool)
        t += timedelta(minutes=random.randint(1, 20))
        add(payer, hub, random.uniform(3000, 9500), t, rid)
    for relay in relays:
        for _ in range(2):
            t += timedelta(minutes=random.randint(3, 15))
            amt = random.uniform(7000, 9500)
            add(hub, relay, amt, t, rid)
            add(relay, ben, amt * 0.97, t + timedelta(minutes=random.randint(2, 12)), rid, "beneficiary")

# ---- Step E: save the files
accounts = pd.DataFrame({
    "account_id": account_ids,
    "name": [fake.name() for _ in account_ids],
    "device_id": [device_of[a] for a in account_ids],
    "is_mule": [1 if kind_of[a] == "mule" else 0 for a in account_ids],
    "ring_id": [ring_of[a] for a in account_ids],
    "tier": [tier_of[a] for a in account_ids],
    "kind": [kind_of[a] for a in account_ids],
})
tr = pd.DataFrame(transfers).sort_values("timestamp").reset_index(drop=True)
tr.insert(0, "txn_id", [f"TXN{i:06d}" for i in range(len(tr))])
tr["is_ring"] = (tr["ring_id"] != "").astype(int)

accounts.to_csv("accounts.csv", index=False)
tr.to_csv("transfers.csv", index=False)

print("Accounts:", len(accounts), "| mule accounts:", int(accounts["is_mule"].sum()))
print("Transfers:", len(tr), "| ring-related transfers:", int(tr["is_ring"].sum()))
print("Rings: 9 (3 easy, 3 medium, 3 hard)")