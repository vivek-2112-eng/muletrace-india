import random
from datetime import datetime, timedelta
import pandas as pd
from faker import Faker

random.seed(42)
fake = Faker("en_IN")

N_ACCOUNTS = 200
N_NORMAL_TRANSFERS = 1000
N_RINGS = 5
RING_SIZE = 4
START = datetime(2026, 11, 1)

def random_time():
    return START + timedelta(minutes=random.randint(0, 60 * 24 * 30))

account_ids = [f"ACC{i:04d}" for i in range(N_ACCOUNTS)]
mule_ids = set()
transfers = []

for _ in range(N_NORMAL_TRANSFERS):
    sender, receiver = random.sample(account_ids, 2)
    transfers.append({
        "sender": sender,
        "receiver": receiver,
        "amount": round(random.uniform(100, 5000), 2),
        "timestamp": random_time(),
        "is_ring": 0,
    })

for _ in range(N_RINGS):
    members = random.sample(account_ids, RING_SIZE)
    mule_ids.update(members)
    t = random_time()
    amount = 50000.0
    for i in range(RING_SIZE):
        t = t + timedelta(minutes=random.randint(2, 15))
        transfers.append({
            "sender": members[i],
            "receiver": members[(i + 1) % RING_SIZE],
            "amount": round(amount, 2),
            "timestamp": t,
            "is_ring": 1,
        })
        amount *= 0.95

accounts = pd.DataFrame({
    "account_id": account_ids,
    "name": [fake.name() for _ in account_ids],
    "is_mule": [1 if a in mule_ids else 0 for a in account_ids],
})
transfers_df = pd.DataFrame(transfers).sort_values("timestamp")

accounts.to_csv("accounts.csv", index=False)
transfers_df.to_csv("transfers.csv", index=False)

print("Accounts:", len(accounts), "| mule accounts:", accounts["is_mule"].sum())
print("Transfers:", len(transfers_df), "| ring transfers:", transfers_df["is_ring"].sum())
