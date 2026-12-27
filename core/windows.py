import numpy as np
import pandas as pd
from config import WINDOW_MINUTES, ROUNDTRIP_HOURS


def compute_passthrough(transfers, window_min=WINDOW_MINUTES):
    """
    For every incoming transfer, compute minutes until receiver's next outgoing transfer.
    Adds:
      - minutes_to_next_outgoing (NaN if none)
      - passthrough_within_window (1 if <= window_min)
    """
    tr = transfers.sort_values("timestamp").copy()
    out_times = tr.groupby("sender")["timestamp"].apply(list).to_dict()

    def minutes_to_next(row):
        outs = out_times.get(row["receiver"], [])
        if not outs:
            return np.nan
        later = [t for t in outs if t > row["timestamp"]]
        if not later:
            return np.nan
        return (min(later) - row["timestamp"]).total_seconds() / 60.0

    tr["minutes_to_next_outgoing"] = tr.apply(minutes_to_next, axis=1)
    tr["passthrough_within_window"] = (
        tr["minutes_to_next_outgoing"] <= window_min
    ).fillna(False).astype(int)

    return tr.sort_index()


def velocity_24h(transfers):
    """Max number of outgoing transfers per account within any rolling 24h window."""
    vel = {}
    tr = transfers.sort_values("timestamp")
    for acc, grp in tr.groupby("sender"):
        times = grp["timestamp"].values
        if len(times) == 0:
            vel[acc] = 0
            continue
        best = 1
        j = 0
        for i in range(len(times)):
            while times[i] - times[j] > np.timedelta64(24, "h"):
                j += 1
            best = max(best, i - j + 1)
        vel[acc] = int(best)
    return vel


def roundtrip_within_48h(transfers, hours=ROUNDTRIP_HOURS):
    """
    Mark transfers where receiver sends money back to original sender within `hours`.
    Adds column 'roundtrip_within_48h' (0/1) on transfers.
    """
    tr = transfers.sort_values("timestamp").copy()
    out_lookup = {}
    for sender, grp in tr.groupby("sender"):
        out_lookup[sender] = list(zip(grp["receiver"].astype(str), grp["timestamp"]))

    max_delta = pd.Timedelta(hours=hours)
    flags = []
    for _, row in tr.iterrows():
        r = str(row["receiver"])
        s = str(row["sender"])
        t0 = row["timestamp"]
        found = 0
        for rec, t1 in out_lookup.get(r, []):
            if rec == s and pd.Timedelta(0) < (t1 - t0) <= max_delta:
                found = 1
                break
        flags.append(found)

    tr["roundtrip_within_48h"] = flags
    return tr.sort_index()