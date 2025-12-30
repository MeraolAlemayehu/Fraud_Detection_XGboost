"""Synthetic card-transaction generator with four fraud patterns.
Author: Meraol Alemayehu
"""
import numpy as np
import pandas as pd

from .config import CATEGORIES, DATA_PATH, SEED

DAY = 86_400


def generate(n_cards=3000, n_normal=200_000, n_attacks=650, days=180, seed=SEED):
    rng = np.random.default_rng(seed)
    home = np.column_stack([rng.uniform(3.5, 14.5, n_cards),
                            rng.uniform(33.5, 47.5, n_cards)])
    typical = rng.lognormal(3.3, 0.6, n_cards)          # usual spend per card
    prefs = rng.dirichlet(np.ones(len(CATEGORIES)) * 0.7, n_cards)
    age = rng.integers(18, 80, n_cards)
    opened = rng.integers(30, 3000, n_cards)            # account age at day 0
    rows = []

    def add(card, t, amount, cat, channel, lat, lon, device, fraud, kind="none"):
        rows.append((card, int(t), round(float(max(amount, 0.5)), 2), cat, channel,
                     float(lat), float(lon), device, int(age[card]),
                     int(opened[card] + t // DAY), fraud, kind))

    # Legitimate behaviour, including noise that looks suspicious
    for card in rng.integers(0, n_cards, n_normal):
        day = rng.integers(0, days)
        hour = int(rng.normal(14, 4.5)) % 24
        t = day * DAY + hour * 3600 + rng.integers(0, 3600)
        cat = rng.choice(CATEGORIES, p=prefs[card])
        channel = ("atm" if cat == "cash_withdrawal"
                   else "online" if cat in ("online_retail", "gaming") else "pos")
        amount = typical[card] * rng.lognormal(0, 0.55)
        lat, lon = home[card] + rng.normal(0, 0.08, 2)
        device = f"d{card}_{rng.integers(0, 2)}"
        if rng.random() < 0.015:                        # genuine trip
            lat, lon = home[card] + rng.normal(0, 6, 2)
        if rng.random() < 0.012:                        # genuine new device
            device = f"new{rng.integers(1e9)}"
        if rng.random() < 0.01:                         # genuine big purchase
            amount *= rng.uniform(4, 10)
        add(card, t, amount, cat, channel, lat, lon, device, 0)

    # Fraud attacks
    kinds = ["card_testing", "account_takeover", "impossible_travel", "stealth"]
    for _ in range(n_attacks):
        card = rng.integers(0, n_cards)
        t = rng.integers(0, days - 1) * DAY + rng.integers(0, DAY)
        kind = rng.choice(kinds, p=[0.25, 0.35, 0.2, 0.2])
        device = f"bad{rng.integers(1e9)}"
        far = home[card] + rng.normal(0, 15, 2)
        if kind == "card_testing":                      # many tiny, then one large
            n = rng.integers(3, 8)
            for i in range(n):
                t += rng.integers(20, 240)
                amt = rng.uniform(0.5, 4) if i < n - 1 else typical[card] * rng.uniform(5, 15)
                add(card, t, amt, "online_retail", "online", *home[card], device, 1, kind)
        elif kind == "account_takeover":
            for _ in range(rng.integers(1, 5)):
                t += rng.integers(300, 5400)
                add(card, t, typical[card] * rng.uniform(2, 12),
                    rng.choice(["electronics", "gaming", "online_retail"]),
                    "online", *far, device, 1, kind)
        elif kind == "impossible_travel":
            for _ in range(rng.integers(1, 4)):
                t += rng.integers(600, 3600)
                add(card, t, typical[card] * rng.uniform(1.5, 7), "cash_withdrawal",
                    "atm", *far, f"d{card}_0", 1, kind)
        else:                                           # hard to detect on purpose
            cat = rng.choice(CATEGORIES, p=prefs[card])
            add(card, t, typical[card] * rng.uniform(0.8, 3), cat, "online",
                *(home[card] + rng.normal(0, 0.5, 2)),
                device if rng.random() < 0.5 else f"d{card}_0", 1, kind)

    cols = ["card_id", "timestamp", "amount", "category", "channel", "lat", "lon",
            "device_id", "customer_age", "account_age_days", "is_fraud", "fraud_type"]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


if __name__ == "__main__":
    DATA_PATH.parent.mkdir(exist_ok=True)
    frame = generate()
    frame.to_csv(DATA_PATH, index=False)
    print(f"{len(frame):,} rows, fraud rate {frame.is_fraud.mean():.3%}")
