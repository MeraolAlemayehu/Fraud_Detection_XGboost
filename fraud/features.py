"""Stateful, leakage-free features. Training and the API share this code.
Author: Meraol Alemayehu
"""
import math
from collections import deque

import pandas as pd

from .config import CATEGORIES, CHANNELS

DAY = 86_400

FEATURE_NAMES = [
    "amount", "log_amount", "category", "channel", "hour_sin", "hour_cos",
    "is_night", "weekday", "customer_age", "account_age_days",
    "secs_since_last", "count_10m", "count_1h", "count_24h",
    "sum_1h", "sum_24h", "small_count_1h", "amount_vs_mean", "amount_zscore",
    "amount_vs_max", "km_from_last", "speed_kmh", "km_from_usual",
    "new_device", "device_count", "new_category", "history_len",
]


def haversine(a_lat, a_lon, b_lat, b_lon):
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    h = (math.sin((p2 - p1) / 2) ** 2 +
         math.cos(p1) * math.cos(p2) * math.sin(math.radians(b_lon - a_lon) / 2) ** 2)
    return 12_742 * math.asin(math.sqrt(min(h, 1.0)))


class CardState:
    def __init__(self):
        self.recent = deque()          # (timestamp, amount), last 24 h
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.max = 0.0
        self.lat = 0.0
        self.lon = 0.0
        self.last = None               # (timestamp, lat, lon)
        self.devices = set()
        self.categories = set()


class FeatureStore:
    """compute() reads only the past; update() then records the transaction."""

    def __init__(self):
        self.cards = {}

    def compute(self, tx):
        s = self.cards.get(tx["card_id"]) or CardState()
        t, amt = int(tx["timestamp"]), float(tx["amount"])
        hour = (t % DAY) / 3600

        def window(seconds):
            return [a for ts, a in s.recent if t - ts <= seconds]

        w10, w1h, w24 = window(600), window(3600), window(DAY)
        std = math.sqrt(s.m2 / (s.n - 1)) if s.n > 1 else 0.0
        gap, km_last, speed = -1.0, 0.0, 0.0
        if s.last:
            gap = max(t - s.last[0], 0)
            km_last = haversine(s.last[1], s.last[2], tx["lat"], tx["lon"])
            speed = km_last / max(gap / 3600, 1 / 60)

        return [
            amt, math.log1p(amt),
            CATEGORIES.index(tx["category"]), CHANNELS.index(tx["channel"]),
            math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24),
            int(hour < 6), (t // DAY) % 7,
            tx["customer_age"], tx["account_age_days"],
            gap, len(w10), len(w1h), len(w24), sum(w1h), sum(w24),
            sum(a < 5 for a in w1h),
            amt / s.mean if s.n else 1.0,
            (amt - s.mean) / std if std else 0.0,
            amt / s.max if s.max else 1.0,
            km_last, speed,
            haversine(s.lat, s.lon, tx["lat"], tx["lon"]) if s.n else 0.0,
            int(bool(s.devices) and tx["device_id"] not in s.devices),
            len(s.devices),
            int(bool(s.categories) and tx["category"] not in s.categories),
            s.n,
        ]

    def update(self, tx):
        s = self.cards.setdefault(tx["card_id"], CardState())
        t, amt = int(tx["timestamp"]), float(tx["amount"])
        s.recent.append((t, amt))
        while s.recent and t - s.recent[0][0] > DAY:
            s.recent.popleft()
        s.n += 1
        d = amt - s.mean
        s.mean += d / s.n
        s.m2 += d * (amt - s.mean)
        s.max = max(s.max, amt)
        s.lat += (tx["lat"] - s.lat) / s.n
        s.lon += (tx["lon"] - s.lon) / s.n
        s.last = (t, tx["lat"], tx["lon"])
        s.devices.add(tx["device_id"])
        s.categories.add(tx["category"])


def build_features(df):
    """Replay transactions in time order."""
    store, rows = FeatureStore(), []
    for tx in df.to_dict("records"):
        rows.append(store.compute(tx))
        store.update(tx)
    return pd.DataFrame(rows, columns=FEATURE_NAMES), store
