"""Compare a normal purchase with a suspicious one. Author: Meraol Alemayehu"""
import json

from fraud.predict import FraudScorer

scorer = FraudScorer()
card = 7
s = scorer.store.cards[card]
now = s.last[0] + 2 * 86_400
now = now - now % 86_400 + 14 * 3600

normal = dict(card_id=card, timestamp=now, amount=round(s.mean, 2), category="grocery",
              channel="pos", lat=s.lat, lon=s.lon, device_id=f"d{card}_0",
              customer_age=35, account_age_days=900)
attack = dict(normal, timestamp=now + 1200, amount=round(s.mean * 9, 2),
              category="electronics", channel="online", lat=s.lat + 20,
              lon=s.lon + 15, device_id="unknown-device")

for name, tx in [("NORMAL", normal), ("SUSPICIOUS", attack)]:
    print(name, json.dumps(scorer.score(tx, record=False), indent=2))
