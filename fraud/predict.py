"""Score transactions and explain each decision.
Author: Meraol Alemayehu
"""
import json
import threading

import joblib
import numpy as np
import xgboost as xgb

from .config import MODEL_DIR


class FraudScorer:
    def __init__(self, model_dir=MODEL_DIR):
        self.model = xgb.Booster()
        self.model.load_model(model_dir / "xgb_fraud.json")
        self.calibrator = joblib.load(model_dir / "calibrator.joblib")
        self.store = joblib.load(model_dir / "feature_store.joblib")   # load trusted files only
        meta = json.loads((model_dir / "meta.json").read_text())
        self.threshold, self.names = meta["threshold"], meta["features"]
        self.lock = threading.Lock()

    def score(self, tx, record=True):
        with self.lock:
            row = self.store.compute(tx)
            if record:
                self.store.update(tx)
        matrix = xgb.DMatrix(np.array([row], dtype=float), feature_names=self.names)
        prob = float(self.calibrator.predict(self.model.predict(matrix))[0])
        contrib = self.model.predict(matrix, pred_contribs=True)[0][:-1]
        top = np.argsort(contrib)[::-1][:4]
        return {
            "fraud_probability": round(prob, 4),
            "decision": "REVIEW" if prob >= self.threshold else "APPROVE",
            "threshold": round(self.threshold, 4),
            "top_risk_factors": [
                {"feature": self.names[i], "value": round(float(row[i]), 2),
                 "impact": round(float(contrib[i]), 3)}
                for i in top if contrib[i] > 0],
        }
