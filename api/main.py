"""REST API. Run: uvicorn api.main:app --reload
Author: Meraol Alemayehu
"""
from functools import lru_cache
from typing import Literal

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from fraud.config import CATEGORIES, CHANNELS
from fraud.predict import FraudScorer

app = FastAPI(title="Fraud Detection XGBoost", version="1.0.0")


class Transaction(BaseModel):
    card_id: int = Field(ge=0)
    timestamp: int = Field(ge=0, description="seconds since the start of the dataset")
    amount: float = Field(gt=0)
    category: Literal[tuple(CATEGORIES)]
    channel: Literal[tuple(CHANNELS)]
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    device_id: str
    customer_age: int = Field(ge=18, le=120)
    account_age_days: int = Field(ge=0)


@lru_cache
def get_scorer():
    return FraudScorer()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score(tx: Transaction, scorer: FraudScorer = Depends(get_scorer)):
    return scorer.score(tx.model_dump())
