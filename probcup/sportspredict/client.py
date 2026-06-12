"""Typed SportsPredict Probability Cup API client.

Auth via Bearer token read from `SPORTSPREDICT_API_KEY` (loaded from .env on
import). Rate-limited (default 1 req/s) with exponential backoff on 429/5xx.

The client is the *only* module that talks to the platform. Higher-level
logic (classifier, sync, trader) calls into it; this gives us a single
testing seam (fake the client in tests) and a single place to enforce
hygiene like submission-bounds checks.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

# Load .env once on import. The file lives at the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_REPO_ROOT / ".env")

DEFAULT_BASE = "https://api.sportspredict.com/api/v1"
DEFAULT_REQ_DELAY = 1.0    # platform limit is 60/min → 1/s is safely under
DEFAULT_TIMEOUT = 30.0


def _api_key() -> str:
    key = os.environ.get("SPORTSPREDICT_API_KEY", "").strip().strip('"').strip("'")
    if not key:
        raise RuntimeError(
            "SPORTSPREDICT_API_KEY missing — add it to .env at the repo root."
        )
    return key


def _normalize_probability(raw: float | int | str) -> float:
    """Some platform GETs return probability as a 1–99 integer percent rather
    than the documented 0–1 decimal. Detect by range and normalise to [0, 1]."""
    v = float(raw)
    return v / 100.0 if v > 1.0 else v


def _api_base() -> str:
    return os.environ.get("SPORTSPREDICT_API_BASE", DEFAULT_BASE).rstrip("/")


@dataclass
class Event:
    id: str
    title: str
    status: str
    start_date: str
    end_date: str


@dataclass
class Match:
    id: str
    name: str
    event_id: str
    opening_time: str
    closing_time: str
    open_market_count: int


@dataclass
class Market:
    id: str
    question: str
    status: str            # open | closed | settled
    match_id: str
    match_name: str
    opening_time: str
    closing_time: str
    lobby_id: str


@dataclass
class Lobby:
    id: str
    name: str
    type: str
    is_private: bool
    joined: bool


@dataclass
class PredictionRecord:
    """Returned by GET /predictions or POST /predictions. `probability` is the
    raw value reported by the platform (0–1 in /predictions list, 1–99 in the
    /predictions POST response — caller normalises)."""
    id: str
    market_id: str
    lobby_id: str
    probability: float
    created_date: str
    brier_score: float | None = None
    market_status: str | None = None
    question: str | None = None


class SportsPredictClient:
    """Single-threaded HTTP client with per-request throttle."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        req_delay: float = DEFAULT_REQ_DELAY,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.base_url = (base_url or _api_base()).rstrip("/")
        self.api_key = api_key or _api_key()
        self.req_delay = req_delay
        self._last_call: float | None = None
        self._client = httpx.Client(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "probcup/0.1 (research)",
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "SportsPredictClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _throttle(self) -> None:
        if self._last_call is None:
            return
        wait = self.req_delay - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)

    def _request(
        self, method: str, path: str, *, params: dict | None = None,
        json: dict | None = None, max_retries: int = 4,
    ) -> Any:
        url = f"{self.base_url}{path}"
        for attempt in range(max_retries):
            self._throttle()
            try:
                resp = self._client.request(method, url, params=params, json=json)
                self._last_call = time.monotonic()
            except httpx.HTTPError as exc:
                if attempt == max_retries - 1:
                    raise
                time.sleep((2 ** attempt) * 0.5)
                continue

            if resp.status_code in (429, 502, 503, 504):
                # backoff and retry
                time.sleep((2 ** attempt) * self.req_delay)
                continue
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"{method} {path} → HTTP {resp.status_code}: {resp.text[:500]}"
                )
            if not resp.text:
                return None
            return resp.json()
        raise RuntimeError(f"{method} {path} exhausted retries")

    # ------------------------------------------------------------------
    # Public read endpoints
    # ------------------------------------------------------------------
    def list_events(self, *, limit: int = 50) -> list[Event]:
        data = self._request("GET", "/events", params={"limit": limit}) or []
        return [
            Event(
                id=d["id"], title=d["title"], status=d["status"],
                start_date=d["start_date"], end_date=d["end_date"],
            )
            for d in data
        ]

    def list_lobbies(self, *, event_id: str | None = None) -> list[Lobby]:
        params = {"event_id": event_id} if event_id else None
        data = self._request("GET", "/lobbies", params=params) or []
        return [
            Lobby(
                id=d["id"], name=d["name"], type=d["type"],
                is_private=d["is_private"], joined=d.get("joined", False),
            )
            for d in data
        ]

    def list_matches(
        self, *, event_id: str | None = None, lobby_id: str | None = None,
    ) -> list[Match]:
        params = {}
        if event_id: params["event_id"] = event_id
        if lobby_id: params["lobby_id"] = lobby_id
        data = self._request("GET", "/matches", params=params) or []
        return [
            Match(
                id=d["id"], name=d["name"], event_id=d.get("event_id", ""),
                opening_time=d["opening_time"], closing_time=d["closing_time"],
                open_market_count=d.get("open_market_count", 0),
            )
            for d in data
        ]

    def list_markets(
        self, *, lobby_id: str, match_id: str | None = None,
    ) -> list[Market]:
        params: dict = {"lobby_id": lobby_id}
        if match_id: params["match_id"] = match_id
        data = self._request("GET", "/markets", params=params) or []
        out: list[Market] = []
        for d in data:
            match = d.get("match", {}) or {}
            out.append(Market(
                id=d["id"], question=d["question"], status=d["status"],
                match_id=match.get("id", ""), match_name=match.get("name", ""),
                opening_time=match.get("opening_time", ""),
                closing_time=match.get("closing_time", ""),
                lobby_id=d["lobby_id"],
            ))
        return out

    def list_predictions(self, *, lobby_id: str) -> list[PredictionRecord]:
        data = self._request("GET", "/predictions", params={"lobby_id": lobby_id}) or []
        return [
            PredictionRecord(
                id=d["id"], market_id=d["market_id"], lobby_id=d["lobby_id"],
                probability=_normalize_probability(d["probability"]),
                created_date=d["created_date"],
                brier_score=d.get("brier_score"),
                market_status=d.get("market_status"),
                question=d.get("question"),
            )
            for d in data
        ]

    def list_results(self, *, lobby_id: str) -> list[PredictionRecord]:
        data = self._request("GET", "/results", params={"lobby_id": lobby_id}) or []
        return [
            PredictionRecord(
                id=d["id"], market_id=d["market_id"], lobby_id=d["lobby_id"],
                probability=_normalize_probability(d.get("probability_submitted", 0.0)),
                created_date=d["created_date"],
                brier_score=d.get("brier_score"),
                market_status=d.get("market_status", "settled"),
                question=d.get("question"),
            )
            for d in data
        ]

    # ------------------------------------------------------------------
    # Public write endpoints (gated by sanity bounds)
    # ------------------------------------------------------------------
    def submit_prediction(
        self, *, lobby_id: str, market_id: str, probability_pct: int,
    ) -> PredictionRecord:
        """POST /predictions. `probability_pct` is the integer 1–99 the API
        expects."""
        self._guard_pct(probability_pct)
        body = {
            "lobby_id": lobby_id,
            "market_id": market_id,
            "probability": int(probability_pct),
        }
        d = self._request("POST", "/predictions", json=body)
        return PredictionRecord(
            id=d["id"], market_id=d["market_id"], lobby_id=d["lobby_id"],
            probability=float(d["probability"]), created_date=d["created_date"],
        )

    def update_prediction(
        self, *, prediction_id: str, probability_pct: int,
    ) -> PredictionRecord:
        self._guard_pct(probability_pct)
        d = self._request(
            "PATCH", f"/predictions/{prediction_id}",
            json={"probability": int(probability_pct)},
        )
        return PredictionRecord(
            id=d["id"], market_id=d["market_id"], lobby_id=d["lobby_id"],
            probability=float(d["probability"]), created_date=d["created_date"],
        )

    def submit_batch(
        self, *, lobby_id: str, predictions: list[tuple[str, int]],
    ) -> dict:
        """POST /predictions/batch. Each element of `predictions` is
        (market_id, probability_pct). Returns the raw API response."""
        if len(predictions) > 50:
            raise ValueError("API limit: max 50 predictions per batch")
        for _, pct in predictions:
            self._guard_pct(pct)
        body = {
            "predictions": [
                {"lobby_id": lobby_id, "market_id": mid, "probability": int(pct)}
                for mid, pct in predictions
            ]
        }
        return self._request("POST", "/predictions/batch", json=body)

    @staticmethod
    def _guard_pct(p: int) -> None:
        if not isinstance(p, int):
            raise TypeError(f"probability_pct must be int, got {type(p).__name__}")
        if p < 1 or p > 99:
            raise ValueError(f"probability_pct must be in [1, 99], got {p}")
