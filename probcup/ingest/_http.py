"""Shared HTTP helper: per-host throttle, on-disk cache, polite retries.

All ingest modules use this rather than calling httpx/requests directly so
we maintain a consistent rate limit per host and never re-download files we
already have.

See PRD §7 — "scrape politely (≥ 2s delays, single thread, cache aggressively)".
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx

CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "cache"
DEFAULT_DELAY_SEC = 2.0
DEFAULT_TIMEOUT_SEC = 30.0
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0 Safari/537.36 probcup/0.1 (research; contact via repo)"
)


@dataclass
class HttpClient:
    """Single-threaded HTTP client with per-host throttle + filesystem cache."""

    cache_dir: Path = field(default_factory=lambda: CACHE_DIR)
    delay_sec: float = DEFAULT_DELAY_SEC
    timeout_sec: float = DEFAULT_TIMEOUT_SEC
    user_agent: str = DEFAULT_USER_AGENT
    _last_request_at: dict[str, float] = field(default_factory=dict, init=False)
    _client: httpx.Client | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _ensure_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                headers={"User-Agent": self.user_agent},
                timeout=self.timeout_sec,
                follow_redirects=True,
            )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> "HttpClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _cache_path(self, url: str) -> Path:
        h = hashlib.sha256(url.encode()).hexdigest()[:32]
        host = urlparse(url).netloc.replace(":", "_")
        return self.cache_dir / host / f"{h}.bin"

    def _throttle(self, host: str) -> None:
        last = self._last_request_at.get(host)
        if last is None:
            return
        wait = self.delay_sec - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)

    def get_bytes(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        use_cache: bool = True,
        force_refresh: bool = False,
        max_retries: int = 3,
    ) -> bytes:
        """GET with cache + throttle + retry. Returns response body."""
        cache_path = self._cache_path(url)
        if use_cache and not force_refresh and cache_path.exists():
            return cache_path.read_bytes()

        host = urlparse(url).netloc
        client = self._ensure_client()

        last_exc: Exception | None = None
        for attempt in range(max_retries):
            self._throttle(host)
            try:
                resp = client.get(url, headers=dict(headers or {}))
                self._last_request_at[host] = time.monotonic()
                if resp.status_code in (429, 503):
                    backoff = (2**attempt) * self.delay_sec
                    time.sleep(backoff)
                    continue
                resp.raise_for_status()
                content = resp.content
                if use_cache:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_bytes(content)
                return content
            except (httpx.HTTPError, httpx.RequestError) as exc:
                last_exc = exc
                time.sleep((2**attempt) * 0.5)

        raise RuntimeError(f"failed to fetch {url}: {last_exc}")

    def get_text(self, url: str, **kwargs: object) -> str:
        # httpx Response would decode using server-declared charset; we always
        # treat as UTF-8 here since all our sources serve UTF-8 or ASCII.
        return self.get_bytes(url, **kwargs).decode("utf-8", errors="replace")  # type: ignore[arg-type]
