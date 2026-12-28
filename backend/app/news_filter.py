"""
Live USD High-Impact News Filter (ForexFactory public weekly JSON feed).
Blocks NEW entries from `before_min` minutes BEFORE release until `after_min`
minutes AFTER release (default: 30m before -> 30m after), while leaving
already-RUNNING positions monitored normally.

Cached in memory for 30 minutes to stay fast and avoid rate limits.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import threading
import time
from typing import Any

from curl_cffi import requests as creq

FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
CACHE_TTL_SEC = 1800.0   # 30 minutes
ERROR_BACKOFF_SEC = 300.0  # 5 minutes retry backoff on error
WIB_TZ = timezone(timedelta(hours=7))

_lock = threading.Lock()
_events: list[dict[str, Any]] = []
_last_fetch_ts: float = 0.0
_last_ok: bool = False
_next_retry_ts: float = 0.0
_session = creq.Session(impersonate="chrome")


def _fmt_wib(dt_utc: datetime) -> str:
    dt_wib = dt_utc.astimezone(WIB_TZ)
    months = ("Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des")
    return f"{dt_wib.day} {months[dt_wib.month - 1]} {dt_wib.strftime('%H:%M')} WIB"


def _fmt_wib_hm(dt_utc: datetime) -> str:
    return dt_utc.astimezone(WIB_TZ).strftime("%H:%M WIB")


def refresh_news_cache(force: bool = False) -> list[dict[str, Any]]:
    global _events, _last_fetch_ts, _last_ok, _next_retry_ts
    now_mono = time.monotonic()
    with _lock:
        if not force:
            if _last_ok and (now_mono - _last_fetch_ts) < CACHE_TTL_SEC:
                return list(_events)
            if (not _last_ok) and now_mono < _next_retry_ts:
                return list(_events)
        try:
            resp = _session.get(
                FF_CALENDAR_URL,
                headers={"Cache-Control": "no-cache"},
                timeout=6,
            )
            if resp.status_code == 200:
                raw = resp.json()
                parsed: list[dict[str, Any]] = []
                if isinstance(raw, list):
                    for item in raw:
                        if not isinstance(item, dict):
                            continue
                        if str(item.get("country", "")).upper() != "USD":
                            continue
                        if str(item.get("impact", "")).lower() != "high":
                            continue
                        date_str = str(item.get("date", "")).strip()
                        title = str(item.get("title", "USD High-Impact News")).strip()
                        if not date_str:
                            continue
                        try:
                            dt_utc = datetime.fromisoformat(date_str).astimezone(timezone.utc)
                        except ValueError:
                            continue
                        parsed.append({"title": title, "dt_utc": dt_utc, "ts": int(dt_utc.timestamp())})
                parsed.sort(key=lambda x: x["ts"])
                _events = parsed
                _last_fetch_ts = now_mono
                _last_ok = True
            else:
                _next_retry_ts = now_mono + ERROR_BACKOFF_SEC
        except Exception:
            _next_retry_ts = now_mono + ERROR_BACKOFF_SEC
        return list(_events)


def get_news_guard(
    now_utc: datetime | None = None,
    before_min: int = 30,
    after_min: int = 30,
) -> dict[str, Any]:
    """Return live USD High-Impact news pause status & next upcoming event."""
    events = refresh_news_cache(force=False)
    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_ts = now_dt.timestamp()
    before_sec = before_min * 60
    after_sec = after_min * 60

    active: dict[str, Any] | None = None
    upcoming: dict[str, Any] | None = None

    for ev in events:
        ev_ts = float(ev["ts"])
        start_ts = ev_ts - before_sec
        end_ts = ev_ts + after_sec
        if start_ts <= now_ts <= end_ts:
            ev_dt = ev["dt_utc"]
            pause_start_dt = ev_dt - timedelta(minutes=before_min)
            resume_dt = ev_dt + timedelta(minutes=after_min)
            active = {
                "title": ev["title"],
                "event_ts": ev["ts"],
                "time_wib": _fmt_wib(ev_dt),
                "pause_start_wib": _fmt_wib_hm(pause_start_dt),
                "resume_wib": _fmt_wib_hm(resume_dt),
                "minutes_to_event": round((ev_ts - now_ts) / 60.0),
                "minutes_to_resume": max(0, round((end_ts - now_ts) / 60.0)),
            }
            break
        if ev_ts > now_ts and upcoming is None:
            ev_dt = ev["dt_utc"]
            pause_start_dt = ev_dt - timedelta(minutes=before_min)
            upcoming = {
                "title": ev["title"],
                "event_ts": ev["ts"],
                "time_wib": _fmt_wib(ev_dt),
                "pause_start_wib": _fmt_wib_hm(pause_start_dt),
                "minutes_until": max(0, round((ev_ts - now_ts) / 60.0)),
            }

    return {
        "blocked": active is not None,
        "before_min": before_min,
        "after_min": after_min,
        "active_event": active,
        "next_event": upcoming,
        "source_ok": _last_ok,
        "event_count": len(events),
    }
