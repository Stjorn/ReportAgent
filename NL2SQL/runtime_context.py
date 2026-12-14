"""Build ephemeral time context for model requests."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def _resolve_timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(
            f"Unknown timezone {name!r}; install the platform timezone database or use a valid IANA name"
        ) from exc

def build_hidden_system_context(
    timezone: str = "Asia/Shanghai",
    extra_notes: str | None = None,
    *,
    now: datetime | None = None,
) -> str:
    """Return per-request context that is intentionally excluded from memory."""
    zone = _resolve_timezone(timezone)
    now = datetime.now(zone) if now is None else now.astimezone(zone)
    iso_date = now.strftime("%Y-%m-%d")
    iso_time = now.strftime("%H:%M:%S %Z")
    base = [
        "RUNTIME_CONTEXT:",
        f"- now_local: {iso_date} {iso_time}",
        f"- timezone: {timezone}",
        f"- today: {iso_date}",
        "Guidelines:",
        "- Treat the time above as the source of truth for any time/date questions.",
        "- Do not guess current date/time from training cutoffs.",
    ]
    if extra_notes:
        base.append(f"- notes: {extra_notes}")
    return "\n".join(base)
