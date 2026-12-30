"""
US equity session helpers for SwingLab 23/5 (Alpaca overnight + extended).

All times America/New_York.

Approx calendar (Alpaca 23/5 style):
- Closed: Saturday; Sunday before 20:00; Friday from 20:00
- Maintenance: ~20:00–21:00 ET (daily pause between sessions)
- Overnight: 21:00–04:00 (and Sunday 20:00–21:00 treated as open after maint if needed)
- Pre-market: 04:00–09:30
- Regular: 09:30–16:00
- After-hours: 16:00–20:00
"""

from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

# NYSE full closures. Observed dates when the holiday falls on a weekend.
NYSE_HOLIDAYS = {
    date(2026, 1, 1): "Capodanno",
    date(2026, 1, 19): "Martin Luther King",
    date(2026, 2, 16): "Presidents Day",
    date(2026, 4, 3): "Venerdì Santo",
    date(2026, 5, 25): "Memorial Day",
    date(2026, 6, 19): "Juneteenth",
    date(2026, 7, 3): "Independence Day",
    date(2026, 9, 7): "Labor Day",
    date(2026, 11, 26): "Thanksgiving",
    date(2026, 12, 25): "Natale",
    date(2027, 1, 1): "Capodanno",
    date(2027, 1, 18): "Martin Luther King",
    date(2027, 2, 15): "Presidents Day",
    date(2027, 3, 26): "Venerdì Santo",
    date(2027, 5, 31): "Memorial Day",
    date(2027, 6, 18): "Juneteenth",
    date(2027, 7, 5): "Independence Day",
    date(2027, 9, 6): "Labor Day",
    date(2027, 11, 25): "Thanksgiving",
    date(2027, 12, 24): "Natale",
}

# Early close at 13:00 ET.
NYSE_EARLY_CLOSE = {
    date(2026, 11, 27): "Black Friday",
    date(2026, 12, 24): "Vigilia di Natale",
    date(2027, 11, 26): "Black Friday",
    date(2027, 12, 23): "Vigilia di Natale",
}


def upcoming_closures(et_now: datetime, days: int = 90) -> list[dict]:
    """Full closures and early closes in the next window."""
    today = et_now.date()
    out = []
    for day, name in sorted(NYSE_HOLIDAYS.items()):
        if today <= day <= today + timedelta(days=days):
            out.append({"date": day.isoformat(), "name": name, "kind": "chiuso"})
    for day, name in sorted(NYSE_EARLY_CLOSE.items()):
        if today <= day <= today + timedelta(days=days):
            out.append({"date": day.isoformat(), "name": name, "kind": "chiusura anticipata 13:00 ET"})
    return sorted(out, key=lambda item: item["date"])[:6]




def now_et() -> datetime:
    return datetime.now(ET)


def get_market_session(et_now: datetime | None = None) -> dict:
    """Return session flags for 23/5 trading."""
    et_now = et_now or now_et()
    if et_now.tzinfo is None:
        et_now = et_now.replace(tzinfo=ET)
    else:
        et_now = et_now.astimezone(ET)

    wd = et_now.weekday()  # Mon=0 ... Sun=6
    h = et_now.hour
    m = et_now.minute
    minutes = h * 60 + m
    today = et_now.date()
    holiday = NYSE_HOLIDAYS.get(today)
    early = NYSE_EARLY_CLOSE.get(today)
    closures = upcoming_closures(et_now)

    # Weekend / weekly boundary
    # Sat all day closed
    if holiday:
        session = "closed"
    elif wd == 5:
        session = "closed"
    # Sunday before 20:00 closed; from 20:00 overnight opens (after short maint)
    elif wd == 6 and minutes < 20 * 60:
        session = "closed"
    # Friday from 20:00 closed until Sunday 20:00
    elif wd == 4 and minutes >= 20 * 60:
        session = "closed"
    # Daily maintenance ~20:00–21:00 ET (Mon–Thu and Sunday open path)
    elif 20 * 60 <= minutes < 21 * 60 and wd in (0, 1, 2, 3, 6):
        session = "maintenance"
    # Overnight 21:00–04:00 (and Sun 21:00+)
    elif minutes >= 21 * 60 or minutes < 4 * 60:
        session = "overnight"
    # Pre-market 04:00–09:30
    elif minutes < 9 * 60 + 30:
        session = "premarket"
    # Regular 09:30–16:00, or until 13:00 on an early close
    elif minutes < (13 * 60 if early else 16 * 60):
        session = "regular"
    # After-hours 16:00–20:00
    else:
        session = "afterhours"

    is_regular = session == "regular"
    is_extended = session in ("premarket", "afterhours")
    is_overnight = session == "overnight"
    is_open = session in ("regular", "premarket", "afterhours", "overnight")

    return {
        "session": session,
        "is_open": is_open,
        "is_regular": is_regular,
        "is_extended": is_extended,
        "is_overnight": is_overnight,
        "is_maintenance": session == "maintenance",
        "is_weekday": wd < 5,
        "eastern_time": et_now.strftime("%Y-%m-%d %H:%M:%S ET"),
        "needs_extended_hours_flag": is_open and not is_regular,
        "holiday": holiday,
        "early_close": early,
        "regular_close_et": "13:00" if early else "16:00",
        "next_closures": closures,
    }
