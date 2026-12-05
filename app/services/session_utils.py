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

from datetime import datetime
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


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

    # Weekend / weekly boundary
    # Sat all day closed
    if wd == 5:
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
    # Regular 09:30–16:00
    elif minutes < 16 * 60:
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
    }
