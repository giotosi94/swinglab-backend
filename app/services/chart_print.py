"""
Generate a strategy chart image for Telegram.
Candles + Volume Profile + compression lines.
"""
import io


def render_chart(ticker: str, bars: list, levels: dict) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import numpy as np

    if not bars or len(bars) < 10:
        return b""
    bars = bars[-120:]
    # Normalize field names (Alpaca uses o/h/l/c/v)
    def _f(b, *keys):
        for k in keys:
            v = b.get(k)
            if v is not None:
                return float(v)
        return 0.0
    opens = np.array([_f(b, "open", "o") for b in bars])
    highs = np.array([_f(b, "high", "h") for b in bars])
    lows = np.array([_f(b, "low", "l") for b in bars])
    closes = np.array([_f(b, "close", "c") for b in bars])
    volumes = np.array([_f(b, "volume", "v") or 1 for b in bars])
    if closes.max() <= 0 or (closes.max() - closes.min()) < 0.01:
        return b""
    n = len(bars)

    fig, (ax, axv) = plt.subplots(2, 1, figsize=(12, 6), dpi=100, gridspec_kw={"height_ratios": [4, 1]}, sharex=True)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    axv.set_facecolor("#0f172a")

    # Candles
    for i in range(n):
        color = "#22c55e" if closes[i] >= opens[i] else "#ef4444"
        ax.plot([i, i], [lows[i], highs[i]], color=color, linewidth=0.8)
        body_bottom = min(opens[i], closes[i])
        body_height = abs(closes[i] - opens[i]) or (highs[i] - lows[i]) * 0.05
        ax.add_patch(Rectangle((i - 0.3, body_bottom), 0.6, body_height, color=color))

    # Volume Profile
    price_min, price_max = lows.min(), highs.max()
    if price_max > price_min:
        bins = 18
        hist, edges = np.histogram(closes, bins=bins, weights=volumes, range=(price_min, price_max))
        if hist.max() > 0:
            poc_idx = int(np.argmax(hist))
            poc = (edges[poc_idx] + edges[poc_idx + 1]) / 2
            for j, h in enumerate(hist):
                y = (edges[j] + edges[j + 1]) / 2
                width = h / hist.max() * 6
                color = "#38bdf8" if j == poc_idx else "#1e3a5f"
                ax.barh(y, width, height=(edges[1] - edges[0]) * 0.75, left=n + 0.5, color=color, alpha=0.75)
            ax.axhline(poc, color="#38bdf8", linestyle=":", linewidth=0.8, alpha=0.6)
            ax.text(n + 7, poc, f"POC {poc:.2f}", color="#38bdf8", fontsize=7, va="center")

    # Compression lines (last 15 bars)
    if n >= 15:
        x = np.arange(n)
        try:
            upper = np.polyval(np.polyfit(x[-15:], highs[-15:], 1), x)
            lower = np.polyval(np.polyfit(x[-15:], lows[-15:], 1), x)
            ax.plot(x, upper, color="#f59e0b", linestyle="--", linewidth=1, alpha=0.8)
            ax.plot(x, lower, color="#f59e0b", linestyle="--", linewidth=1, alpha=0.8)
        except Exception:
            pass

    # Strategy levels
    colors = {"entry": "#22c55e", "stop": "#ef4444", "t1": "#f59e0b", "t2": "#f97316", "t3": "#a855f7"}
    for name, value in (levels or {}).items():
        if not value or value <= 0:
            continue
        ax.axhline(value, color=colors.get(name, "#94a3b8"), linestyle="--", linewidth=0.7, alpha=0.7)
        ax.text(0, value, f" {name} {value:.2f}", color=colors.get(name, "#94a3b8"), fontsize=6, va="center")

    # Volume
    axv.bar(range(n), volumes, color="#334155", width=0.6)
    axv.tick_params(colors="#94a3b8", labelsize=6)
    axv.set_ylabel("Vol", color="#94a3b8", fontsize=7)

    first_date = bars[0].get("date") or bars[0].get("t") or ""
    last_date = bars[-1].get("date") or bars[-1].get("t") or ""
    date_range = f"{str(first_date)[:10]} → {str(last_date)[:10]}" if first_date else "daily"
    peak = highs.max()
    dd_pct = (closes[-1] - peak) / peak * 100 if peak > 0 else 0
    hell = "INFERNO" if dd_pct < -40 else "DRAWDOWN" if dd_pct < -20 else "OK"
    title_color = "#ef4444" if hell == "INFERNO" else "#f59e0b" if hell == "DRAWDOWN" else "white"
    ax.set_title(f"{ticker} · 1D · {date_range} · {hell} {dd_pct:.0f}%", color=title_color, fontsize=10, loc="left")
    ax.axhline(peak, color="#64748b", linestyle=":", linewidth=0.6, alpha=0.5)
    ax.text(0, peak, f" peak {peak:.1f}", color="#64748b", fontsize=6, va="center")
    ax.tick_params(colors="#94a3b8", labelsize=7)
    for spine in list(ax.spines.values()) + list(axv.spines.values()):
        spine.set_color("#1e293b")
    ax.grid(True, color="#1e293b", linewidth=0.4)
    ax.set_xlim(-1, n + 10)

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    poc_val = None
    try:
        poc_val = poc
    except Exception:
        pass
    return buf.getvalue(), poc_val


def build_caption(ticker: str, levels: dict, quality: str, status: str) -> str:
    return (
        f"<b>{ticker}</b> · {status}\n"
        f"Quality: {quality or '—'}\n"
        f"Entry: {levels.get('entry') or '—'} · Stop: {levels.get('stop') or '—'}\n"
        f"T1: {levels.get('t1') or '—'} · T2: {levels.get('t2') or '—'} · T3: {levels.get('t3') or '—'}\n"
        f"POC: {levels.get('poc') or '—'}"
    )
