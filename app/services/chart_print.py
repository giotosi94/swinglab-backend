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
    bars = bars[-250:]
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

    fig, (ax, axv) = plt.subplots(2, 1, figsize=(14, 6), dpi=100, gridspec_kw={"height_ratios": [4, 1]}, sharex=True)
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

    # Volume profile stays as context. The decision lines are the chart levels.
    price_min, price_max = float(lows.min()), float(highs.max())
    if price_max > price_min:
        bins = 24
        hist, edges = np.histogram(closes, bins=bins, weights=volumes, range=(price_min, price_max))
        if hist.max() > 0:
            for j, height in enumerate(hist):
                y = (edges[j] + edges[j + 1]) / 2
                width = height / hist.max() * 6
                ax.barh(y, width, height=(edges[1] - edges[0]) * 0.7, left=n + 0.5, color="#1e3a5f", alpha=0.75)

    if n >= 15:
        x = np.arange(n)
        try:
            upper = np.polyval(np.polyfit(x[-15:], highs[-15:], 1), x)
            lower = np.polyval(np.polyfit(x[-15:], lows[-15:], 1), x)
            ax.plot(x, upper, color="#f59e0b", linestyle="--", linewidth=1, alpha=0.8)
            ax.plot(x, lower, color="#f59e0b", linestyle="--", linewidth=1, alpha=0.8)
        except Exception:
            pass

    palette = {
        "Entry": "#22c55e",
        "Stop": "#ef4444",
        "POC": "#38bdf8",
        "Nodo volume": "#38bdf8",
        "Chiusura inefficienza": "#f59e0b",
        "Inefficienza": "#fbbf24",
        "Minimo precedente": "#a855f7",
        "Massimo precedente": "#c084fc",
        "Massimi": "#e2e8f0",
        "Minimi": "#e2e8f0",
        "Fib 1.272": "#94a3b8",
        "Fib 1.618": "#94a3b8",
    }
    for name, raw in (levels or {}).items():
        if isinstance(raw, dict):
            value = float(raw.get("price") or 0)
            label = raw.get("label") or name
        else:
            try:
                value = float(raw or 0)
            except (TypeError, ValueError):
                continue
            label = {"entry": "Entry", "stop": "Stop"}.get(name, name.upper())
        if value <= 0:
            continue
        color = palette.get(label, "#94a3b8")
        ax.axhline(value, color=color, linestyle="--" if label != "Entry" else "-", linewidth=0.9, alpha=0.9)
        ax.text(n + 7, value, f"{label} {value:.2f}", color=color, fontsize=7, va="center")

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
    ax.set_xlim(-1, n + 22)

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    poc_val = None
    for raw in (levels or {}).values():
        if isinstance(raw, dict) and raw.get("label") == "POC":
            poc_val = raw.get("price")
            break
    return buf.getvalue(), poc_val


def build_caption(ticker: str, levels: dict, quality: str, status: str) -> str:
    def shown(raw):
        if isinstance(raw, dict):
            price = raw.get("price")
            label = raw.get("label") or ""
            return f"{label} {price}" if price else None
        return str(raw) if raw else None

    lines = [f"<b>{ticker}</b> · {status}", f"Quality: {quality or '—'}"]
    entry = shown(levels.get("entry"))
    stop = shown(levels.get("stop"))
    lines.append(f"Entry: {entry or '—'} · Stop: {stop or '—'}")
    for key in ("t1", "t2", "t3", "moon"):
        text = shown(levels.get(key))
        if text:
            lines.append(text)
    return "\n".join(lines)
