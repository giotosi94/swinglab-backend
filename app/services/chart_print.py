"""
Telegram chart: candles, volume, and the levels that matter on this name.
The price scale stays on the candles. Levels outside that range stay in the caption.
"""
import io


def render_chart(ticker: str, bars: list, levels: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import numpy as np

    if not bars or len(bars) < 10:
        return b"", None
    bars = bars[-140:]

    def _num(bar, *keys):
        for key in keys:
            value = bar.get(key)
            if value is not None:
                return float(value)
        return 0.0

    opens = np.array([_num(bar, "open", "o") for bar in bars])
    highs = np.array([_num(bar, "high", "h") for bar in bars])
    lows = np.array([_num(bar, "low", "l") for bar in bars])
    closes = np.array([_num(bar, "close", "c") for bar in bars])
    volumes = np.array([_num(bar, "volume", "v") or 1 for bar in bars])
    if closes.max() <= 0 or (closes.max() - closes.min()) < 0.01:
        return b"", None
    count = len(bars)
    last = float(closes[-1])

    parsed = []
    for name, raw in (levels or {}).items():
        if isinstance(raw, dict):
            value = float(raw.get("price") or 0)
            label = raw.get("label") or name
        else:
            try:
                value = float(raw or 0)
            except (TypeError, ValueError):
                continue
            label = {"entry": "Entrata", "stop": "Stop"}.get(name, str(name).upper())
        if value <= 0:
            continue
        parsed.append((value, label))

    look = slice(-70, None)
    low = float(lows[look].min())
    high = float(highs[look].max())
    for value, _label in parsed:
        if last * 0.82 <= value <= last * 1.35:
            low = min(low, value)
            high = max(high, value)
    pad = max((high - low) * 0.14, last * 0.01)
    y_min, y_max = low - pad, high + pad

    fig, (ax, axv) = plt.subplots(
        2, 1, figsize=(11, 8), dpi=120,
        gridspec_kw={"height_ratios": [4.2, 1]},
    )
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    axv.set_facecolor("#0f172a")

    price_min = float(min(lows.min(), y_min))
    price_max = float(max(highs.max(), y_max))
    if price_max > price_min and volumes.sum() > 0:
        hist, edges = np.histogram(closes, bins=22, weights=volumes, range=(price_min, price_max))
        if hist.max() > 0:
            for index, height in enumerate(hist):
                center = (edges[index] + edges[index + 1]) / 2
                if not (y_min <= center <= y_max):
                    continue
                width = height / hist.max() * count * 0.18
                ax.barh(
                    center, width, height=(edges[1] - edges[0]) * 0.85,
                    left=0, color="#1e3a5f", alpha=0.55, zorder=0,
                )

    for index in range(count):
        color = "#22c55e" if closes[index] >= opens[index] else "#ef4444"
        ax.plot([index, index], [lows[index], highs[index]], color=color, linewidth=0.9, zorder=2)
        body_bottom = min(opens[index], closes[index])
        body_height = abs(closes[index] - opens[index]) or (highs[index] - lows[index]) * 0.04
        ax.add_patch(Rectangle((index - 0.32, body_bottom), 0.64, body_height, color=color, zorder=3))

    if count >= 18:
        window = np.arange(count - 18, count)
        try:
            upper = np.polyval(np.polyfit(window, highs[-18:], 1), window)
            lower = np.polyval(np.polyfit(window, lows[-18:], 1), window)
            ax.plot(window, upper, color="#f59e0b", linestyle="--", linewidth=1.1, alpha=0.85, zorder=1)
            ax.plot(window, lower, color="#f59e0b", linestyle="--", linewidth=1.1, alpha=0.85, zorder=1)
        except Exception:
            pass

    palette = {
        "Entrata": "#22c55e", "Entry": "#22c55e", "Stop": "#ef4444",
        "POC": "#38bdf8", "Nodo volume": "#38bdf8",
        "Chiusura inefficienza": "#f59e0b", "Inefficienza": "#fbbf24",
        "Minimo precedente": "#c084fc", "Massimo precedente": "#a855f7",
        "Massimi": "#e2e8f0", "Minimi": "#e2e8f0",
        "Fib 1.272": "#94a3b8", "Fib 1.618": "#94a3b8",
    }
    visible = [(value, label) for value, label in parsed if y_min < value < y_max]
    visible.sort(key=lambda item: item[0])
    gap = (y_max - y_min) * 0.045
    text_y = []
    cursor = y_min
    for value, _label in visible:
        placed = value if value - cursor >= gap else cursor + gap
        text_y.append(min(placed, y_max))
        cursor = text_y[-1]
    for (value, label), label_y in zip(visible, text_y):
        color = palette.get(label, "#94a3b8")
        ax.axhline(value, color=color, linestyle="-" if label in ("Entrata", "Entry") else "--", linewidth=1.0, alpha=0.95, zorder=1)
        ax.annotate(
            f"{label}  {value:.2f}  {(value / last - 1) * 100:+.1f}%",
            xy=(count - 1, value),
            xytext=(count + 1.5, label_y),
            color=color,
            fontsize=8,
            va="center",
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6} if abs(label_y - value) > gap else None,
            zorder=4,
        )

    ax.set_ylim(y_min, y_max)
    ax.set_xlim(-1, count + 16)
    ax.set_xticks([])
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.grid(True, color="#1e293b", linewidth=0.4)
    for spine in ax.spines.values():
        spine.set_color("#1e293b")

    axv.bar(range(count), volumes, color="#334155", width=0.7, zorder=2)
    step = max(1, count // 5)
    ticks = list(range(0, count, step))
    axv.set_xticks(ticks)
    axv.set_xticklabels([str(bars[index].get("date") or bars[index].get("t") or "")[:10] for index in ticks], color="#94a3b8", fontsize=7)
    axv.tick_params(colors="#94a3b8", labelsize=7)
    axv.set_xlim(-1, count + 16)
    for spine in axv.spines.values():
        spine.set_color("#1e293b")

    peak = float(highs.max())
    drawdown = (last - peak) / peak * 100 if peak else 0
    state = "INFERNO" if drawdown < -40 else "DRAWDOWN" if drawdown < -20 else "OK"
    title_color = "#ef4444" if state == "INFERNO" else "#f59e0b" if state == "DRAWDOWN" else "#f8fafc"
    first = str(bars[0].get("date") or "")[:10]
    end = str(bars[-1].get("date") or "")[:10]
    ax.set_title(f"{ticker}   daily · target weekly   {first}  →  {end}   {state} {drawdown:.0f}%", color=title_color, fontsize=11, loc="left")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    poc = next((value for value, label in parsed if label == "POC"), None)
    return buf.getvalue(), poc


def build_caption(ticker: str, levels: dict, quality: str, status: str) -> str:
    def price_of(raw):
        if isinstance(raw, dict):
            return raw.get("price"), raw.get("label") or ""
        try:
            return float(raw), ""
        except (TypeError, ValueError):
            return None, ""

    lines = [f"<b>{ticker}</b> · {status}"]
    if quality:
        lines.append(f"Qualità: {quality}")
    entry, _entry_label = price_of(levels.get("entry"))
    stop, _stop_label = price_of(levels.get("stop"))
    if entry or stop:
        lines.append(f"Entrata {entry or '—'} · Stop {stop or '—'}")
    order = 1
    for key in ("t1", "t2", "t3", "moon"):
        value, label = price_of(levels.get(key))
        if not value:
            continue
        dist = f" ({(value / entry - 1) * 100:+.1f}%)" if entry else ""
        lines.append(f"{order}. {label or key.upper()} {value}{dist}")
        order += 1
    return "\n".join(lines)
