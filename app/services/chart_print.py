"""
Telegram chart in the TradingView volume-profile style.

The profile sits on the left of the active range, cyan under the POC and
magenta above it. A compression draws the two converging trendlines.
Head and shoulders, when present, is traced with its neckline.
The volume tree (alberello) is the heavy side of that profile:
under the price for a long, above the price for a short.
"""
import io

import numpy as np


def _num(bar, *keys):
    for key in keys:
        value = bar.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return 0.0


def _swings(values, left=3, right=3, mode="high"):
    points = []
    count = len(values)
    for index in range(left, count - right):
        window = values[index - left:index + right + 1]
        if mode == "high" and values[index] >= np.max(window) and values[index] > values[index - 1] and values[index] > values[index + 1]:
            points.append(index)
        if mode == "low" and values[index] <= np.min(window) and values[index] < values[index - 1] and values[index] < values[index + 1]:
            points.append(index)
    return points


def _profile(lows, highs, volumes, bins=36):
    low = float(np.min(lows))
    high = float(np.max(highs))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return None
    edges = np.linspace(low, high, bins + 1)
    bucket = np.zeros(bins, dtype=float)
    for bar_low, bar_high, volume in zip(lows, highs, volumes):
        if volume <= 0 or bar_high < bar_low:
            continue
        start = int(np.clip(np.searchsorted(edges, bar_low, side="right") - 1, 0, bins - 1))
        end = int(np.clip(np.searchsorted(edges, bar_high, side="left"), 0, bins - 1))
        if end < start:
            end = start
        bucket[start:end + 1] += volume / (end - start + 1)
    total = float(bucket.sum())
    if total <= 0:
        return None
    centers = (edges[:-1] + edges[1:]) / 2
    poc_index = int(np.argmax(bucket))
    ranked = np.argsort(bucket)[::-1]
    chosen = []
    running = 0.0
    for index in ranked:
        chosen.append(int(index))
        running += float(bucket[index])
        if running >= total * 0.70:
            break
    return {
        "centers": centers,
        "volumes": bucket,
        "edges": edges,
        "total": total,
        "poc": float(centers[poc_index]),
        "poc_index": poc_index,
        "vah": float(centers[max(chosen)]),
        "val": float(centers[min(chosen)]),
        "value_indexes": set(chosen),
        "height": float(edges[1] - edges[0]),
    }


def _line(indexes, values):
    slope, intercept = np.polyfit(np.asarray(indexes, dtype=float), np.asarray(values, dtype=float), 1)
    return float(slope), float(intercept)


def _compression(highs, lows, closes):
    count = len(closes)
    if count < 30:
        return {"state": "NONE"}
    start = max(0, count - 120)
    high_points = [index for index in _swings(highs, 3, 3, "high") if index >= start]
    low_points = [index for index in _swings(lows, 3, 3, "low") if index >= start]
    if len(high_points) < 2 or len(low_points) < 2:
        return {"state": "NONE"}
    high_points = high_points[-3:]
    low_points = low_points[-3:]
    resist_slope, resist_intercept = _line(high_points, highs[high_points])
    support_slope, support_intercept = _line(low_points, lows[low_points])
    if resist_slope >= support_slope:
        return {"state": "NONE"}
    width_now = (resist_slope * (count - 1) + resist_intercept) - (support_slope * (count - 1) + support_intercept)
    back = max(start, count - 21)
    width_then = (resist_slope * back + resist_intercept) - (support_slope * back + support_intercept)
    price = float(closes[-1])
    if width_now <= 0 or width_then <= 0 or width_now > width_then * 0.82:
        return {"state": "NONE"}
    if price <= 0 or width_now / price > 0.18:
        return {"state": "NONE"}
    slope_gap = support_slope - resist_slope
    apex = (resist_intercept - support_intercept) / slope_gap if slope_gap else None
    return {
        "state": "COMPRESSED",
        "resist_slope": resist_slope,
        "resist_intercept": resist_intercept,
        "support_slope": support_slope,
        "support_intercept": support_intercept,
        "x0": int(min(high_points[0], low_points[0])),
        "apex": None if apex is None else round(float(apex), 1),
        "width_pct": round(width_now / price * 100, 2),
    }


def _head_shoulders(highs, lows, closes):
    count = len(closes)
    if count < 40:
        return {"pattern": None}
    atr = float(np.mean(highs[-20:] - lows[-20:])) or float(closes[-1]) * 0.02
    high_points = _swings(highs, 4, 4, "high")
    low_points = _swings(lows, 4, 4, "low")
    best = None
    for left, head, right in zip(high_points, high_points[1:], high_points[2:]):
        if right < count - 60:
            continue
        head_price = float(highs[head])
        left_price = float(highs[left])
        right_price = float(highs[right])
        if head_price < left_price * 1.03 or head_price < right_price * 1.03:
            continue
        if abs(left_price - right_price) / head_price > 0.08:
            continue
        troughs = [index for index in low_points if left < index < right]
        if len(troughs) < 2:
            continue
        neck_a = max((index for index in troughs if index < head), default=None)
        neck_b = min((index for index in troughs if index > head), default=None)
        if neck_a is None or neck_b is None:
            continue
        slope, intercept = _line([neck_a, neck_b], [lows[neck_a], lows[neck_b]])
        neck_now = slope * (count - 1) + intercept
        broken = float(closes[-1]) < neck_now - atr * 0.25
        best = {
            "pattern": "HS",
            "left": int(left), "head": int(head), "right": int(right),
            "neck_a": int(neck_a), "neck_b": int(neck_b),
            "neck_slope": slope, "neck_intercept": intercept,
            "broken": bool(broken),
        }
    for left, head, right in zip(low_points, low_points[1:], low_points[2:]):
        if right < count - 60:
            continue
        head_price = float(lows[head])
        left_price = float(lows[left])
        right_price = float(lows[right])
        if head_price > left_price * 0.97 or head_price > right_price * 0.97:
            continue
        if abs(left_price - right_price) / max(left_price, 0.01) > 0.08:
            continue
        peaks = [index for index in high_points if left < index < right]
        if len(peaks) < 2:
            continue
        neck_a = max((index for index in peaks if index < head), default=None)
        neck_b = min((index for index in peaks if index > head), default=None)
        if neck_a is None or neck_b is None:
            continue
        slope, intercept = _line([neck_a, neck_b], [highs[neck_a], highs[neck_b]])
        neck_now = slope * (count - 1) + intercept
        broken = float(closes[-1]) > neck_now + atr * 0.25
        candidate = {
            "pattern": "IHS",
            "left": int(left), "head": int(head), "right": int(right),
            "neck_a": int(neck_a), "neck_b": int(neck_b),
            "neck_slope": slope, "neck_intercept": intercept,
            "broken": bool(broken),
        }
        if best is None or candidate["right"] >= best["right"]:
            best = candidate
    return best or {"pattern": None}


def _volume_tree(profile, price):
    if not profile or price <= 0:
        return {"side": "NONE"}
    centers = profile["centers"]
    volumes = profile["volumes"]
    below = centers < price
    above = centers > price
    below_volume = float(volumes[below].sum())
    above_volume = float(volumes[above].sum())
    total = below_volume + above_volume
    if total <= 0:
        return {"side": "NONE"}

    def _tapers(mask, upward):
        chosen = np.where(mask)[0]
        if len(chosen) < 4:
            return False
        half = len(chosen) // 2
        lower = float(volumes[chosen[:half]].sum())
        upper = float(volumes[chosen[half:]].sum())
        return lower > upper * 1.15 if upward else upper > lower * 1.15

    below_share = below_volume / total
    above_share = above_volume / total
    taper_up = _tapers(below, True)
    taper_down = _tapers(above, False)
    side = "NONE"
    holds_above = price >= profile["poc"]
    holds_below = price <= profile["poc"]
    if below_share >= 0.58 and holds_above and (taper_up or below_share >= 0.70):
        side = "LONG"
    elif above_share >= 0.58 and holds_below and (taper_down or above_share >= 0.70):
        side = "SHORT"
    return {
        "side": side,
        "taper": bool(taper_up if side == "LONG" else taper_down if side == "SHORT" else False),
        "below_share": round(below_share, 3),
        "above_share": round(above_share, 3),
        "poc": round(profile["poc"], 2),
        "vah": round(profile["vah"], 2),
        "val": round(profile["val"], 2),
    }


def _decline_origin(highs, lows, closes):
    """Start of the move whose volume is the master POC: the ATH if price is
    still in that drawdown, otherwise the high that opened the last decline."""
    count = len(closes)
    if count < 20:
        return 0
    peak = int(np.argmax(highs))
    peak_price = float(highs[peak])
    last = float(closes[-1])
    if peak < count - 8 and peak_price > 0 and last <= peak_price * 0.90:
        return peak
    for index in range(count - 15, 6, -1):
        if highs[index] < np.max(highs[max(0, index - 6):index + 7]):
            continue
        if float(np.min(lows[index:])) <= float(highs[index]) * 0.88:
            return index
    return peak if peak < count - 8 else 0
    """Structure Max uses to accept or reject a long."""
    if frame is None or len(frame) < 40:
        return {"compression": {"state": "NONE"}, "head_shoulders": {"pattern": None}, "volume_tree": {"side": "NONE"}}
    window = frame.tail(160)
    highs = window["High"].to_numpy(dtype=float)
    lows = window["Low"].to_numpy(dtype=float)
    closes = window["Close"].to_numpy(dtype=float)
    volumes = np.maximum(window["Volume"].to_numpy(dtype=float), 0)
    profile = _profile(lows, highs, volumes)
    return {
        "compression": _compression(highs, lows, closes),
        "head_shoulders": _head_shoulders(highs, lows, closes),
        "volume_tree": _volume_tree(profile, float(closes[-1])),
    }



def volume_story(bars):
    """Three profiles for an index: master, decline, last 20 sessions."""
    window = bars[-160:]
    if len(window) < 30:
        return {"lines": [], "levels": {}}
    lows = np.array([_num(bar, "low", "l") for bar in window])
    highs = np.array([_num(bar, "high", "h") for bar in window])
    closes = np.array([_num(bar, "close", "c") for bar in window])
    volumes = np.array([_num(bar, "volume", "v") or 1 for bar in window])
    origin = _decline_origin(highs, lows, closes)
    maestro = _profile(lows, highs, volumes, bins=48)
    discesa = _profile(lows[origin:], highs[origin:], volumes[origin:], bins=40)
    recente = _profile(lows[-20:], highs[-20:], volumes[-20:], bins=24) if len(window) >= 20 else None
    price = float(closes[-1])
    levels = {}
    if maestro and maestro.get("poc"):
        levels["maestro"] = {"price": round(maestro["poc"], 2), "label": "POC maestro"}
    if discesa and discesa.get("poc"):
        levels["discesa"] = {"price": round(discesa["poc"], 2), "label": "POC discesa"}
        levels["vah"] = {"price": round(discesa["vah"], 2), "label": "Value area alta"}
        levels["val"] = {"price": round(discesa["val"], 2), "label": "Value area bassa"}
        order = np.argsort(discesa["volumes"])[::-1]
        added = 0
        for index in order:
            center = float(discesa["centers"][index])
            if abs(center - discesa["poc"]) / max(discesa["poc"], 0.01) < 0.012:
                continue
            added += 1
            levels[f"nodo{added}"] = {"price": round(center, 2), "label": f"Nodo volume {added}"}
            if added == 2:
                break
    if recente and recente.get("poc"):
        levels["recente"] = {"price": round(recente["poc"], 2), "label": "POC 20 sedute"}

    lines = []
    if discesa and discesa.get("poc"):
        if price > discesa["vah"]:
            lines.append("Prezzo sopra la value area della discesa: i compratori accettano più in alto.")
        elif price < discesa["val"]:
            lines.append("Prezzo sotto la value area della discesa: i venditori controllano.")
        elif price >= discesa["poc"]:
            lines.append("Dentro la value area, sopra il POC della discesa: tentativo di ripresa, non è uscito.")
        else:
            lines.append("Dentro la value area, sotto il POC della discesa: respinto, il grosso del volume è sopra.")
    if maestro and recente and maestro.get("poc") and recente.get("poc"):
        shift = (recente["poc"] - maestro["poc"]) / maestro["poc"] * 100
        if shift > 1:
            lines.append(f"POC delle ultime 20 sedute salito del {shift:.1f}% sul maestro: il volume si accetta più in alto.")
        elif shift < -1:
            lines.append(f"POC delle ultime 20 sedute sceso del {abs(shift):.1f}% sul maestro: il volume si accetta più in basso.")
        else:
            lines.append("POC delle ultime 20 sedute fermo sul maestro: nessuna nuova accettazione.")
    if maestro and discesa and maestro.get("poc") and discesa.get("poc"):
        if discesa["poc"] > maestro["poc"] * 1.01:
            lines.append("Il POC della discesa è sopra il maestro: la base sta spostando il volume in alto.")
        elif discesa["poc"] < maestro["poc"] * 0.99:
            lines.append("Il POC della discesa è sotto il maestro: il volume della correzione è più in basso.")
    return {"lines": lines, "levels": levels, "price": round(price, 2)}


def render_chart(ticker: str, bars: list, levels: dict, side=None, note=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if not bars or len(bars) < 10:
        return b"", None
    bars = bars[-420:]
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
        if value > 0:
            parsed.append((value, label))

    look_low = float(lows.min())
    look_high = float(highs.max())
    for value, _label in parsed:
        if value > 0:
            look_low = min(look_low, value)
            look_high = max(look_high, value)
    pad = max((look_high - look_low) * 0.08, last * 0.012)
    y_min, y_max = look_low - pad, look_high + pad

    origin = _decline_origin(highs, lows, closes)
    trough = origin + int(np.argmin(lows[origin:]))
    profile = _profile(lows[origin:], highs[origin:], volumes[origin:], bins=48)
    base_profile = _profile(lows[trough:], highs[trough:], volumes[trough:], bins=36) if count - trough >= 12 else None
    shifted = bool(
        profile and base_profile
        and base_profile["poc"] >= profile["poc"] * 1.012
        and base_profile["poc"] > float(lows[trough])
    )

    compression = _compression(highs, lows, closes)
    pattern = _head_shoulders(highs, lows, closes)

    fig, (ax, axv) = plt.subplots(
        2, 1, figsize=(12, 8.2), dpi=120,
        gridspec_kw={"height_ratios": [4.4, 1]},
    )
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0b1220")
    axv.set_facecolor("#0b1220")

    ax.axvspan(origin - 0.5, count - 0.5, color="#16324f", alpha=0.28, zorder=0)

    if profile and profile["volumes"].max() > 0:
        max_width = max(16, (count - origin) * 0.36)
        for index, (center, volume) in enumerate(zip(profile["centers"], profile["volumes"])):
            if not (y_min <= center <= y_max) or volume <= 0:
                continue
            in_value = index in profile["value_indexes"]
            if center <= profile["poc"]:
                color = (0.25, 0.85, 0.86, 0.88 if in_value else 0.30)
            else:
                color = (0.93, 0.45, 0.78, 0.88 if in_value else 0.30)
            width = volume / profile["volumes"].max() * max_width
            ax.barh(
                center, width, height=profile["height"] * 0.92,
                left=origin, color=color, zorder=1, linewidth=0,
            )
        ax.plot([origin, count - 1], [profile["poc"], profile["poc"]], color="#38bdf8", linewidth=1.6, zorder=2)
        ax.text(origin + 1, profile["poc"], f"POC maestro  {profile['poc']:.2f}", color="#e0f2fe", fontsize=8, va="bottom", zorder=6)
        if shifted:
            ax.plot([trough, count - 1], [base_profile["poc"], base_profile["poc"]], color="#fbbf24", linewidth=1.3, linestyle="--", zorder=2)
            ax.text(trough + 1, base_profile["poc"], f"POC shift  {base_profile['poc']:.2f}", color="#fde68a", fontsize=8, va="bottom", zorder=6)

    for index in range(count):
        color = "#22c55e" if closes[index] >= opens[index] else "#f43f5e"
        ax.plot([index, index], [lows[index], highs[index]], color=color, linewidth=0.8, zorder=3)
        body_bottom = min(opens[index], closes[index])
        body_height = abs(closes[index] - opens[index]) or (highs[index] - lows[index]) * 0.04
        half = 0.28 if count > 220 else 0.34
        ax.add_patch(Rectangle((index - half, body_bottom), half * 2, body_height, color=color, zorder=4))

    if compression.get("state") == "COMPRESSED":
        x1 = count - 1
        apex = compression.get("apex")
        x2 = x1 + 8 if apex is None else min(count + 14, max(x1, apex))
        xs = np.array([compression["x0"], x2])
        ax.plot(xs, compression["resist_slope"] * xs + compression["resist_intercept"], color="#fb7185", linewidth=1.5, zorder=5)
        ax.plot(xs, compression["support_slope"] * xs + compression["support_intercept"], color="#38bdf8", linewidth=1.5, zorder=5)
        if apex is not None and origin <= apex <= count + 14:
            y_apex = compression["resist_slope"] * apex + compression["resist_intercept"]
            ax.scatter([apex], [y_apex], marker="x", s=46, color="#fda4af", zorder=6)

    if pattern.get("pattern") in ("HS", "IHS"):
        series = highs if pattern["pattern"] == "HS" else lows
        xs = [pattern["left"], pattern["head"], pattern["right"]]
        ax.plot(xs, [series[index] for index in xs], color="#f8fafc", linewidth=1.15, zorder=6)
        ax.scatter(xs, [series[index] for index in xs], s=18, color="#f8fafc", zorder=6)
        neck_x = np.array([pattern["neck_a"], count - 1])
        neck_y = pattern["neck_slope"] * neck_x + pattern["neck_intercept"]
        ax.plot(neck_x, neck_y, color="#c084fc", linewidth=1.2, linestyle="--", zorder=6)
        name = "Testa e spalle" if pattern["pattern"] == "HS" else "Testa e spalle inverso"
        if pattern.get("broken"):
            name += " rotto"
        ax.text(pattern["head"], series[pattern["head"]], name, color="#e9d5ff", fontsize=8, ha="center", va="bottom", zorder=6)

    palette = {
        "Entrata": "#22c55e", "Entry": "#22c55e", "Stop": "#ef4444",
        "POC": "#38bdf8", "POC maestro": "#38bdf8", "POC discesa": "#22d3ee",
        "POC 20 sedute": "#f59e0b", "Nodo volume": "#38bdf8",
        "Nodo volume 1": "#a78bfa", "Nodo volume 2": "#a78bfa",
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
        ax.axhline(value, color=color, linestyle="-" if label in ("Entrata", "Entry") else "--", linewidth=0.9, alpha=0.9, zorder=2)
        ax.annotate(
            f"{label}  {value:.2f}  {(value / last - 1) * 100:+.1f}%",
            xy=(count - 1, value),
            xytext=(count + 1.2, label_y),
            color=color,
            fontsize=8,
            va="center",
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6} if abs(label_y - value) > gap else None,
            zorder=6,
        )

    ax.set_ylim(y_min, y_max)
    ax.set_xlim(-1, count + 16)
    ax.set_xticks([])
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.grid(True, color="#1e293b", linewidth=0.4)
    for spine in ax.spines.values():
        spine.set_color("#1e293b")

    volume_colors = ["#22c55e" if closes[index] >= opens[index] else "#f43f5e" for index in range(count)]
    average = np.convolve(volumes, np.ones(20) / 20, mode="same")
    for index, color in enumerate(volume_colors):
        if volumes[index] > average[index] * 1.8:
            volume_colors[index] = "#4ade80" if closes[index] >= opens[index] else "#fb7185"
    axv.bar(range(count), volumes, color=volume_colors, width=0.72, zorder=2)
    step = max(1, count // 5)
    ticks = list(range(0, count, step))
    axv.set_xticks(ticks)
    axv.set_xticklabels([str(bars[index].get("date") or bars[index].get("t") or "")[:10] for index in ticks], color="#94a3b8", fontsize=7)
    axv.tick_params(colors="#94a3b8", labelsize=7)
    axv.set_xlim(-1, count + 16)
    for spine in axv.spines.values():
        spine.set_color("#1e293b")

    notes = ["POC maestro"]
    if shifted:
        notes.append("POC shift")
    if compression.get("state") == "COMPRESSED":
        notes.append("compressione")
    if pattern.get("pattern") == "HS":
        notes.append("testa e spalle")
    elif pattern.get("pattern") == "IHS":
        notes.append("testa e spalle inverso")
    first = str(bars[0].get("date") or "")[:10]
    end = str(bars[-1].get("date") or "")[:10]
    title = f"{ticker}   daily   {first}  →  {end}"
    if notes:
        title += "   ·   " + "  ·  ".join(notes)
    ax.set_title(title, color="#f8fafc", fontsize=11, loc="left")

    if note:
        fig.text(0.012, 0.012, note, color="#e2e8f0", fontsize=8, va="bottom", ha="left")
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    else:
        fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue(), (profile["poc"] if profile else None)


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
