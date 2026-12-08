"""
Generate a strategy chart image for Telegram.
Shows price, POC, entry, stop, T1/T2/T3.
"""
import io
from datetime import datetime

def render_chart(ticker: str, bars: list, levels: dict) -> bytes:
    """Render a PNG chart. bars = [{date, open, high, low, close, volume}]"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not bars:
        return b""
    closes = [float(b.get("close") or 0) for b in bars[-60:]]
    dates = list(range(len(closes)))
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=100)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.plot(dates, closes, color="#e2e8f0", linewidth=1.2)
    # Levels
    colors = {"poc": "#38bdf8", "entry": "#22c55e", "stop": "#ef4444", "t1": "#f59e0b", "t2": "#f97316", "t3": "#a855f7"}
    for name, value in levels.items():
        if not value or value <= 0:
            continue
        ax.axhline(value, color=colors.get(name, "#94a3b8"), linestyle="--", linewidth=0.8, alpha=0.8)
        ax.text(len(closes) - 1, value, f" {name} {value:.2f}", color=colors.get(name, "#94a3b8"), fontsize=7, va="center")
    ax.set_title(f"{ticker} · Max Strategy", color="white", fontsize=11, loc="left")
    ax.tick_params(colors="#94a3b8", labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#1e293b")
    ax.grid(True, color="#1e293b", linewidth=0.5)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def build_caption(ticker: str, levels: dict, quality: str, status: str) -> str:
    return (
        f"<b>{ticker}</b> · {status}\n"
        f"Quality: {quality or '—'}\n"
        f"Entry: {levels.get('entry') or '—'} · Stop: {levels.get('stop') or '—'}\n"
        f"T1: {levels.get('t1') or '—'} · T2: {levels.get('t2') or '—'} · T3: {levels.get('t3') or '—'}\n"
        f"POC: {levels.get('poc') or '—'}"
    )
