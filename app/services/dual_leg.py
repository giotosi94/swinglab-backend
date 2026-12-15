"""Seconda gamba Max. Solo calcolo: non piazza ordini e non tocca APM."""

REQUIRED_RR = 1.867  # pesi 50/50, per portare il totale a 1.4
STOP_RATIO = 2.0 / 3.0  # stop della seconda = 2/3 dello stop della prima


def evaluate_runner(entry: float, stop1: float, targets: list) -> dict:
    """Ritorna la seconda gamba solo se un livello struttura raggiunge il RR richiesto."""
    if entry <= 0 or stop1 <= 0 or stop1 >= entry:
        return {"enabled": False, "reason": "invalid_prices"}
    risk1 = entry - stop1
    stop2 = round(entry - risk1 * STOP_RATIO, 2)
    risk2 = entry - stop2
    if risk2 <= 0:
        return {"enabled": False, "reason": "invalid_runner_stop"}
    best = None
    for name, level in targets:
        level = float(level or 0)
        if level <= entry:
            continue
        rr = (level - entry) / risk2
        if best is None or rr > best["rr"]:
            best = {"name": name, "level": round(level, 2), "rr": round(rr, 3)}
    if not best or best["rr"] < REQUIRED_RR:
        return {
            "enabled": False,
            "reason": "rr_too_low",
            "stop2": stop2,
            "best_rr": best["rr"] if best else 0,
            "required_rr": REQUIRED_RR,
        }
    return {
        "enabled": True,
        "weight": 0.5,
        "stop": stop2,
        "target": best["level"],
        "target_name": best["name"],
        "rr": best["rr"],
        "required_rr": REQUIRED_RR,
        "reason": "qualified",
    }
