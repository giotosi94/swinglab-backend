"""
Professional Trader Report Generator
====================================
Generates a single, continuous market analysis written as a senior
portfolio manager would write the daily desk brief.

Called at the end of every pipeline run (Orchestrator) or on-demand
via POST /api/agents/professional-report.

v1.1:
- Retry if output truncated (higher max_tokens)
- Soft-close near-complete text instead of discard
- Structured fallback template when all LLMs fail (never empty UI)
- Optional Telegram delivery with split
"""

from datetime import datetime
from app.services.llm_service import llm_ask, llm_available


REPORT_MAX_AGE_HOURS = 6

SYSTEM_PROMPT = """Sei un portfolio manager senior (swing trading US, 3-20 giorni).

Scrivi in italiano, tono professionale e diretto.

Regole strette:
- Un unico testo continuo, niente elenchi, niente markdown.
- Lunghezza: 160-220 parole. NON superare 220 parole.
- Inizia da regime e bias operativo.
- Collega leadership/rotazione al posizionamento.
- Chiudi SEMPRE con una frase completa su rischi e stance (aggressiva / neutrale / difensiva).
- Niente disclaimers, niente "come AI", niente frasi vuote.
- Se stai per finire i token, chiudi la frase corrente e stop."""


def _safe(v, default="N/D"):
    return v if v is not None and v != "" else default


def context_fingerprint(context):
    """Firma compatta del contesto: se uguale, il brief puo' restare."""
    focus = ",".join((context.get("focus_sectors") or [])[:5])
    avoid = ",".join((context.get("avoid_sectors") or [])[:5])
    picks = ",".join((context.get("top_picks") or [])[:4])
    return "|".join([
        str(_safe(context.get("regime"))),
        str(_safe(context.get("regime_detail"))),
        str(round(float(context.get("exposure_multiplier") or 0), 2)),
        str(round(float(context.get("breadth_pct") or 0), 0)),
        str(_safe(context.get("volatility"))),
        str(_safe(context.get("leadership"))),
        str(_safe(context.get("rotation"))),
        focus,
        avoid,
        picks,
    ])


def build_user_prompt(context):
    """Prompt utente compatto: solo fatti operativi."""
    regime = _safe(context.get("regime"))
    detail = _safe(context.get("regime_detail"))
    conf = context.get("confidence", 0)
    exposure = context.get("exposure_multiplier", 0)
    breadth = context.get("breadth_pct", 0)
    vol = _safe(context.get("volatility"))
    leadership = _safe(context.get("leadership"))
    rotation = _safe(context.get("rotation"))
    focus = context.get("focus_sectors") or []
    avoid = context.get("avoid_sectors") or []
    top_picks = context.get("top_picks") or []
    sells = context.get("sells") or []
    approved = context.get("approved_count", 0)
    rejected = context.get("rejected_count", 0)
    executed_buys = context.get("executed_buys", 0)
    executed_sells = context.get("executed_sells", 0)

    lines = [
        "Regime: %s / %s (conf %s)" % (regime, detail, conf),
        "Esposizione: %s%% | Breadth: %s%% | Vol: %s" % (
            round(float(exposure or 0) * 100), breadth, vol
        ),
        "Leadership: %s | Rotazione: %s" % (leadership, rotation),
    ]
    if focus:
        lines.append("FOCUS: %s" % ", ".join(focus[:5]))
    if avoid:
        lines.append("EVITA: %s" % ", ".join(avoid[:5]))
    if top_picks:
        lines.append("Top picks: %s" % ", ".join(top_picks[:5]))
    if sells:
        lines.append("Sell: %s" % ", ".join(sells[:4]))
    lines.append(
        "Risk oggi: appro %s / rej %s | exec BUY %s SELL %s"
        % (approved, rejected, executed_buys, executed_sells)
    )
    tape = context.get("tape") or []
    if tape:
        bits = []
        for item in tape:
            meaning = "freno" if item.get("name") in ("DX", "CL") and item.get("side") == "sopra" else item.get("side")
            bits.append("%s %s POC (%s%%)" % (item.get("name"), meaning, item.get("distance_pct")))
        lines.append("Nastro: %s" % " | ".join(bits))
        lines.append("Nel brief devi usare tutto il nastro, non solo ES e NQ. DX e CL sopra il POC sono un freno.")
    macro_llm = (context.get("macro_llm") or "").strip()
    if macro_llm and len(macro_llm) <= 180:
        lines.append("Nota macro: %s" % macro_llm)

    lines.append(
        "Scrivi il desk brief (160-220 parole). Chiudi con stance e rischio principale."
    )
    return "\n".join(lines)


def _looks_truncated(text):
    t = (text or "").strip()
    if not t or len(t) < 80:
        return True
    if t[-1] in ".!?:;\"'":
        return False
    return True


def _soft_close(text):
    """Se il testo e' quasi completo ma tagliato a meta' frase, chiudi pulito."""
    t = (text or "").strip()
    if not t:
        return t
    if not _looks_truncated(t):
        return t
    # taglia all'ultimo punto forte se esiste
    for sep in (". ", "! ", "? "):
        idx = t.rfind(sep)
        if idx >= 80:
            return t[: idx + 1].strip()
    # altrimenti aggiungi chiusura neutra
    if t[-1] in ",;:-":
        t = t[:-1]
    return t.rstrip() + "."


def _stance_from_context(context):
    regime = str(context.get("regime") or "NEUTRAL").upper()
    try:
        exposure = float(context.get("exposure_multiplier") or 0.5)
    except Exception:
        exposure = 0.5
    if regime in ("CRASH", "BEAR") or exposure < 0.35:
        return "difensiva"
    if regime == "BULL" and exposure >= 0.7:
        return "aggressiva"
    return "neutrale"


def build_fallback_report(context):
    """
    Brief strutturato senza LLM. Mai lasciare la UI vuota.
    Tono da desk: corto, operativo, italiano.
    """
    regime = _safe(context.get("regime"), "NEUTRAL")
    detail = _safe(context.get("regime_detail"), regime)
    conf = context.get("confidence", 0)
    try:
        exposure_pct = round(float(context.get("exposure_multiplier") or 0) * 100)
    except Exception:
        exposure_pct = 50
    breadth = context.get("breadth_pct", 0)
    vol = _safe(context.get("volatility"), "N/D")
    leadership = _safe(context.get("leadership"))
    rotation = _safe(context.get("rotation"))
    focus = context.get("focus_sectors") or []
    avoid = context.get("avoid_sectors") or []
    top_picks = context.get("top_picks") or []
    sells = context.get("sells") or []
    approved = context.get("approved_count", 0)
    rejected = context.get("rejected_count", 0)
    executed_buys = context.get("executed_buys", 0)
    executed_sells = context.get("executed_sells", 0)
    stance = _stance_from_context(context)

    parts = []
    parts.append(
        "Regime %s/%s (confidenza %s%%) con esposizione operativa intorno al %s%%. "
        "Breadth a %s%% e volatilita' %s."
        % (regime, detail, conf, exposure_pct, breadth, vol)
    )
    parts.append(
        "Leadership %s e rotazione %s definiscono il bias di settore."
        % (leadership, rotation)
    )
    if focus:
        parts.append("Settori in focus: %s." % ", ".join(focus[:5]))
    if avoid:
        parts.append("Settori da evitare o sottopesare: %s." % ", ".join(avoid[:5]))
    if top_picks:
        parts.append("Top picks attuali: %s." % ", ".join(top_picks[:5]))
    if sells:
        parts.append("Segnali di uscita: %s." % ", ".join(sells[:4]))
    parts.append(
        "Flusso risk di oggi: %s approvati, %s respinti, esecuzioni BUY %s / SELL %s."
        % (approved, rejected, executed_buys, executed_sells)
    )
    parts.append(
        "Stance complessiva %s: prioritizzare disciplina su sizing e stop, "
        "monitorare tenuta di leadership e breadth prima di aumentare esposizione."
        % stance
    )
    return " ".join(parts)


def generate_professional_report(context, allow_fallback=True):
    """
    Genera il report.
    - Prova LLM (con retry se troncato)
    - Soft-close se quasi completo
    - Fallback strutturato se LLM assente/vuoto (se allow_fallback)
    Ritorna (text, source) dove source in {llm, fallback, None}.
    """
    user_prompt = build_user_prompt(context)
    text = None

    if llm_available():
        # tentativo 1
        text = llm_ask(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=700,
            temperature=0.3,
            agent_name=None,
        )
        if text and _looks_truncated(text.strip()):
            print("  professional_report: truncated, retry with more tokens")
            text2 = llm_ask(
                system_prompt=SYSTEM_PROMPT + "\nChiudi SEMPRE con una frase completa.",
                user_prompt=user_prompt,
                max_tokens=900,
                temperature=0.25,
                agent_name=None,
            )
            if text2 and len(text2.strip()) >= len(text.strip()):
                text = text2

        if text and len(text.strip()) >= 80:
            text = _soft_close(text)
            if len(text) >= 80:
                return text, "llm"
            print("  professional_report: still too short after soft-close")
        else:
            print("  professional_report: llm_ask returned empty/short")
    else:
        print("  professional_report: llm_available() = False")

    if allow_fallback:
        fb = build_fallback_report(context)
        print("  professional_report: using structured fallback")
        return fb, "fallback"

    return None, None


async def should_regenerate_report(context):
    """True solo se conviene spendere token."""
    from app.db.mongodb import get_db

    db = get_db()
    doc = await db.market_context.find_one({"_id": "latest"}) or {}
    existing = (doc.get("professional_report") or "").strip()
    if not existing or len(existing) < 80:
        return True, "missing_or_truncated"

    ts_raw = doc.get("professional_report_at")
    if ts_raw:
        try:
            ts = datetime.fromisoformat(str(ts_raw).replace("Z", ""))
            age_h = (datetime.utcnow() - ts).total_seconds() / 3600
            if age_h >= REPORT_MAX_AGE_HOURS:
                return True, "stale_%.1fh" % age_h
        except Exception:
            return True, "bad_timestamp"
    else:
        return True, "no_timestamp"

    meta = doc.get("professional_report_meta") or {}
    old_fp = meta.get("fingerprint")
    new_fp = context_fingerprint(context)
    if old_fp and old_fp != new_fp:
        return True, "context_changed"

    return False, "reuse_existing"


async def save_professional_report(report_text, meta=None):
    from app.db.mongodb import get_db
    from app.agents.shared_brain import brain

    db = get_db()
    payload = {
        "professional_report": report_text,
        "professional_report_at": datetime.utcnow().isoformat(),
        "professional_report_meta": meta or {},
    }

    try:
        market = await brain.get_market()
        market.update(payload)
        await brain.write_market(market)
    except Exception as e:
        print("  professional_report brain write error: %s" % e)

    try:
        await db.market_context.update_one(
            {"_id": "latest"},
            {"$set": payload},
            upsert=True,
        )
    except Exception as e:
        print("  professional_report market_context write error: %s" % e)


async def send_desk_brief_telegram(report_text, source="llm"):
    """Invia il desk brief su Telegram (con split automatico)."""
    try:
        from app.services.telegram_bot import send_telegram

        tag = "LLM" if source == "llm" else "template"
        header = "<b>📋 Desk Brief</b> <i>(%s)</i>\n\n" % tag
        footer = "\n\n<i>%s UTC</i>" % datetime.utcnow().strftime("%Y-%m-%d %H:%M")
        # escape minimo per HTML: il brief e' plain text
        body = (
            (report_text or "")
            .replace("&", "&")
            .replace("<", "<")
            .replace(">", ">")
        )
        msg = header + body + footer
        ok = await send_telegram(msg)
        print("  📱 Desk brief telegram: %s" % ("ok" if ok else "failed"))
        return ok
    except Exception as e:
        print("  desk brief telegram error: %s" % e)
        return False


async def generate_and_save_if_needed(context, force=False, send_telegram=True):
    """Genera solo se serve. Ritorna dict {status, text?, reason, source?}."""
    fp = context_fingerprint(context)

    if not force:
        need, reason = await should_regenerate_report(context)
        if not need:
            print("  Professional report reused (%s)" % reason)
            return {"status": "reused", "reason": reason}
    else:
        reason = "force"

    text, source = generate_professional_report(context, allow_fallback=True)
    if not text:
        return {"status": "skipped", "reason": reason}

    await save_professional_report(text, meta={
        "regime": context.get("regime"),
        "exposure": context.get("exposure_multiplier"),
        "fingerprint": fp,
        "source": source or ("pipeline" if not force else "force"),
    })
    print("  Professional report generated (%s, source=%s)" % (reason, source))

    if send_telegram:
        await send_desk_brief_telegram(text, source=source or "fallback")

    return {"status": "generated", "reason": reason, "text": text, "source": source}


async def build_context_from_brain():
    """Context on-demand da SharedBrain + market_context."""
    from app.db.mongodb import get_db
    from app.agents.shared_brain import brain

    db = get_db()
    market = await brain.get_market() or {}
    candidates = await brain.get_candidates() or {}
    approved = await brain.get_approved() or {}
    executions = await brain.get_executions() or {}
    ctx_doc = await db.market_context.find_one({"_id": "latest"}) or {}

    buy = candidates.get("buy") or []
    top_picks = [
        c["ticker"] for c in buy[:6]
        if isinstance(c, dict) and c.get("ticker")
    ]
    sells = [
        s["ticker"] for s in (candidates.get("sell") or [])[:5]
        if isinstance(s, dict) and s.get("ticker")
    ]
    risk_report = approved.get("risk_report") or {}

    leadership = market.get("leadership")
    if not leadership:
        lead_doc = ctx_doc.get("leadership")
        if isinstance(lead_doc, dict):
            leadership = lead_doc.get("state")
        else:
            leadership = ctx_doc.get("leadership_state")

    return {
        "regime": market.get("regime") or ctx_doc.get("market_regime"),
        "regime_detail": market.get("regime_detail") or ctx_doc.get("regime_detail"),
        "confidence": market.get("confidence") or ctx_doc.get("regime_confidence"),
        "exposure_multiplier": market.get("exposure_multiplier") or ctx_doc.get("exposure_multiplier"),
        "breadth_pct": market.get("breadth_pct") or ctx_doc.get("breadth_pct"),
        "volatility": market.get("volatility") or ctx_doc.get("volatility_regime"),
        "leadership": leadership,
        "rotation": market.get("rotation") or ctx_doc.get("rotation_signal") or ctx_doc.get("rotation_state"),
        "focus_sectors": ctx_doc.get("focus_sectors") or [],
        "avoid_sectors": ctx_doc.get("avoid_sectors") or [],
        "macro_llm": market.get("llm_reasoning") or ctx_doc.get("llm_reasoning"),
        "risk_llm": risk_report.get("llm_reasoning") if isinstance(risk_report, dict) else None,
        "apm_summary": {},
        "top_picks": top_picks,
        "sells": sells,
        "approved_count": len(approved.get("trades") or []),
        "rejected_count": 0,
        "executed_buys": len(executions.get("last_buys") or []),
        "executed_sells": len(executions.get("last_sells") or []),
    }
