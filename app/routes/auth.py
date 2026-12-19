
"""Desk access. Password, then fingerprint. Reads stay open."""
import secrets
from datetime import datetime, timedelta
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

from app.config import settings
from app.db.mongodb import get_db

router = APIRouter(prefix="/api/auth", tags=["auth"])

WRITE_PREFIXES = (
    "/api/settings",
    "/api/data/autotrader",
    "/api/data/refresh",
    "/api/data/backfill",
    "/api/agents",
    "/api/trades",
    "/api/scheduler",
    "/api/telegram",
    "/api/scanner",
    "/api/targets",
)


def auth_required() -> bool:
    return bool(settings.DESK_PASSWORD)


async def issue_token() -> str:
    db = get_db()
    token = secrets.token_urlsafe(32)
    await db.auth_sessions.insert_one({
        "token": token,
        "created_at": datetime.utcnow(),
        "expires_at": datetime.utcnow() + timedelta(days=30),
    })
    return token


async def token_ok(token: str) -> bool:
    if not token:
        return False
    db = get_db()
    doc = await db.auth_sessions.find_one({"token": token, "expires_at": {"$gt": datetime.utcnow()}})
    return bool(doc)


class LoginBody(BaseModel):
    password: str


@router.get("/status")
async def status():
    db = get_db()
    creds = await db.webauthn_credentials.count_documents({})
    return {"required": auth_required(), "fingerprint": creds > 0}


@router.post("/login")
async def login(body: LoginBody):
    if not auth_required():
        return {"ok": True, "token": "open", "required": False}
    if body.password != settings.DESK_PASSWORD:
        raise HTTPException(status_code=401, detail="Password sbagliata")
    return {"ok": True, "token": await issue_token(), "required": True}


@router.post("/webauthn/register-options")
async def register_options(authorization: str = Header(default="")):
    token = authorization.replace("Bearer ", "")
    if auth_required() and not await token_ok(token):
        raise HTTPException(status_code=401, detail="Prima entra con la password")
    challenge = secrets.token_urlsafe(32)
    db = get_db()
    await db.webauthn_challenges.insert_one({"challenge": challenge, "created_at": datetime.utcnow(), "kind": "register"})
    return {
        "challenge": challenge,
        "rp": {"name": "SwingLab", "id": None},
        "user": {"id": "desk", "name": "desk", "displayName": "SwingLab"},
        "pubKeyCredParams": [{"type": "public-key", "alg": -7}],
        "timeout": 60000,
        "authenticatorSelection": {"authenticatorAttachment": "platform", "userVerification": "required"},
    }


@router.post("/webauthn/register")
async def register(body: dict, authorization: str = Header(default="")):
    token = authorization.replace("Bearer ", "")
    if auth_required() and not await token_ok(token):
        raise HTTPException(status_code=401, detail="Prima entra con la password")
    cred_id = (body or {}).get("id")
    if not cred_id:
        raise HTTPException(status_code=400, detail="Credenziale mancante")
    db = get_db()
    await db.webauthn_credentials.update_one(
        {"_id": "desk"},
        {"$set": {"credential_id": cred_id, "created_at": datetime.utcnow()}},
        upsert=True,
    )
    return {"ok": True}


@router.post("/webauthn/login-options")
async def login_options():
    challenge = secrets.token_urlsafe(32)
    db = get_db()
    cred = await db.webauthn_credentials.find_one({"_id": "desk"}) or {}
    await db.webauthn_challenges.insert_one({"challenge": challenge, "created_at": datetime.utcnow(), "kind": "login"})
    return {"challenge": challenge, "allowCredentials": [{"type": "public-key", "id": cred.get("credential_id")}]}


@router.post("/webauthn/login")
async def webauthn_login(body: dict):
    cred_id = (body or {}).get("id")
    db = get_db()
    cred = await db.webauthn_credentials.find_one({"_id": "desk"}) or {}
    if not cred_id or cred_id != cred.get("credential_id"):
        raise HTTPException(status_code=401, detail="Impronta non riconosciuta")
    return {"ok": True, "token": await issue_token()}
