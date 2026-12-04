# -*- coding: utf-8 -*-
"""单账号登录：口令用 PBKDF2 加盐存储，会话令牌存 MySQL。"""
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta

import config
import db

ITER = 120_000


def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                             salt.encode("utf-8"), ITER)
    return f"pbkdf2${ITER}${salt}${dk.hex()}"


def verify_password(password, stored):
    try:
        _, it, salt, hexdk = stored.split("$")
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                                 salt.encode("utf-8"), int(it))
        return hmac.compare_digest(dk.hex(), hexdk)
    except (ValueError, AttributeError):
        return False


def ensure_bootstrap_user():
    """首次启动按 .env 建账号。返回 user_id。"""
    row = db.query("SELECT id FROM users WHERE username=%s", (config.APP_USERNAME,), one=True)
    if row:
        return row["id"]
    uid = db.new_id()
    db.execute("INSERT INTO users (id,username,password_hash) VALUES (%s,%s,%s)",
               (uid, config.APP_USERNAME, hash_password(config.APP_PASSWORD)))
    return uid


def login(username, password):
    row = db.query("SELECT * FROM users WHERE username=%s", (username,), one=True)
    if not row or not verify_password(password, row["password_hash"]):
        return None
    token = secrets.token_hex(32)
    exp = datetime.now() + timedelta(days=config.SESSION_DAYS)
    db.execute("INSERT INTO sessions (token,user_id,expires_at) VALUES (%s,%s,%s)",
               (token, row["id"], exp))
    return {"token": token, "username": row["username"], "user_id": row["id"]}


def user_by_token(token):
    if not token:
        return None
    row = db.query(
        "SELECT u.id, u.username FROM sessions s JOIN users u ON u.id=s.user_id "
        "WHERE s.token=%s AND s.expires_at > NOW()", (token,), one=True)
    return row


def logout(token):
    if token:
        db.execute("DELETE FROM sessions WHERE token=%s", (token,))
