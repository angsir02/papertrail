# -*- coding: utf-8 -*-
"""MySQL 访问层：连接、建库建表、常用查询封装。"""
import uuid
import contextlib
import pymysql
from pymysql.cursors import DictCursor

import config


def connect(with_db=True, autocommit=True):
    kw = dict(
        host=config.DB["host"], port=config.DB["port"],
        user=config.DB["user"], password=config.DB["password"],
        charset="utf8mb4", autocommit=autocommit, cursorclass=DictCursor,
    )
    if with_db:
        kw["database"] = config.DB["database"]
    return pymysql.connect(**kw)


@contextlib.contextmanager
def get_conn(autocommit=True):
    conn = connect(autocommit=autocommit)
    try:
        yield conn
    finally:
        conn.close()


@contextlib.contextmanager
def tx():
    """事务：异常回滚。"""
    conn = connect(autocommit=False)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(sql_path=None):
    """执行 schema.sql（幂等）。"""
    from pathlib import Path
    path = Path(sql_path) if sql_path else config.ROOT / "schema.sql"
    raw = path.read_text(encoding="utf-8")
    stmts = []
    buf = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("--"):
            continue
        buf.append(line)
        if s.endswith(";"):
            stmts.append("\n".join(buf).rstrip(";"))
            buf = []
    conn = connect(with_db=False)
    try:
        with conn.cursor() as cur:
            for st in stmts:
                cur.execute(st)
        conn.commit()
    finally:
        conn.close()
    return len(stmts)


# ---------------- 查询助手 ----------------
def query(sql, params=None, one=False):
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, params or ())
        rows = cur.fetchall()
    if one:
        return rows[0] if rows else None
    return rows


def execute(sql, params=None):
    with get_conn() as conn, conn.cursor() as cur:
        n = cur.execute(sql, params or ())
    return n


def executemany(sql, seq):
    if not seq:
        return 0
    with get_conn(autocommit=False) as conn:
        try:
            with conn.cursor() as cur:
                n = cur.executemany(sql, seq)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    return n


def new_id():
    return str(uuid.uuid4())
