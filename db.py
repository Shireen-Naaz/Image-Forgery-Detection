"""Stores every classification so users can review history.

MySQL is used when MYSQL_HOST is set (as in the project report). Otherwise the
app falls back to a local SQLite file so it still runs with zero setup.

    MYSQL_HOST=localhost MYSQL_USER=root MYSQL_PASSWORD=... MYSQL_DB=forgery_db
"""
import os
import sqlite3
from contextlib import contextmanager

BASE = os.path.dirname(os.path.abspath(__file__))
SQLITE_PATH = os.path.join(BASE, "history.db")
USE_MYSQL = bool(os.environ.get("MYSQL_HOST"))
PH = "%s" if USE_MYSQL else "?"


@contextmanager
def _conn():
    if USE_MYSQL:
        import pymysql
        con = pymysql.connect(
            host=os.environ["MYSQL_HOST"],
            user=os.environ.get("MYSQL_USER", "root"),
            password=os.environ.get("MYSQL_PASSWORD", ""),
            database=os.environ.get("MYSQL_DB", "forgery_db"),
            cursorclass=pymysql.cursors.DictCursor,
        )
    else:
        con = sqlite3.connect(SQLITE_PATH)
        con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    auto = "INT AUTO_INCREMENT PRIMARY KEY" if USE_MYSQL else "INTEGER PRIMARY KEY AUTOINCREMENT"
    with _conn() as con:
        cur = con.cursor()
        cur.execute(
            f"""CREATE TABLE IF NOT EXISTS predictions (
                id {auto},
                filename VARCHAR(255) NOT NULL,
                label VARCHAR(40) NOT NULL,
                confidence FLOAT NOT NULL,
                face_found TINYINT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )"""
        )


def add_prediction(filename, label, confidence, face_found):
    with _conn() as con:
        con.cursor().execute(
            f"INSERT INTO predictions (filename, label, confidence, face_found) VALUES ({PH},{PH},{PH},{PH})",
            (filename[:255], label, float(confidence), int(face_found)),
        )


def recent(limit=20):
    with _conn() as con:
        cur = con.cursor()
        cur.execute(f"SELECT id, filename, label, confidence, face_found, created_at FROM predictions ORDER BY id DESC LIMIT {int(limit)}")
        rows = [dict(r) for r in cur.fetchall()]
    for r in rows:
        r["created_at"] = str(r["created_at"])
    return rows


def clear():
    with _conn() as con:
        con.cursor().execute("DELETE FROM predictions")
