"""Clariq AI - Smart School & Organization Management.
Streamlit + Groq application with SQLite persistence, safe migrations,
human-in-the-loop verification, Class/Student Marksheets, and Organization documents.
"""
import base64
import hashlib
import hmac
import html
import io
import json
import os
import re
import secrets
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from groq import Groq
from PIL import Image, ImageOps

APP_NAME = "Clariq AI"
TAGLINE = "Smart School & Organization Management"
VERIFY = "[VERIFY]"
DB_PATH = Path(os.environ.get("CLARIQ_DB_PATH", "clariq_ai.db"))
BACKUP_DIR = Path(os.environ.get("CLARIQ_BACKUP_DIR", "backups"))

SCHOOL_TYPES = {
    "datesheet": "Examination Datesheet",
    "notice": "General Notice",
    "homework": "Homework Card",
    "marksheet": "Student Marksheet",
}
ORG_TYPES = {
    "billing": "Billing",
    "invoice": "Invoice",
    "receipt": "Payment Receipt",
    "notice": "Official Notice",
    "quotation": "Quotation",
    "purchase_order": "Purchase Order",
}
DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

DEFAULT_GRADING = {
    "passing_pct": 50.0,
    "bounds": [
        (90.0, "A+"),
        (80.0, "A"),
        (70.0, "B"),
        (60.0, "C"),
        (50.0, "D"),
    ],
}

WEEKDAY_MAP = {
    "mon": 0, "monday": 0,
    "tue": 1, "tues": 1, "tuesday": 1,
    "wed": 2, "weds": 2, "wednesday": 2,
    "thu": 3, "thur": 3, "thurs": 3, "thursday": 3,
    "fri": 4, "friday": 4,
    "sat": 5, "saturday": 5,
    "sun": 6, "sunday": 6,
}


def secret(name, default=""):
    try:
        val = st.secrets[name]
        return "" if val is None else val
    except Exception:
        return os.environ.get(name, default)


def is_local_trusted_mode():
    mode = str(secret("CLARIQ_AUTH_MODE", "local")).strip().lower()
    return mode in ("local", "trusted_local", "dev")


# ---------------------------------------------------------------- Groq (AI)
NOTICE_PROMPT = """You write official school notices for Pakistani schools. Input may be English, Urdu or Roman Urdu.
Keep every fact exactly (dates, times, classes, names). NEVER invent dates, times, venues, fees or rules.
If essential information is missing, set needs_clarification=true and list short questions.
Urdu must be correct Urdu script with the same facts and numbers as the English.
Return ONLY JSON: {"needs_clarification": false, "questions": [], "title": "", "english": "", "urdu": ""}"""

HOMEWORK_PROMPT = """Rewrite school homework instructions clearly for students and parents. Input may be English, Urdu or Roman Urdu.
Improve grammar only. NEVER add pages, exercises or dates that are not in the input.
Return ONLY JSON: {"needs_clarification": false, "questions": [], "english": "", "urdu": ""}"""

EXTRACT_PROMPT = """Read this photo of a school examination datesheet and copy it exactly as printed.
Rules: copy subject names exactly; never guess; if a value is unreadable or uncertain write "[VERIFY]".
Prefer ISO dates YYYY-MM-DD when clearly readable, otherwise keep the exact printed date.
Return ONLY JSON: {"readable": true, "problem": "", "class_name": "", "section": "", "exam_title": "",
"rows": [{"subject": "", "date": "", "start": "", "end": ""}], "notes": ""}"""

MARKSHEET_PROMPT = """Read this photo of a student marksheet or class result sheet and extract every student row accurately.
Rules: never guess; if unreadable write "[VERIFY]".
Return ONLY JSON: {"readable": true, "problem": "", "class_name": "", "section": "", "subject": "", "exam_title": "",
"students": [{"student_name": "", "total_marks": "100", "obtained_marks": "0"}], "notes": ""}"""

ORG_EXTRACT_PROMPT = """Read this photo of an organization document ({doc_type}) and extract fields accurately.
Rules: never guess; if unreadable write "[VERIFY]".
Return ONLY JSON: {{"readable": true, "problem": "", "org_name": "", "doc_number": "", "party_name": "",
"doc_date": "", "due_date": "", "validity_date": "", "payment_method": "", "payment_status": "",
"title": "", "items": [{{"description": "", "qty": "1", "unit_price": "0"}}], "tax_pct": "0",
"signature": "", "notes": ""}}"""


def _extract_json_object(text):
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?\s*|```", "", text, flags=re.I).strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            try:
                data, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                continue
    return None


def ask_groq(messages, model, json_mode=True, max_tokens=4096):
    import time
    key = str(secret("GROQ_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it in Streamlit Secrets (gsk_...).")
    last_err = ""
    for attempt in range(3):
        try:
            extra = {"response_format": {"type": "json_object"}} if json_mode else {}
            reply = Groq(api_key=key, timeout=60).chat.completions.create(
                model=model, messages=messages, temperature=0.1, max_tokens=max_tokens, **extra
            )
            text = reply.choices[0].message.content or ""
            data = _extract_json_object(text)
            if isinstance(data, dict):
                return data
            last_err = "The AI answer could not be read. Please try again."
        except Exception as e:
            m = f"{type(e).__name__} {e}".lower()
            if "401" in m or "api key" in m or "invalid_api_key" in m or "authentication" in m:
                raise RuntimeError("Groq rejected the API key. Check GROQ_API_KEY (gsk_...) in Secrets.")
            if "429" in m or "rate" in m or "ratelimit" in m or "tokens per min" in m:
                last_err = "Groq rate/token limit reached. Wait 1-2 minutes or upload a smaller/cropped image."
                if attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise RuntimeError(last_err)
            if "connection" in m or "timeout" in m:
                last_err = "Could not reach Groq. Check the internet and try again."
                if attempt < 2:
                    time.sleep(1.5)
                    continue
                raise RuntimeError(last_err)
            raise RuntimeError(f"AI error ({type(e).__name__}): {str(e)[:180]}")
    raise RuntimeError(last_err or "The AI answer could not be read. Please try again.")


def prepare_image(data, max_side=1280, quality=76):
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise ValueError("This file is not a valid image.")
    if min(img.size) < 200:
        raise ValueError("Photo resolution is too low. Please upload a clearer photo.")
    img.thumbnail((max_side, max_side))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=quality)
    return out.getvalue()


def test_groq_connection():
    key = str(secret("GROQ_API_KEY", "")).strip()
    if not key:
        return "MISSING_KEY", "GROQ_API_KEY is missing from Streamlit Secrets."
    if not key.startswith("gsk_"):
        return "FORMAT_WARN", "Warning: Groq API keys normally start with 'gsk_'. Verify GROQ_API_KEY in Secrets."
    model = text_model()
    try:
        client = Groq(api_key=key, timeout=25)
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with OK only."}],
            temperature=0.2,
            max_tokens=8,
        )
        return "CONNECTED", f"Groq connection successful. Model access confirmed: {model}"
    except Exception as err:
        message = str(err).lower()
        if "401" in message or "unauthorized" in message or "authentication" in message or "invalid_api_key" in message:
            return "AUTH_ERROR", "Groq did not accept this API key."
        if "403" in message or "permission" in message or "forbidden" in message:
            return "PERMISSION_ERROR", f"Key was recognized, but Groq denied access to model '{model}'."
        if "429" in message or "rate_limit" in message:
            return "RATE_LIMIT", "Groq rate limit reached."
        if "404" in message or "model_not_found" in message:
            return "MODEL_ERROR", f"Groq could not find model '{model}'."
        return "OTHER_ERROR", f"Connection test failed ({type(err).__name__})."


def text_model():
    return str(secret("GROQ_TEXT_MODEL", "qwen/qwen3.8-27b")).strip() or "qwen/qwen3.8-27b"


def vision_model():
    return str(secret("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")).strip() or "qwen/qwen3.8-27b"


# ---------------------------------------------------------------- Database & Safe Migrations
def _hash_password(password, salt=None):
    salt = salt or os.urandom(16).hex()
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return f"{salt}${digest}"


def _verify_password(password, stored):
    if not stored or "$" not in stored:
        return False
    salt, digest = stored.split("$", 1)
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return hmac.compare_digest(candidate, digest)


def backup_database(db_path=DB_PATH, reason="migration"):
    p = Path(db_path)
    if not p.exists():
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = BACKUP_DIR / f"{p.stem}_{reason}_{ts}{p.suffix}"
    shutil.copy2(p, dest)
    return dest


def get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    if DB_PATH.exists():
        backup_database(DB_PATH, "pre_init")
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS schools (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                address TEXT DEFAULT '',
                phone TEXT DEFAULT '',
                color TEXT DEFAULT '#1D4ED8',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS organizations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                address TEXT DEFAULT '',
                phone TEXT DEFAULT '',
                color TEXT DEFAULT '#1E40AF',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                role TEXT NOT NULL DEFAULT 'admin',
                password_hash TEXT DEFAULT '',
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                username TEXT NOT NULL,
                role TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                title TEXT DEFAULT '',
                entity_name TEXT DEFAULT '',
                payload_json TEXT NOT NULL,
                approved INTEGER NOT NULL DEFAULT 0,
                approved_at TEXT DEFAULT '',
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS activities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                category TEXT DEFAULT 'system',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)
        cur.execute("PRAGMA table_info(users)")
        user_cols = {r["name"] for r in cur.fetchall()}
        if "is_active" not in user_cols:
            cur.execute("ALTER TABLE users ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1")

        cur.execute("INSERT OR IGNORE INTO settings(key, value) VALUES (?, ?)",
                    ("grading_config", json.dumps(DEFAULT_GRADING)))
        cur.execute("INSERT OR IGNORE INTO settings(key, value) VALUES (?, ?)",
                    ("ai_stats", json.dumps({"extractions": 0, "generations": 0, "errors": 0})))

        cur.execute("SELECT COUNT(*) AS c FROM schools")
        if cur.fetchone()["c"] == 0:
            default_school = str(secret("SCHOOL_NAME", "Clariq Academy")).strip() or "Clariq Academy"
            cur.execute("INSERT INTO schools(name, address, phone, color, created_at) VALUES (?, ?, ?, ?, ?)",
                        (default_school, str(secret("SCHOOL_ADDRESS", "")), str(secret("SCHOOL_PHONE", "")),
                         "#1D4ED8", datetime.now().isoformat(timespec="seconds")))
        cur.execute("SELECT COUNT(*) AS c FROM organizations")
        if cur.fetchone()["c"] == 0:
            cur.execute("INSERT INTO organizations(name, address, phone, color, created_at) VALUES (?, ?, ?, ?, ?)",
                        ("Clariq Enterprises", "", "", "#1E40AF", datetime.now().isoformat(timespec="seconds")))
        cur.execute("SELECT COUNT(*) AS c FROM users")
        if cur.fetchone()["c"] == 0 and is_local_trusted_mode():
            cur.execute(
                "INSERT OR IGNORE INTO users(username, role, password_hash, is_active, created_at) VALUES (?, ?, ?, 1, ?)",
                ("admin", "admin", "", datetime.now().isoformat(timespec="seconds")),
            )
        conn.commit()
    finally:
        conn.close()


def log_activity(actor, action, category="system"):
    conn = get_conn()
    try:
        conn.execute(
            "INSERT INTO activities(actor, action, category, created_at) VALUES (?, ?, ?, ?)",
            (actor, action, category, datetime.now().strftime("%Y-%m-%d %H:%M")),
        )
        conn.commit()
    finally:
        conn.close()


def increment_ai_stat(field):
    conn = get_conn()
    try:
        row = conn.execute("SELECT value FROM settings WHERE key='ai_stats'").fetchone()
        stats = json.loads(row["value"]) if row else {"extractions": 0, "generations": 0, "errors": 0}
        stats[field] = int(stats.get(field, 0)) + 1
        conn.execute("INSERT OR REPLACE INTO settings(key, value) VALUES ('ai_stats', ?)", (json.dumps(stats),))
        conn.commit()
    finally:
        conn.close()


def get_grading_config():
    conn = get_conn()
    try:
        row = conn.execute("SELECT value FROM settings WHERE key='grading_config'").fetchone()
        if not row:
            return DEFAULT_GRADING
        data = json.loads(row["value"])
        bounds = [(float(b[0]), str(b[1])) for b in data.get("bounds", DEFAULT_GRADING["bounds"])]
        bounds.sort(key=lambda x: x[0], reverse=True)
        return {"passing_pct": float(data.get("passing_pct", 50.0)), "bounds": bounds}
    finally:
        conn.close()


def save_grading_config(passing_pct, bounds):
    conn = get_conn()
    try:
        payload = {"passing_pct": float(passing_pct), "bounds": [[float(s), str(g)] for s, g in bounds]}
        conn.execute("INSERT OR REPLACE INTO settings(key, value) VALUES ('grading_config', ?)", (json.dumps(payload),))
        conn.commit()
    finally:
        conn.close()


def save_document_to_db(doc, db_id=None):
    conn = get_conn()
    try:
        serial = dict(doc)
        serial["photo_b64"] = base64.b64encode(doc["photo"]).decode() if doc.get("photo") else ""
        serial.pop("photo", None)
        payload = json.dumps(serial, ensure_ascii=False)
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        entity = doc.get("cls") or doc.get("org_name") or doc.get("student_name") or ""
        if db_id:
            conn.execute(
                """UPDATE documents SET category=?, doc_type=?, title=?, entity_name=?, payload_json=?,
                   approved=?, approved_at=?, updated_at=? WHERE id=?""",
                (doc["category"], doc["doc_type"], doc.get("title", ""), entity, payload,
                 1 if doc.get("approved") else 0, doc.get("approved_at", ""), now, db_id),
            )
            new_id = db_id
        else:
            cur = conn.execute(
                """INSERT INTO documents(category, doc_type, title, entity_name, payload_json,
                   approved, approved_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (doc["category"], doc["doc_type"], doc.get("title", ""), entity, payload,
                 1 if doc.get("approved") else 0, doc.get("approved_at", ""), now),
            )
            new_id = cur.lastrowid
        conn.commit()
        return new_id
    finally:
        conn.close()


def load_document_from_db(db_id):
    conn = get_conn()
    try:
        row = conn.execute("SELECT * FROM documents WHERE id=?", (db_id,)).fetchone()
        if not row:
            return None
        payload = json.loads(row["payload_json"])
        photo_b64 = payload.pop("photo_b64", "")
        payload["photo"] = base64.b64decode(photo_b64) if photo_b64 else None
        payload["db_id"] = row["id"]
        payload["approved"] = bool(row["approved"])
        payload["approved_at"] = row["approved_at"] or ""
        return payload
    finally:
        conn.close()


# ---------------------------------------------------------------- Date, Time & Grading Logic
def parse_date_with_weekday(s):
    if s is None:
        return None, None, None
    text = str(s).strip()
    if not text:
        return None, None, None
    weekday_expected = None
    m = re.match(r"^([A-Za-z]{3,9}),\s*(.+)$", text)
    if m:
        wk = m.group(1).strip().lower()
        if wk in WEEKDAY_MAP:
            weekday_expected = WEEKDAY_MAP[wk]
            text = m.group(2).strip()
    formats = ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y")
    parsed = None
    for f in formats:
        try:
            parsed = datetime.strptime(text, f).date()
            break
        except ValueError:
            continue
    if not parsed:
        return None, weekday_expected, "Invalid calendar date"
    if weekday_expected is not None and parsed.weekday() != weekday_expected:
        actual_name = parsed.strftime("%A")
        return parsed, weekday_expected, f"Weekday mismatch (calendar says {actual_name})"
    return parsed, weekday_expected, None


def parse_date(s):
    d, _, err = parse_date_with_weekday(s)
    return d if (d and not err) else None


def parse_time(s):
    if s is None:
        return None
    text = str(s).strip().upper()
    if not text:
        return None
    for f in ("%H:%M", "%I:%M %p", "%I:%M%p", "%I %p", "%I%p"):
        try:
            return datetime.strptime(text, f).time()
        except ValueError:
            pass
    return None


def compute_marksheet_metrics(obtained, total, config=None):
    cfg = config or get_grading_config()
    total_f = float(total)
    obtained_f = float(obtained)
    if total_f <= 0:
        raise ValueError("Total marks must be greater than zero.")
    if obtained_f < 0 or obtained_f > total_f:
        raise ValueError("Obtained marks must be between 0 and total marks.")
    pct = round((obtained_f / total_f) * 100.0, 2)
    passed = pct >= float(cfg.get("passing_pct", 50.0))
    grade = "Fail" if not passed else "D"
    for min_pct, label in sorted(cfg.get("bounds", DEFAULT_GRADING["bounds"]), key=lambda x: x[0], reverse=True):
        if pct >= float(min_pct):
            grade = label
            break
    if not passed:
        grade = "Fail"
    return {"percentage": pct, "passed": passed, "status": "Pass" if passed else "Fail", "grade": grade}


def evaluate_marksheet_rows(students, config=None):
    cfg = config or get_grading_config()
    evaluated = []
    errors = []
    for idx, r in enumerate(students or [], 1):
        name = str((r or {}).get("student_name", "")).strip()
        raw_tot = str((r or {}).get("total_marks", "")).strip()
        raw_obt = str((r or {}).get("obtained_marks", "")).strip()
        if not name and not raw_tot and not raw_obt:
            continue
        if not name:
            errors.append(f"Row {idx}: student name is required.")
            continue
        try:
            tot = float(raw_tot)
            obt = float(raw_obt)
            m = compute_marksheet_metrics(obt, tot, cfg)
            evaluated.append({
                "student_name": name,
                "total_marks": tot,
                "obtained_marks": obt,
                "percentage": m["percentage"],
                "grade": m["grade"],
                "status": m["status"],
            })
        except Exception as exc:
            errors.append(f"Row {idx} ({name}): {exc}")
    if not evaluated:
        errors.append("At least one valid student marksheet row is required.")
    pcts = [x["percentage"] for x in evaluated]
    stats = {
        "count": len(evaluated),
        "passed": sum(1 for x in evaluated if x["status"] == "Pass"),
        "failed": sum(1 for x in evaluated if x["status"] == "Fail"),
        "average": round(sum(pcts) / len(pcts), 2) if pcts else 0.0,
        "highest": max(pcts) if pcts else 0.0,
        "lowest": min(pcts) if pcts else 0.0,
    }
    return evaluated, stats, errors



_ROMAN_URDU_MAP = {
    "chutian": "holidays", "chutti": "holiday", "chuttian": "holidays",
    "band": "closed", "bandh": "closed", "snowfall": "snowfall",
    "barish": "rain", "kal": "tomorrow", "aj": "today", "aaj": "today",
    "waja": "due to", "wajah": "due to", "se": "from", "sa": "from",
    "tak": "until", "ke": "of", "ki": "of", "ko": "to", "aur": "and",
    "school": "school", "skool": "school", "exam": "examination",
    "exams": "examinations", "fee": "fee", "fees": "fees",
    "meeting": "meeting", "parents": "parents", "walidain": "parents",
    "uniform": "uniform", "timing": "timing", "timings": "timings",
    "shuru": "start", "khatam": "end", "la": "from", "kr": "to",
}

def _looks_roman_urdu(text):
    tokens = set(re.findall(r"[a-z]+", str(text or "").lower()))
    return bool(tokens & {"ke", "ki", "ka", "se", "sa", "tak", "waja", "wajah", "chutian", "chutti", "aur", "hai", "hain", "ko", "la", "kr"})

def _fallback_bilingual_notice(raw, title="General Notice"):
    src = str(raw or "").strip()
    if not src:
        return title, "", ""
    # Clean Roman Urdu tokens into formal English notice
    words = src.split()
    eng_words = []
    for w in words:
        key = re.sub(r"[^a-zA-Z]", "", w).lower()
        eng_words.append(_ROMAN_URDU_MAP.get(key, w))
    eng = " ".join(eng_words)
    # Build natural English sentence if snowfall/holidays pattern matches
    m = re.search(r"snowfall.*?(\d+\s*[a-zA-Z]+).*?(\d+\s*[a-zA-Z]+)", src, flags=re.I)
    if m:
        d1, d2 = m.group(1).strip(), m.group(2).strip()
        eng = f"Due to snowfall, the school will remain closed for holidays from {d1} to {d2}."
        urdu = f"برفباری کے باعث اسکول {d1} سے {d2} تک تعطیلات کے لیے بند رہے گا۔"
        return "Holiday Notice — Snowfall", eng, urdu
    # Generic Urdu fallback using transliteration/summary of numbers & dates
    nums = re.findall(r"\d+\s*[A-Za-z]*", src)
    num_note = (" (" + ", ".join(nums) + ")") if nums else ""
    if _looks_roman_urdu(src):
        urdu = f"اطلاع نامہ: {src}{num_note}"
        eng = f"Notice: {eng[0].upper() + eng[1:] if eng else src}"
    else:
        urdu = f"اطلاع نامہ: {src}"
        eng = src
    return title, eng, urdu


def numbers(text):
    return set(re.findall(r"\d+", str(text).translate(DIGITS)))


def check(doc):
    out = []
    category = doc.get("category", "school")
    kind = doc.get("doc_type", "notice")
    missing = []

    if category == "school":
        rows = doc.get("rows") or []
        english = str(doc.get("english", ""))
        urdu = str(doc.get("urdu", ""))
        if kind in ("datesheet", "homework") and not str(doc.get("cls", "")).strip():
            missing.append("class")
        if kind == "notice" and not str(doc.get("title", "")).strip():
            missing.append("title")
        if kind == "homework" and not str(doc.get("subject", "")).strip():
            missing.append("subject")
        if kind == "marksheet":
            evaluated, stats, m_errors = evaluate_marksheet_rows(doc.get("students") or [])
            if m_errors:
                out.append(("error", "Marksheet errors: " + "; ".join(m_errors[:5])))
            else:
                out.append((
                    "ok",
                    f"Marksheet valid: {stats['count']} student(s) | Avg {stats['average']}% | "
                    f"Pass {stats['passed']} / Fail {stats['failed']} | High {stats['highest']}% / Low {stats['lowest']}%"
                ))
        elif kind == "homework" and not english.strip() and not urdu.strip():
            missing.append("homework instructions")
        elif kind == "notice" and not english.strip() and not urdu.strip():
            missing.append("notice text (English or Urdu)")
        if kind == "datesheet" and not rows:
            missing.append("exam rows")
        out.append(("error", "Missing: " + ", ".join(missing)) if missing else ("ok", "All required fields are filled."))

        if kind == "datesheet" and rows:
            gaps, bad, slots = [], [], []
            for i, r in enumerate(rows, 1):
                r = r or {}
                for k in ("subject", "date", "start", "end"):
                    if not str(r.get(k, "")).strip():
                        gaps.append(f"row {i} {k}")
                raw_date = str(r.get("date", "")).strip()
                raw_start = str(r.get("start", "")).strip()
                raw_end = str(r.get("end", "")).strip()
                d, _, d_err = parse_date_with_weekday(raw_date)
                s, e_time = parse_time(raw_start), parse_time(raw_end)
                if VERIFY.lower() not in raw_date.lower() and raw_date and d_err:
                    bad.append(f"row {i} date: {d_err} (use YYYY-MM-DD or Monday, 11 January 2027)")
                for k, raw_v, parsed_v in (("start", raw_start, s), ("end", raw_end, e_time)):
                    if VERIFY.lower() not in raw_v.lower() and raw_v and not parsed_v:
                        bad.append(f"row {i} {k} time (use HH:MM or 9:00 AM)")
                if s and e_time and e_time <= s:
                    bad.append(f"row {i}: end time is not after start time")
                if d and not d_err and s and e_time and s < e_time:
                    slots.append((i, d, s, e_time))
            out.append(("error", "Missing: " + ", ".join(gaps)) if gaps else ("ok", "Every row has subject, date and times."))
            out.append(("error", "Invalid: " + "; ".join(bad)) if bad else ("ok", "Dates, weekdays, and times are valid."))
            clash = [f"rows {a[0]} and {b[0]}" for n, a in enumerate(slots) for b in slots[n + 1:]
                     if a[1] == b[1] and a[2] < b[3] and b[2] < a[3]]
            out.append(("error", "Overlapping exams: " + "; ".join(clash)) if clash else ("ok", "No overlapping exams."))

        texts = [doc.get("title", ""), doc.get("cls", ""), doc.get("subject", ""), english, urdu] + \
                [v for r in rows for v in (r or {}).values()] + \
                [v for s_row in (doc.get("students") or []) for v in (s_row or {}).values()]
        out.append(("error", "Unresolved [VERIFY] fields. Correct them against the original, then save.")
                   if any(VERIFY.lower() in str(t).lower() for t in texts) else ("ok", "No unresolved [VERIFY] fields."))
        if kind == "notice" and english.strip() and not urdu.strip():
            out.append(("warn", "No Urdu text yet; notice will be English-only unless Urdu is added."))
        if kind == "notice" and urdu.strip() and not english.strip():
            out.append(("warn", "No English text yet; notice will be Urdu-only unless English is added."))
        if english.strip() and urdu.strip():
            gone = sorted(numbers(english) - numbers(urdu))
            out.append(("warn", "Numbers missing in Urdu: " + ", ".join(gone)) if gone else ("ok", "English and Urdu numbers match."))
    else:
        if not str(doc.get("org_name", "")).strip():
            missing.append("organization name")
        if not str(doc.get("doc_number", "")).strip():
            missing.append("document number")
        if kind == "notice":
            if not str(doc.get("title", "")).strip():
                missing.append("notice title")
            if not str(doc.get("english", "")).strip():
                missing.append("notice content")
        else:
            if not str(doc.get("party_name", "")).strip():
                missing.append("customer/supplier name")
            items = doc.get("items") or []
            if not items:
                missing.append("line items")
            for idx, it in enumerate(items, 1):
                try:
                    q = float(it.get("qty", 0) or 0)
                    p = float(it.get("unit_price", 0) or 0)
                    if q <= 0 or p < 0:
                        out.append(("error", f"Item {idx}: invalid quantity or unit price."))
                except Exception:
                    out.append(("error", f"Item {idx}: quantity/price must be numeric."))
        out.append(("error", "Missing: " + ", ".join(missing)) if missing else ("ok", "All required organization fields are filled."))
        texts = [doc.get("org_name", ""), doc.get("doc_number", ""), doc.get("party_name", ""), doc.get("title", ""), doc.get("english", "")] + \
                [v for it in (doc.get("items") or []) for v in (it or {}).values()]
        out.append(("error", "Unresolved [VERIFY] fields.")
                   if any(VERIFY.lower() in str(t).lower() for t in texts) else ("ok", "No unresolved [VERIFY] fields."))
    return out


def status(doc):
    if doc.get("approved"):
        return "Approved"
    return "Needs Verification" if any(l == "error" for l, _ in check(doc)) else "Ready for Approval"


# ---------------------------------------------------------------- Document HTML / PDF Export
def e(t):
    return html.escape(str(t or "")).replace("\n", "<br>")


def nice_date(s):
    d, _, err = parse_date_with_weekday(s)
    if d and not err:
        return d.strftime("%a, %d %b %Y")
    return e(s)


def nice_time(s):
    t = parse_time(s)
    return t.strftime("%I:%M %p").lstrip("0") if t else e(s)


def org_totals(doc):
    subtotal = 0.0
    for it in doc.get("items") or []:
        try:
            subtotal += float(it.get("qty", 0) or 0) * float(it.get("unit_price", 0) or 0)
        except Exception:
            pass
    try:
        tax_pct = float(doc.get("tax_pct", 0) or 0)
    except Exception:
        tax_pct = 0.0
    tax_amt = round(subtotal * (tax_pct / 100.0), 2)
    return round(subtotal, 2), tax_amt, round(subtotal + tax_amt, 2)


def build_html(doc, brand, printable=False):
    c = brand.get("color") or "#1D4ED8"
    mime = brand.get("logo_mime") or "image/png"
    logo = (f"<img src='data:{html.escape(mime)};base64,{base64.b64encode(brand['logo']).decode()}' style='height:56px'>"
            if brand.get("logo") else "")
    category = doc.get("category", "school")
    kind = doc.get("doc_type", "notice")

    if category == "school":
        cls = f"{doc.get('cls', '')} {doc.get('section', '')}".strip()
        if kind == "datesheet":
            rows_html = "".join(
                f"<tr><td>{i}</td><td style='text-align:left'>{e(r.get('subject', ''))}</td><td>{nice_date(r.get('date', ''))}</td>"
                f"<td>{nice_time(r.get('start', ''))}</td><td>{nice_time(r.get('end', ''))}</td></tr>"
                for i, r in enumerate(doc.get("rows") or [], 1)
            )
            body = (f"<h2>{e(doc.get('title', ''))}</h2><p>Class / جماعت: <b>{e(cls)}</b></p>"
                    f"<table><tr><th>#</th><th>Subject</th><th>Date</th><th>Start</th><th>End</th></tr>{rows_html}</table>")
        elif kind == "marksheet":
            evaluated, stats, _ = evaluate_marksheet_rows(doc.get("students") or [])
            rows_html = "".join(
                f"<tr><td>{i}</td><td style='text-align:left'>{e(r['student_name'])}</td><td>{r['total_marks']}</td>"
                f"<td>{r['obtained_marks']}</td><td>{r['percentage']}%</td><td><b>{r['grade']}</b></td><td><b>{r['status']}</b></td></tr>"
                for i, r in enumerate(evaluated, 1)
            )
            summary = (f"<p>Class: <b>{e(cls)}</b> | Subject: <b>{e(doc.get('subject', ''))}</b> | "
                       f"Students: <b>{stats['count']}</b> | Pass: <b>{stats['passed']}</b> | Fail: <b>{stats['failed']}</b> | "
                       f"Average: <b>{stats['average']}%</b> | High: <b>{stats['highest']}%</b> | Low: <b>{stats['lowest']}%</b></p>")
            body = (f"<h2>Student Marksheet Report</h2>{summary}"
                    f"<table><tr><th>#</th><th>Student</th><th>Total</th><th>Obtained</th><th>%</th><th>Grade</th><th>Result</th></tr>{rows_html}</table>")
        elif kind == "homework":
            due = f"<p>Submission Due: <b>{nice_date(doc.get('due', ''))}</b></p>" if doc.get("due") else ""
            body = f"<h2>Homework Card</h2><p>Class: <b>{e(cls)}</b> | Subject: <b>{e(doc.get('subject', ''))}</b></p>{due}"
        else:
            body = f"<h2>{e(doc.get('title', ''))}</h2>"
        if str(doc.get("english", "")).strip():
            body += f"<div class='box'>{e(doc['english'])}</div>"
        if str(doc.get("urdu", "")).strip():
            body += f"<div class='box ur' dir='rtl' lang='ur'>{e(doc['urdu'])}</div>"
    else:
        sub, tax, grand = org_totals(doc)
        type_label = ORG_TYPES.get(kind, kind.title())
        meta = (f"<p><b>{e(type_label)} #{e(doc.get('doc_number', ''))}</b> | Date: {e(doc.get('doc_date', ''))} "
                f"| Party: {e(doc.get('party_name', ''))} | Status: {e(doc.get('payment_status', ''))}</p>")
        if kind == "notice":
            body = f"<h2>{e(doc.get('title', type_label))}</h2>{meta}<div class='box'>{e(doc.get('english', ''))}</div>"
            if doc.get("signature"):
                body += f"<p>Authorized Signature: <b>{e(doc.get('signature'))}</b></p>"
        else:
            rows_html = "".join(
                f"<tr><td style='text-align:left'>{e(it.get('description', ''))}</td><td>{e(it.get('qty', ''))}</td>"
                f"<td>{e(it.get('unit_price', ''))}</td></tr>"
                for it in (doc.get("items") or [])
            )
            body = (f"<h2>{e(type_label)}</h2>{meta}"
                    f"<table><tr><th>Description</th><th>Qty</th><th>Unit Price</th></tr>{rows_html}</table>"
                    f"<p style='text-align:right'>Subtotal: <b>{sub}</b> | Tax ({e(doc.get('tax_pct', '0'))}%): <b>{tax}</b> | Grand Total: <b>{grand}</b></p>")
            if str(doc.get("english", "")).strip():
                body += f"<div class='box'>{e(doc['english'])}</div>"

    footer = (f"<p class='foot'>✔ Approved by {APP_NAME} administration · {e(doc.get('approved_at', ''))}</p>"
              if doc.get("approved") else "<p class='foot'>DRAFT - not approved</p>")
    button = ("<button class='noprint' onclick='window.print()' style='padding:10px 18px;font-size:15px;margin-bottom:10px'>"
              "🖨️ Print / Save as PDF</button>") if printable else ""
    return f"""<!doctype html><html><head><meta charset='utf-8'>
<style>@page{{size:A4;margin:14mm}} body{{font-family:Arial,sans-serif;max-width:820px;margin:auto;padding:12px;color:#0F172A}}
.head{{display:flex;gap:14px;align-items:center;border-bottom:3px solid {c};padding-bottom:8px;margin-bottom:12px}}
.head h1{{margin:0;color:{c};font-size:22px}} .head p{{margin:2px 0;font-size:12px;color:#475569}} h2{{color:{c}}}
table{{width:100%;border-collapse:collapse;margin:10px 0}} th{{background:{c};color:#fff;padding:8px}} td{{border:1px solid #CBD5E1;padding:8px;text-align:center}}
.box{{border:1px solid #CBD5E1;border-left:5px solid {c};padding:10px 12px;margin:12px 0;border-radius:4px;line-height:1.6}}
.ur{{font-size:18px;line-height:1.9;text-align:right}}
.foot{{font-size:11px;color:#64748B;margin-top:18px}} @media print{{.noprint{{display:none}}}}</style></head><body>{button}
<div class='head'>{logo}<div><h1>{APP_NAME} — {e(brand.get('name', ''))}</h1><p>{TAGLINE} · {e(brand.get('address', ''))} {e(brand.get('phone', ''))}</p></div></div>
{body}{footer}</body></html>"""


# ---------------------------------------------------------------- Auth & Persistent Session
def _create_session(username, role):
    token = secrets.token_urlsafe(24)
    now = datetime.now()
    expires = now.replace(hour=23, minute=59)
    conn = get_conn()
    try:
        conn.execute(
            "INSERT INTO sessions(token, username, role, created_at, expires_at) VALUES (?, ?, ?, ?, ?)",
            (token, username, role, now.isoformat(), expires.isoformat()),
        )
        conn.commit()
    finally:
        conn.close()
    return token


def _validate_session_token(token):
    if not token:
        return None
    conn = get_conn()
    try:
        row = conn.execute("SELECT username, role, expires_at FROM sessions WHERE token=?", (token,)).fetchone()
        if not row:
            return None
        if datetime.fromisoformat(row["expires_at"]) < datetime.now():
            return None
        return {"username": row["username"], "role": row["role"]}
    finally:
        conn.close()


def login():
    if st.session_state.get("auth_user"):
        return True
    qp_token = st.query_params.get("s", "")
    restored = _validate_session_token(qp_token)
    if restored:
        st.session_state.auth_user = restored["username"]
        st.session_state.auth_role = restored["role"]
        return True

    st.title(f"🔷 {APP_NAME}")
    st.caption(TAGLINE)

    conn = get_conn()
    try:
        users = conn.execute("SELECT username, role, password_hash, is_active FROM users WHERE is_active=1").fetchall()
    finally:
        conn.close()

    if is_local_trusted_mode() and len(users) == 1 and not (users[0]["password_hash"] or ""):
        st.info("Trusted local setup: First Admin account ('admin') is ready without a password.")
        if st.button("Continue as First Admin", type="primary"):
            tok = _create_session("admin", "admin")
            st.session_state.auth_user = "admin"
            st.session_state.auth_role = "admin"
            st.query_params["s"] = tok
            log_activity("admin", "Logged in (local first-admin)", "auth")
            st.rerun()
        return False

    if st.session_state.get("fails", 0) >= 5:
        st.error("Too many wrong attempts. Wait or reload after checking credentials.")
        return False

    username = st.text_input("Username", value="admin")
    pw = st.text_input("Password", type="password")
    if st.button("Log in", type="primary"):
        secret_pw = str(secret("APP_PASSWORD", ""))
        matched = False
        role = "admin"
        for u in users:
            if u["username"] == username.strip():
                role = u["role"]
                if u["password_hash"] and _verify_password(pw, u["password_hash"]):
                    matched = True
                elif secret_pw and hmac.compare_digest(pw.encode(), secret_pw.encode()):
                    matched = True
        if matched:
            tok = _create_session(username.strip(), role)
            st.session_state.auth_user = username.strip()
            st.session_state.auth_role = role
            st.query_params["s"] = tok
            log_activity(username.strip(), "Logged in", "auth")
            st.rerun()
        else:
            st.session_state.fails = st.session_state.get("fails", 0) + 1
            st.error("Invalid username or password.")
    return False


# ---------------------------------------------------------------- Admin Dashboard
def render_admin_dashboard():
    st.subheader("📊 Admin Dashboard")
    conn = get_conn()
    try:
        schools_cnt = conn.execute("SELECT COUNT(*) AS c FROM schools").fetchone()["c"]
        orgs_cnt = conn.execute("SELECT COUNT(*) AS c FROM organizations").fetchone()["c"]
        users_cnt = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"]
        docs_cnt = conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()["c"]
        recent = [dict(r) for r in conn.execute("SELECT created_at, actor, category, action FROM activities ORDER BY id DESC LIMIT 15").fetchall()]
        users_rows = [dict(r) for r in conn.execute("SELECT id, username, role, is_active, created_at FROM users ORDER BY id").fetchall()]
        ai_row = conn.execute("SELECT value FROM settings WHERE key='ai_stats'").fetchone()
        ai_stats = json.loads(ai_row["value"]) if ai_row else {}
    finally:
        conn.close()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Schools", schools_cnt)
    c2.metric("Total Organizations", orgs_cnt)
    c3.metric("Total Users", users_cnt)
    c4.metric("Total Documents", docs_cnt)
    c5.metric("AI Extractions", int(ai_stats.get("extractions", 0)))

    tabs = st.tabs(["Recent Activities", "User Management", "Grading & System Settings", "Saved Documents"])
    with tabs[0]:
        if recent:
            st.dataframe(pd.DataFrame(recent), hide_index=True, use_container_width=True)
        else:
            st.caption("No activity recorded yet.")
    with tabs[1]:
        st.dataframe(pd.DataFrame(users_rows), hide_index=True, use_container_width=True)
        with st.form("add_user_form"):
            u_name = st.text_input("New username")
            u_role = st.selectbox("Role", ["admin", "reviewer", "operator"])
            u_pass = st.text_input("Password (leave blank only for local)", type="password")
            if st.form_submit_button("Add / Update User"):
                if u_name.strip():
                    conn = get_conn()
                    try:
                        pw_hash = _hash_password(u_pass) if u_pass else ""
                        conn.execute(
                            "INSERT OR REPLACE INTO users(username, role, password_hash, is_active, created_at) VALUES (?, ?, ?, 1, ?)",
                            (u_name.strip(), u_role, pw_hash, datetime.now().isoformat(timespec="seconds")),
                        )
                        conn.commit()
                        log_activity(st.session_state.auth_user, f"Saved user {u_name.strip()} ({u_role})", "admin")
                        st.success("User saved.")
                        st.rerun()
                    finally:
                        conn.close()
    with tabs[2]:
        cfg = get_grading_config()
        with st.form("grading_form"):
            passing = st.number_input("Passing Percentage (%)", min_value=0.0, max_value=100.0, value=float(cfg["passing_pct"]), step=1.0)
            bounds_txt = st.text_area(
                "Grade Boundaries (one per line: min_pct,GRADE)",
                value="\n".join(f"{s},{g}" for s, g in cfg["bounds"]),
                height=140,
            )
            if st.form_submit_button("Save Grading Settings"):
                parsed_bounds = []
                for line in bounds_txt.splitlines():
                    if "," in line:
                        a, b = line.split(",", 1)
                        parsed_bounds.append((float(a.strip()), b.strip()))
                if parsed_bounds:
                    save_grading_config(passing, parsed_bounds)
                    log_activity(st.session_state.auth_user, "Updated grading boundaries", "settings")
                    st.success("Grading settings saved.")
    with tabs[3]:
        conn = get_conn()
        try:
            doc_rows = [dict(r) for r in conn.execute("SELECT id, category, doc_type, title, entity_name, approved, updated_at FROM documents ORDER BY id DESC LIMIT 50").fetchall()]
        finally:
            conn.close()
        if doc_rows:
            st.dataframe(pd.DataFrame(doc_rows), hide_index=True, use_container_width=True)
            pick_id = st.number_input("Open Document ID in Editor", min_value=1, step=1, value=doc_rows[0]["id"])
            if st.button("Load Document"):
                loaded = load_document_from_db(int(pick_id))
                if loaded:
                    st.session_state.doc = loaded
                    st.rerun()


# ---------------------------------------------------------------- Common Document Workflow
def new_doc(category, doc_type, **kw):
    n = st.session_state.get("n", 0) + 1
    st.session_state.n = n
    base = {
        "id": n,
        "db_id": None,
        "v": 0,
        "category": category,
        "doc_type": doc_type,
        "approved": False,
        "approved_at": "",
        "photo": None,
        "rows": [],
        "students": [{"student_name": "", "total_marks": "100", "obtained_marks": "0"}],
        "items": [{"description": "", "qty": "1", "unit_price": "0"}],
        "title": SCHOOL_TYPES.get(doc_type, ORG_TYPES.get(doc_type, doc_type)) if doc_type in ("datesheet", "marksheet") else "",
        "cls": "",
        "section": "",
        "subject": "",
        "due": "",
        "org_name": "",
        "doc_number": "",
        "party_name": "",
        "doc_date": datetime.now().strftime("%Y-%m-%d"),
        "due_date": "",
        "validity_date": "",
        "payment_method": "",
        "payment_status": "Pending",
        "tax_pct": "0",
        "signature": "",
        "english": "",
        "urdu": "",
        "history": [f"{datetime.now():%Y-%m-%d %H:%M} created"],
    }
    base.update(kw)
    st.session_state.doc = base
    st.rerun()


def render_workflow_and_review(doc, brand):
    category = doc.get("category", "school")
    kind = doc.get("doc_type", "notice")

    st.header("2. Review, Validate & Approve")
    st.caption("Workflow: Step 5 Edit → Step 6 Validate → Step 7 Fix Errors → Step 8 Approve → Step 9/10 PDF & WhatsApp")
    st.markdown(f"**Status: {status(doc)}**")

    c1, c2 = st.columns(2)
    if c1.button("💾 Save to Database", type="primary"):
        doc["db_id"] = save_document_to_db(doc, doc.get("db_id"))
        log_activity(st.session_state.auth_user, f"Saved {category}/{kind} #{doc['db_id']}", category)
        st.success(f"Saved to database (ID #{doc['db_id']}).")
    if c2.button("🗑️ Clear Active Editor"):
        st.session_state.pop("doc", None)
        st.rerun()

    left, right = st.columns([1, 1.45])
    with left:
        if doc.get("photo"):
            st.image(doc["photo"], caption="Original photo (keep comparing)")
        st.subheader("Validation Checks")
        checks = check(doc)
        for level, msg in checks:
            st.markdown({"ok": "🟢", "warn": "🟡", "error": "🔴"}[level] + " " + msg)

    with right:
        with st.form(f"edit_{doc['id']}_{doc['v']}"):
            k = f"{doc['id']}_{doc['v']}"
            if category == "school":
                title = st.text_input("Title", doc.get("title", ""), key=f"t{k}")
                c_a, c_b = st.columns(2)
                cls = c_a.text_input("Class", doc.get("cls", ""), key=f"c{k}")
                section = c_b.text_input("Section", doc.get("section", ""), key=f"s{k}")
                subject = st.text_input("Subject", doc.get("subject", ""), key=f"su{k}")
                rows = doc.get("rows") or []
                students = doc.get("students") or [{"student_name": "", "total_marks": "100", "obtained_marks": "0"}]

                if kind == "marksheet":
                    st.caption("Edit student marks below (supports single student or full class list).")
                    sdf = pd.DataFrame(students)
                    sed = st.data_editor(sdf, num_rows="dynamic", key=f"st_{k}")
                    students = [
                        {col: str(v).strip() for col, v in r.items()}
                        for r in sed.fillna("").to_dict("records")
                        if any(str(v).strip() for v in r.values())
                    ]
                    evaluated, stats, _ = evaluate_marksheet_rows(students)
                    if evaluated:
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Students", stats["count"])
                        m2.metric("Class Avg", f"{stats['average']}%")
                        m3.metric("Passed", stats["passed"])
                        m4.metric("Failed", stats["failed"])
                        st.dataframe(pd.DataFrame(evaluated), hide_index=True, use_container_width=True)

                if kind == "datesheet":
                    df = pd.DataFrame(rows or [{"subject": "", "date": "", "start": "", "end": ""}])
                    ed = st.data_editor(df, num_rows="dynamic", key=f"r{k}")
                    rows = []
                    for r in ed.fillna("").to_dict("records"):
                        if any(str(v).strip() for v in r.values()):
                            clean_row = {col: str(v).strip() for col, v in r.items()}
                            d_obj, _, d_err = parse_date_with_weekday(clean_row.get("date", ""))
                            if d_obj and not d_err:
                                clean_row["date"] = d_obj.isoformat()
                            rows.append(clean_row)

                english = st.text_area("Notes / English Text", doc.get("english", ""), height=100, key=f"e{k}")
                urdu = st.text_area("Urdu Text", doc.get("urdu", ""), height=100, key=f"u{k}")
                if st.form_submit_button("💾 Save & Re-check", type="primary"):
                    doc.update(title=title, cls=cls, section=section, subject=subject,
                               students=students, rows=rows, english=english, urdu=urdu)
                    doc["approved"] = False
                    doc["v"] += 1
                    doc["db_id"] = save_document_to_db(doc, doc.get("db_id"))
                    st.rerun()
            else:
                type_label = ORG_TYPES.get(kind, kind.title())
                st.markdown(f"**{type_label} Details**")
                org_name = st.text_input("Organization Name", doc.get("org_name", brand.get("name", "")), key=f"on{k}")
                o1, o2 = st.columns(2)
                doc_number = o1.text_input(f"{type_label} Number", doc.get("doc_number", ""), key=f"dn{k}")
                doc_date = o2.text_input("Date (YYYY-MM-DD)", doc.get("doc_date", ""), key=f"dd{k}")
                party_label = "Supplier" if kind == "purchase_order" else "Customer / Party Name"
                party_name = st.text_input(party_label, doc.get("party_name", ""), key=f"pn{k}")
                title = st.text_input("Title / Subject", doc.get("title", ""), key=f"ot{k}")

                due_date = doc.get("due_date", "")
                validity_date = doc.get("validity_date", "")
                payment_method = doc.get("payment_method", "")
                payment_status = doc.get("payment_status", "Pending")
                tax_pct = doc.get("tax_pct", "0")

                if kind == "invoice":
                    due_date = st.text_input("Due Date (YYYY-MM-DD)", due_date, key=f"due{k}")
                if kind == "quotation":
                    validity_date = st.text_input("Validity Date (YYYY-MM-DD)", validity_date, key=f"val{k}")
                if kind == "receipt":
                    payment_method = st.text_input("Payment Method (Cash / Bank / Transfer)", payment_method, key=f"pm{k}")
                if kind in ("billing", "invoice", "receipt"):
                    payment_status = st.text_input("Payment Status", payment_status, key=f"ps{k}")

                items = doc.get("items") or [{"description": "", "qty": "1", "unit_price": "0"}]
                if kind != "notice":
                    tax_pct = st.text_input("Tax %", tax_pct, key=f"tx{k}")
                    df = pd.DataFrame(items)
                    ed = st.data_editor(df, num_rows="dynamic", key=f"it{k}")
                    items = [
                        {col: str(v).strip() for col, v in r.items()}
                        for r in ed.fillna("").to_dict("records")
                        if any(str(v).strip() for v in r.values())
                    ]
                    sub, tax, grand = org_totals({**doc, "items": items, "tax_pct": tax_pct})
                    t1, t2, t3 = st.columns(3)
                    t1.metric("Subtotal", f"{sub}")
                    t2.metric("Tax", f"{tax}")
                    t3.metric("Grand Total", f"{grand}")

                english = st.text_area("Description / Notes / Notice Content", doc.get("english", ""), height=110, key=f"oe{k}")
                signature = st.text_input("Authorized Signature", doc.get("signature", ""), key=f"sg{k}")
                if st.form_submit_button("💾 Save & Re-check", type="primary"):
                    doc.update(org_name=org_name, doc_number=doc_number, party_name=party_name, title=title,
                               doc_date=doc_date, due_date=due_date, validity_date=validity_date,
                               payment_method=payment_method, payment_status=payment_status,
                               tax_pct=tax_pct, items=items, english=english, signature=signature)
                    doc["approved"] = False
                    doc["v"] += 1
                    doc["db_id"] = save_document_to_db(doc, doc.get("db_id"))
                    st.rerun()

    with st.expander("👁️ PDF / Print Preview"):
        components.html(build_html(doc, brand), height=560, scrolling=True)

    blocked = any(lvl == "error" for lvl, _ in check(doc))
    if doc.get("approved"):
        st.success(f"Approved on {doc.get('approved_at')}")
    else:
        if blocked:
            st.error("Approval is blocked until all red validation checks are fixed and saved.")
        sure = st.checkbox("I verified this document against the source and approve it.", disabled=blocked)
        if st.button("✅ Approve Document", type="primary", disabled=blocked or not sure):
            doc["approved"] = True
            doc["approved_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            doc["history"].append(f"{doc['approved_at']} approved by {st.session_state.auth_user}")
            doc["db_id"] = save_document_to_db(doc, doc.get("db_id"))
            log_activity(st.session_state.auth_user, f"Approved {category}/{kind} #{doc['db_id']}", category)
            st.rerun()

    if doc.get("approved"):
        st.header("3. Export & Manual WhatsApp Share")
        html_doc = build_html(doc, brand, printable=True)
        st.download_button("⬇️ Download Printable HTML (Save as PDF in browser)", html_doc,
                           f"{category}_{kind}_{doc['id']}.html", "text/html")
        cap = f"📢 *{APP_NAME} — {brand.get('name', '')}*\n{doc.get('title') or kind}\nPlease review the attached document."
        st.link_button("💬 Open WhatsApp (manual share)", "https://wa.me/?text=" + quote(cap))


def main():
    st.set_page_config(page_title=f"{APP_NAME} — {TAGLINE}", page_icon="🔷", layout="wide")
    st.markdown("""
        <style>
        .stApp { background-color: #F8FAFC; }
        h1, h2, h3 { color: #0F172A; }
        [data-testid="stSidebar"] { background-color: #EFF6FF; border-right: 1px solid #BFDBFE; }
        </style>
    """, unsafe_allow_html=True)

    init_db()
    if not login():
        return

    with st.sidebar:
        st.markdown(f"### 🔷 {APP_NAME}")
        st.caption(TAGLINE)
        brand_name = st.text_input("Organization / School Name", secret("SCHOOL_NAME", "Clariq Academy"))
        brand_addr = st.text_input("Address", secret("SCHOOL_ADDRESS", ""))
        brand_phone = st.text_input("Phone", secret("SCHOOL_PHONE", ""))
        brand_color = st.color_picker("Brand Blue", "#1D4ED8")
        logo = st.file_uploader("Logo (PNG/JPG)", type=["png", "jpg", "jpeg"])
        if st.button("Log out"):
            st.session_state.clear()
            st.query_params.clear()
            st.rerun()

    brand = {
        "name": brand_name,
        "address": brand_addr,
        "phone": brand_phone,
        "color": brand_color,
        "logo": logo.getvalue() if logo else None,
        "logo_mime": (logo.type or "image/png") if logo else "",
    }

    st.title(f"🔷 {APP_NAME}")
    st.caption(TAGLINE)

    with st.expander("🔧 Troubleshooting: Test Groq API Connection"):
        if st.button("Test Groq Connection"):
            st_code, st_msg = test_groq_connection()
            (st.success if st_code == "CONNECTED" else st.error)(st_msg)

    nav = st.radio("Workspace", ["Document Studio", "Admin Dashboard"], horizontal=True)
    if nav == "Admin Dashboard":
        render_admin_dashboard()
        return

    st.header("1. Select Category & Document Type")
    category = st.radio(
        "Category",
        ["school", "organization"],
        format_func=lambda x: "School Management" if x == "school" else "Organization Management",
        horizontal=True,
    )

    if category == "school":
        doc_type = st.selectbox("School Document Type", list(SCHOOL_TYPES.keys()), format_func=SCHOOL_TYPES.get)
        mode = st.radio("Input Method", ["Manual Entry", "AI Image Upload"], horizontal=True)
        if doc_type == "marksheet":
            if mode == "Manual Entry":
                with st.form("marksheet_manual"):
                    sn = st.text_input("Student Name (optional if using class table below)")
                    cls = st.text_input("Class / Exam")
                    subj = st.text_input("Subject (optional)")
                    c1, c2 = st.columns(2)
                    tm = c1.text_input("Total Marks", "100")
                    om = c2.text_input("Obtained Marks", "0")
                    if st.form_submit_button("Create Marksheet Draft", type="primary"):
                        students = [{"student_name": sn or "Student 1", "total_marks": tm, "obtained_marks": om}]
                        new_doc("school", "marksheet", title=f"Marksheet - {cls or sn}", cls=cls, subject=subj, students=students)
            else:
                up = st.file_uploader("Upload Marksheet Image", type=["png", "jpg", "jpeg"])
                if up and st.button("Extract Marksheet with AI", type="primary"):
                    data = prepare_image(up.getvalue(), max_side=1152, quality=72)
                    img = f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"
                    msg = [{"role": "user", "content": [{"type": "text", "text": MARKSHEET_PROMPT}, {"type": "image_url", "image_url": {"url": img}}]}]
                    try:
                        d = ask_groq(msg, vision_model(), json_mode=False, max_tokens=2048)
                    except RuntimeError as err:
                        increment_ai_stat("errors")
                        st.error(str(err))
                        st.info("Tip: You can create a Manual Entry marksheet draft right away and paste/edit rows.")
                        return
                    increment_ai_stat("extractions")
                    students = d.get("students") or []
                    if not students and d.get("student_name"):
                        students = [{"student_name": d.get("student_name", ""), "total_marks": str(d.get("total_marks", "100")), "obtained_marks": str(d.get("obtained_marks", "0"))}]
                    if not students:
                        students = [{"student_name": "", "total_marks": "100", "obtained_marks": "0"}]
                    new_doc("school", "marksheet", title=d.get("exam_title") or "Student Marksheet",
                            cls=d.get("class_name", ""), section=d.get("section", ""), subject=d.get("subject", ""),
                            students=students, english=d.get("notes", ""), photo=data)
        elif doc_type == "datesheet":
            cls = st.text_input("Class (e.g. Class 9)")
            section = st.text_input("Section (optional)")
            up = st.file_uploader("Photo of Datesheet", type=["png", "jpg", "jpeg"])
            c1, c2 = st.columns(2)
            if c1.button("🔍 Extract with AI", type="primary", disabled=up is None):
                data = prepare_image(up.getvalue(), max_side=1152, quality=72)
                img = f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"
                msg = [{"role": "user", "content": [{"type": "text", "text": EXTRACT_PROMPT}, {"type": "image_url", "image_url": {"url": img}}]}]
                try:
                    d = ask_groq(msg, vision_model(), json_mode=False, max_tokens=2048)
                except Exception as err:
                    increment_ai_stat("errors")
                    st.error(str(err))
                    return
                increment_ai_stat("extractions")
                rows = [{k: str(r.get(k, "") or "").strip() for k in ("subject", "date", "start", "end")} for r in (d.get("rows") or [])]
                notes = str(d.get("notes") or "").strip()
                if not rows and ("student" in notes.lower() or "marks" in notes.lower()):
                    try:
                        m_msg = [{"role": "user", "content": [{"type": "text", "text": MARKSHEET_PROMPT}, {"type": "image_url", "image_url": {"url": img}}]}]
                        md = ask_groq(m_msg, vision_model(), json_mode=False, max_tokens=2048)
                        students = md.get("students") or []
                        if students:
                            new_doc("school", "marksheet", title=md.get("exam_title") or "Student Marksheet",
                                    cls=cls or md.get("class_name", ""), section=section or md.get("section", ""),
                                    students=students, english=notes, photo=data)
                    except Exception:
                        pass
                new_doc("school", "datesheet", title=d.get("exam_title") or SCHOOL_TYPES["datesheet"],
                        cls=cls or d.get("class_name", ""), section=section or d.get("section", ""),
                        rows=rows, english=notes, photo=data)
            if c2.button("✍️ Enter Manually"):
                new_doc("school", "datesheet", cls=cls, section=section, photo=prepare_image(up.getvalue()) if up else None)
        else:
            cls = st.text_input("Class") if doc_type == "homework" else ""
            subj = st.text_input("Subject") if doc_type == "homework" else ""
            raw = st.text_area("Instructions (English, Urdu, or Roman Urdu)")
            if st.button("✨ Generate English + Urdu", type="primary", disabled=not raw.strip()):
                prompt = HOMEWORK_PROMPT if doc_type == "homework" else NOTICE_PROMPT
                fb_title, fb_eng, fb_urd = _fallback_bilingual_notice(raw, SCHOOL_TYPES[doc_type])
                try:
                    d = ask_groq([{"role": "system", "content": prompt}, {"role": "user", "content": raw}], text_model())
                    increment_ai_stat("generations")
                    raw_eng = str(d.get("english") or "").strip()
                    raw_urd = str(d.get("urdu") or "").strip()
                    eng = fb_eng if (not raw_eng or _looks_roman_urdu(raw_eng)) else raw_eng
                    urd = fb_urd if not raw_urd else raw_urd
                    title = str(d.get("title") or "").strip() or fb_title
                except Exception as err:
                    increment_ai_stat("errors")
                    st.warning(f"AI unavailable ({str(err)[:120]}). Auto-formatted English & Urdu draft created.")
                    eng, urd, title = fb_eng, fb_urd, fb_title
                new_doc("school", doc_type, title=title, cls=cls, subject=subj, english=eng, urdu=urd)
    else:
        doc_type = st.selectbox("Organization Document Type", list(ORG_TYPES.keys()), format_func=ORG_TYPES.get)
        type_label = ORG_TYPES[doc_type]
        mode = st.radio("Input Method", ["Manual Entry", "AI Image Upload"], horizontal=True)
        if mode == "AI Image Upload":
            up = st.file_uploader("Upload Document Image", type=["png", "jpg", "jpeg"])
            if up and st.button(f"🔍 Extract {type_label}", type="primary"):
                data = prepare_image(up.getvalue())
                img = f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"
                prompt = ORG_EXTRACT_PROMPT.format(doc_type=type_label)
                msg = [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": img}}]}]
                d = ask_groq(msg, vision_model(), json_mode=False)
                increment_ai_stat("extractions")
                items = d.get("items") or [{"description": "", "qty": "1", "unit_price": "0"}]
                new_doc("organization", doc_type,
                        org_name=d.get("org_name") or brand["name"],
                        doc_number=d.get("doc_number", ""),
                        party_name=d.get("party_name", ""),
                        title=d.get("title") or type_label,
                        doc_date=d.get("doc_date") or datetime.now().strftime("%Y-%m-%d"),
                        due_date=d.get("due_date", ""),
                        validity_date=d.get("validity_date", ""),
                        payment_method=d.get("payment_method", ""),
                        payment_status=d.get("payment_status", "Pending"),
                        tax_pct=str(d.get("tax_pct", "0")),
                        signature=d.get("signature", ""),
                        items=items,
                        english=d.get("notes", ""),
                        photo=data)
        else:
            with st.form(f"org_quick_{doc_type}"):
                org_name = st.text_input("Organization Name", value=brand["name"])
                o1, o2 = st.columns(2)
                doc_number = o1.text_input(f"{type_label} Number")
                doc_date = o2.text_input("Date (YYYY-MM-DD)", value=datetime.now().strftime("%Y-%m-%d"))
                party_label = "Supplier" if doc_type == "purchase_order" else "Customer / Party Name"
                party_name = st.text_input(party_label) if doc_type != "notice" else ""
                title = st.text_input("Title / Subject", value=type_label)
                if st.form_submit_button(f"Create {type_label} Draft", type="primary"):
                    new_doc("organization", doc_type, org_name=org_name, doc_number=doc_number,
                            doc_date=doc_date, party_name=party_name, title=title)

    doc = st.session_state.get("doc")
    if doc:
        st.divider()
        render_workflow_and_review(doc, brand)


if __name__ == "__main__":
    main()
