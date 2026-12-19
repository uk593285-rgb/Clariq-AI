"""SchoolNotice AI (simple version) - Streamlit + Groq only.
Create datesheets (from a photo), notices and homework cards in English + Urdu,
verify with Python checks, approve, then share manually on WhatsApp."""
import base64, hmac, html, io, json, re
from datetime import datetime
from urllib.parse import quote

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from groq import Groq
from PIL import Image, ImageOps  # installed together with Streamlit

VERIFY = "[VERIFY]"
TYPES = {"datesheet": "Examination Datesheet", "notice": "General Notice", "homework": "Homework Card"}
DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def secret(name, default=""):
    try:
        val = st.secrets[name]
        return "" if val is None else val
    except Exception:
        return default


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
Rules: copy subject names exactly; never guess; if a value is unreadable or uncertain write "[VERIFY]"
(optionally followed by your partial reading); if no time is printed write "[VERIFY]"; if one time is printed for all papers, copy it to each row.
Prefer ISO dates YYYY-MM-DD when clearly readable, otherwise keep the exact printed date.
If the photo is too blurry to read, set readable=false and explain in problem.
Return ONLY JSON: {"readable": true, "problem": "", "class_name": "", "section": "", "exam_title": "",
"rows": [{"subject": "", "date": "", "start": "", "end": ""}], "notes": ""}"""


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
    key = str(secret("GROQ_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it in Streamlit Secrets (gsk_...).")
    for _ in range(2):  # one retry if the AI answer is not valid JSON
        try:
            extra = {"response_format": {"type": "json_object"}} if json_mode else {}
            reply = Groq(api_key=key, timeout=60).chat.completions.create(
                model=model, messages=messages, temperature=0.1, max_tokens=max_tokens, **extra)
            text = reply.choices[0].message.content or ""
        except Exception as e:
            m = str(e).lower()
            if "401" in m or "api key" in m or "invalid_api_key" in m:
                raise RuntimeError("Groq rejected the API key. Check GROQ_API_KEY (gsk_...) in Secrets.")
            if "429" in m or "rate" in m:
                raise RuntimeError("Groq free limit reached. Wait a minute and try again.")
            if "connection" in m or "timeout" in m:
                raise RuntimeError("Could not reach Groq. Check the internet and try again.")
            raise RuntimeError(f"AI error: {str(e)[:180]}")
        data = _extract_json_object(text)
        if isinstance(data, dict):
            return data
    raise RuntimeError("The AI answer could not be read. Please try again.")


def prepare_image(data):
    """Fix phone-photo rotation and shrink big photos so Groq accepts them. Returns JPEG bytes."""
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise ValueError("This file is not a valid image.")
    if min(img.size) < 300:
        raise ValueError("Photo resolution is too low. Please upload a clearer photo.")
    img.thumbnail((1600, 1600))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=82)
    return out.getvalue()


def test_groq_connection():
    """Test authentication and model access without exposing the API key."""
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
            return "AUTH_ERROR", "Groq did not accept this API key. Create a fresh Groq API key (gsk_...) and replace GROQ_API_KEY in Streamlit Secrets."
        if "403" in message or "permission" in message or "forbidden" in message:
            return "PERMISSION_ERROR", f"Key was recognized, but Groq denied access to model '{model}'. Check model permissions for this project."
        if "429" in message or "rate_limit" in message:
            return "RATE_LIMIT", "Groq rate limit reached. Wait a little and test again."
        if "404" in message or "model_not_found" in message:
            return "MODEL_ERROR", f"Groq could not find model '{model}'. Check GROQ_TEXT_MODEL in Streamlit Secrets."
        return "OTHER_ERROR", f"Connection test failed ({type(err).__name__}). Open Streamlit Logs for the technical detail."


def text_model():
    return str(secret("GROQ_TEXT_MODEL", "qwen/qwen3.8-27b")).strip() or "qwen/qwen3.8-27b"


def vision_model():
    return str(secret("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")).strip() or "qwen/qwen3.8-27b"


# ---------------------------------------------------------------- Python verification
def parse_date(s):
    if s is None:
        return None
    text = str(s).strip()
    if not text:
        return None
    text = re.sub(r"^[A-Za-z]{3,9},\s*", "", text)
    for f in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text, f).date()
        except ValueError:
            pass
    return None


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


def numbers(text):
    return set(re.findall(r"\d+", str(text).translate(DIGITS)))


def check(doc):
    """Returns a list of (level, message). level: ok / warn / error."""
    out, kind = [], doc.get("type", "notice")
    rows = doc.get("rows") or []
    english = str(doc.get("english", ""))
    urdu = str(doc.get("urdu", ""))
    missing = []
    if kind in ("datesheet", "homework") and not str(doc.get("cls", "")).strip():
        missing.append("class")
    if kind == "notice" and not str(doc.get("title", "")).strip():
        missing.append("title")
    if kind == "homework" and not str(doc.get("subject", "")).strip():
        missing.append("subject")
    if kind != "datesheet" and not english.strip():
        missing.append("English text")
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
            d, s, e_time = parse_date(raw_date), parse_time(raw_start), parse_time(raw_end)
            if VERIFY.lower() not in raw_date.lower() and raw_date and not d:
                bad.append(f"row {i} date (use YYYY-MM-DD or e.g. Monday, 11 January 2027)")
            for k, raw_v, parsed_v in (("start", raw_start, s), ("end", raw_end, e_time)):
                if VERIFY.lower() not in raw_v.lower() and raw_v and not parsed_v:
                    bad.append(f"row {i} {k} time (use HH:MM or 9:00 AM)")
            if s and e_time and e_time <= s:
                bad.append(f"row {i}: end time is not after start time")
            if d and s and e_time and s < e_time:
                slots.append((i, d, s, e_time))
        out.append(("error", "Missing: " + ", ".join(gaps)) if gaps else ("ok", "Every row has subject, date and times."))
        out.append(("error", "Invalid: " + "; ".join(bad)) if bad else ("ok", "Dates and times are valid."))
        clash = [f"rows {a[0]} and {b[0]}" for n, a in enumerate(slots) for b in slots[n + 1:]
                 if a[1] == b[1] and a[2] < b[3] and b[2] < a[3]]
        out.append(("error", "Overlapping exams: " + "; ".join(clash)) if clash else ("ok", "No overlapping exams."))
        subs = [str(r.get("subject", "")).strip().lower() for r in rows if str(r.get("subject", "")).strip()]
        dup = sorted({x for x in subs if subs.count(x) > 1})
        if dup:
            out.append(("warn", "Repeated subject(s): " + ", ".join(dup)))

    texts = [doc.get("title", ""), doc.get("cls", ""), doc.get("subject", ""), english, urdu] +             [v for r in rows for v in (r or {}).values()]
    out.append(("error", "Unresolved [VERIFY] fields. Correct them against the original, then save.")
               if any(VERIFY.lower() in str(t).lower() for t in texts) else ("ok", "No unresolved [VERIFY] fields."))

    if english.strip() and urdu.strip():
        gone = sorted(numbers(english) - numbers(urdu))
        out.append(("warn", "Numbers missing in Urdu: " + ", ".join(gone) + ". Check dates/times.") if gone
                   else ("ok", "English and Urdu numbers match."))
    elif kind != "datesheet":
        out.append(("warn", "No Urdu text. The document will be English only."))
    return out


def status(doc):
    if doc.get("approved"):
        return "Approved"
    return "Needs Verification" if any(l == "error" for l, _ in check(doc)) else "Ready for Approval"


# ---------------------------------------------------------------- Document (HTML for printing / PDF)
def e(t):
    return html.escape(str(t or "")).replace("\n", "<br>")


def nice_date(s):
    d = parse_date(s)
    return d.strftime("%a, %d %b %Y") if d else e(s)


def nice_time(s):
    t = parse_time(s)
    return t.strftime("%I:%M %p").lstrip("0") if t else e(s)


def build_html(doc, school, printable=False):
    c = school.get("color") or "#1D4ED8"
    mime = school.get("logo_mime") or "image/png"
    logo = (f"<img src='data:{html.escape(mime)};base64,{base64.b64encode(school['logo']).decode()}' style='height:60px'>"
            if school.get("logo") else "")
    cls = f"{doc.get('cls', '')} {doc.get('section', '')}".strip()
    if doc["type"] == "datesheet":
        rows_html = "".join(
            f"<tr><td>{i}</td><td style='text-align:left'>{e(r.get('subject', ''))}</td><td>{nice_date(r.get('date', ''))}</td>"
            f"<td>{nice_time(r.get('start', ''))}</td><td>{nice_time(r.get('end', ''))}</td></tr>"
            for i, r in enumerate(doc.get("rows") or [], 1)
        )
        body = (f"<h2>{e(doc.get('title', ''))}</h2><p>Class / جماعت: <b>{e(cls)}</b></p><table><tr><th>#</th><th>Subject / مضمون</th>"
                f"<th>Date / تاریخ</th><th>Start / آغاز</th><th>End / اختتام</th></tr>{rows_html}</table>")
    elif doc["type"] == "homework":
        due = f"<p>Submission / جمع کرانے کی تاریخ: <b>{nice_date(doc.get('due', ''))}</b></p>" if doc.get("due") else ""
        body = f"<h2>Homework Card / ہوم ورک کارڈ</h2><p>Class / جماعت: <b>{e(cls)}</b><br>Subject / مضمون: <b>{e(doc.get('subject', ''))}</b></p>{due}"
    else:
        body = f"<h2>{e(doc.get('title', ''))}</h2>"
    if str(doc.get("english", "")).strip():
        body += f"<div class='box'>{e(doc['english'])}</div>"
    if str(doc.get("urdu", "")).strip():
        body += f"<div class='box ur' dir='rtl' lang='ur'>{e(doc['urdu'])}</div>"
    footer = (f"<p class='foot'>✔ Approved by school administration · {e(doc.get('approved_at', ''))}</p>" if doc.get("approved")
              else "<p class='foot'>DRAFT - not approved</p>")
    button = ("<button class='noprint' onclick='window.print()' style='padding:10px 18px;font-size:15px;margin-bottom:10px'>"
              "🖨️ Print / Save as PDF</button>") if printable else ""
    width = "480px" if doc["type"] == "homework" else "800px"
    return f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<link href='https://fonts.googleapis.com/css2?family=Noto+Naskh+Arabic&display=swap' rel='stylesheet'>
<style>@page{{size:A4;margin:14mm}} body{{font-family:Arial,sans-serif;max-width:{width};margin:auto;padding:12px;color:#0F172A}}
.head{{display:flex;gap:14px;align-items:center;border-bottom:3px solid {c};padding-bottom:8px;margin-bottom:12px}}
.head h1{{margin:0;color:{c};font-size:22px}} .head p{{margin:2px 0;font-size:12px;color:#475569}} h2{{color:{c}}}
table{{width:100%;border-collapse:collapse}} th{{background:{c};color:#fff;padding:8px}} td{{border:1px solid #CBD5E1;padding:8px;text-align:center}}
.box{{border:1px solid #CBD5E1;border-left:5px solid {c};padding:10px 12px;margin:12px 0;border-radius:4px;line-height:1.6}}
.ur{{font-family:'Noto Naskh Arabic','Jameel Noto Nastaliq',serif;font-size:19px;line-height:2;text-align:right}}
.foot{{font-size:11px;color:#64748B;margin-top:18px}} @media print{{.noprint{{display:none}}}}</style></head><body>{button}
<div class='head'>{logo}<div><h1>{e(school.get('name', ''))}</h1><p>{e(school.get('address', ''))} {e(school.get('phone', ''))}</p></div></div>
{body}{footer}</body></html>"""


def caption(doc, school, lang):
    cls = f"{doc.get('cls', '')} {doc.get('section', '')}".strip()
    if lang == "English":
        what = {"datesheet": f"Examination Datesheet - {cls}", "homework": f"Homework - {cls}, {doc.get('subject', '')}",
                "notice": f"Notice: {doc.get('title', '')}"}[doc["type"]]
        text = f"📢 *{school.get('name', '')}*\n{what}\nPlease see the attached PDF for details."
    else:
        what = {"datesheet": f"امتحانات کی ڈیٹ شیٹ - {cls}", "homework": f"ہوم ورک - {cls}، {doc.get('subject', '')}",
                "notice": f"نوٹس: {doc.get('title', '')}"}[doc["type"]]
        text = f"📢 *{school.get('name', '')}*\n{what}\nتفصیل کے لیے منسلک پی ڈی ایف دیکھیں۔"
    return text[:1800]


# ---------------------------------------------------------------- UI
def login():
    if st.session_state.get("ok"):
        return True
    st.title("📣 SchoolNotice AI")
    st.caption("CAPTURE. VERIFY. BRAND. NOTIFY.")
    if st.session_state.get("fails", 0) >= 5:
        st.error("Too many wrong attempts. Reload the page to try again.")
        return False
    pw = st.text_input("Admin password", type="password")
    if st.button("Log in", type="primary"):
        real = secret("APP_PASSWORD")
        if not real:
            st.error("APP_PASSWORD is not set in Streamlit Secrets.")
        elif hmac.compare_digest(pw.encode(), str(real).encode()):
            st.session_state.ok = True
            st.rerun()
        else:
            st.session_state.fails = st.session_state.get("fails", 0) + 1
            st.error("Wrong password.")
    return False


def sidebar():
    with st.sidebar:
        st.header("🏫 School branding")
        name = st.text_input("School name", secret("SCHOOL_NAME", "My School"))
        address = st.text_input("Address", secret("SCHOOL_ADDRESS"))
        phone = st.text_input("Contact number", secret("SCHOOL_PHONE"))
        color = st.color_picker("Document colour", "#1D4ED8")
        logo = st.file_uploader("Logo (PNG/JPG)", type=["png", "jpg", "jpeg"])
        st.caption("Settings and documents are kept only while this browser tab stays open. Download your approved files.")
        if st.button("Log out"):
            st.session_state.clear()
            st.rerun()
    return {"name": name, "address": address, "phone": phone, "color": color,
            "logo": logo.getvalue() if logo else None, "logo_mime": (logo.type or "image/png") if logo else ""}


def new_doc(kind, **kw):
    n = st.session_state.get("n", 0) + 1
    st.session_state.n = n
    st.session_state.doc = {"id": n, "v": 0, "type": kind, "approved": False, "approved_at": "", "photo": None, "rows": [],
                            "title": TYPES[kind] if kind == "datesheet" else "", "cls": "", "section": "", "subject": "",
                            "due": "", "english": "", "urdu": "", "history": [f"{datetime.now():%Y-%m-%d %H:%M} created"], **kw}
    st.rerun()


def draft_json(doc, include_photo=True):
    d = dict(doc)
    if include_photo and doc.get("photo"):
        d["photo"] = base64.b64encode(doc["photo"]).decode()
    else:
        d["photo"] = ""
    return json.dumps(d, ensure_ascii=False)


def parse_draft(text):
    d = json.loads(text)
    if not isinstance(d, dict) or d.get("type") not in TYPES:
        raise ValueError("Not a SchoolNotice draft file.")
    keep = {k: str(d.get(k, "")) for k in ("title", "cls", "section", "subject", "due", "english", "urdu")}
    keep["rows"] = [{k: str((r or {}).get(k, "")) for k in ("subject", "date", "start", "end")} for r in (d.get("rows") or [])]
    photo_b64 = d.get("photo") or ""
    if photo_b64:
        raw_photo = base64.b64decode(photo_b64)
        try:
            keep["photo"] = prepare_image(raw_photo)
        except Exception:
            keep["photo"] = raw_photo
    else:
        keep["photo"] = None
    keep["history"] = [str(h) for h in (d.get("history") or [])] + [f"{datetime.now():%Y-%m-%d %H:%M} draft loaded (re-approval needed)"]
    return d["type"], keep


def create_datesheet():
    cls = st.text_input("Class (e.g. Class 9)")
    section = st.text_input("Section (optional)")
    up = st.file_uploader("Photo of the datesheet", type=["png", "jpg", "jpeg"])
    if up:
        try:
            st.image(prepare_image(up.getvalue()), width=350)
        except ValueError:
            st.image(up, width=350)
    a, b = st.columns(2)
    if a.button("🔍 Extract with AI", type="primary", disabled=up is None):
        try:
            data = prepare_image(up.getvalue())
        except ValueError as err:
            st.error(str(err))
            return
        img = f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"
        msg = [{"role": "user", "content": [{"type": "text", "text": EXTRACT_PROMPT},
                                            {"type": "image_url", "image_url": {"url": img}}]}]
        with st.spinner("Reading the datesheet..."):
            try:
                d = ask_groq(msg, vision_model(), json_mode=False, max_tokens=4096)
            except RuntimeError as err:
                st.error(str(err))
                st.info("You can still use 'Enter manually'.")
                return
        rows = []
        for r in d.get("rows") or []:
            r = r or {}
            row = {k: str(r.get(k, "") or "").strip() for k in ("subject", "date", "start", "end")}
            parsed = parse_date(row["date"])
            if parsed:
                row["date"] = parsed.isoformat()
            rows.append(row)
        if not d.get("readable", True) or not rows:
            st.error("The photo could not be read. " + str(d.get("problem") or "Please upload a clearer, straight photo."))
            return
        new_doc("datesheet", title=d.get("exam_title") or TYPES["datesheet"], cls=cls or d.get("class_name") or "",
                section=section or d.get("section") or "", rows=rows, english=d.get("notes") or "", photo=data)
    if b.button("✍️ Enter manually"):
        photo_bytes = None
        if up:
            try:
                photo_bytes = prepare_image(up.getvalue())
            except ValueError:
                photo_bytes = up.getvalue()
        new_doc("datesheet", cls=cls, section=section, photo=photo_bytes)


def create_text(kind):
    extra = {}
    if kind == "homework":
        c1, c2 = st.columns(2)
        extra["cls"] = c1.text_input("Class (e.g. Class 5)")
        extra["section"] = c2.text_input("Section (optional)")
        extra["subject"] = st.text_input("Subject")
        if st.checkbox("Add submission date"):
            extra["due"] = st.date_input("Submission date").isoformat()
    text = st.text_area("Write the instructions in English, Urdu or Roman Urdu", height=130,
                        placeholder="Kal baarish ki wajah se school band rahega." if kind == "notice" else "")
    if st.button("✨ Generate English + Urdu", type="primary", disabled=not text.strip()):
        prompt = NOTICE_PROMPT if kind == "notice" else HOMEWORK_PROMPT
        with st.spinner("Writing..."):
            try:
                d = ask_groq([{"role": "system", "content": prompt}, {"role": "user", "content": text}], text_model())
            except RuntimeError as err:
                st.error(str(err))
                return
        if d.get("needs_clarification"):
            st.warning("More information is needed:")
            for q in d.get("questions", []):
                st.write("• " + str(q))
            return
        new_doc(kind, title=d.get("title", "") if kind == "notice" else "Homework Card",
                english=d.get("english", ""), urdu=d.get("urdu", ""), **extra)


def review(doc, school):
    st.header("2. Review and verify")
    st.markdown(f"**Status: {status(doc)}**")
    c1, c2, c3 = st.columns(3)
    c1.download_button("💾 Save draft (with photo)", draft_json(doc, True), f"draft_{doc['type']}_{doc['id']}.json", "application/json")
    c2.download_button("📄 Save draft (light)", draft_json(doc, False), f"draft_{doc['type']}_{doc['id']}_light.json", "application/json")
    if c3.button("🗑️ Start over"):
        st.session_state.pop("doc", None)
        st.rerun()
    left, right = st.columns([1, 1.4])
    with left:
        if doc.get("photo"):
            st.image(doc["photo"], caption="Original photo (keep comparing)")
        st.subheader("Python checks")
        for level, msg in check(doc):
            st.markdown({"ok": "🟢", "warn": "🟡", "error": "🔴"}[level] + " " + msg)
    with right:
        with st.form(f"edit{doc['id']}"):
            k = f"{doc['id']}_{doc['v']}"
            title = st.text_input("Title", doc["title"], key=f"t{k}") if doc["type"] != "homework" else doc["title"]
            cls, section, subject, due = doc["cls"], doc["section"], doc["subject"], doc["due"]
            if doc["type"] in ("datesheet", "homework"):
                a, b = st.columns(2)
                cls = a.text_input("Class", doc["cls"], key=f"c{k}")
                section = b.text_input("Section", doc["section"], key=f"s{k}")
            if doc["type"] == "homework":
                a, b = st.columns(2)
                subject = a.text_input("Subject", doc["subject"], key=f"su{k}")
                due = b.text_input("Submission date (YYYY-MM-DD)", doc["due"], key=f"d{k}")
            rows = doc["rows"]
            if doc["type"] == "datesheet":
                st.caption("Date: YYYY-MM-DD (or Monday, 11 January 2027) · Time: HH:MM or 9:00 AM. Fix every [VERIFY] using the photo.")
                df = pd.DataFrame(rows or [{"subject": "", "date": "", "start": "", "end": ""}])
                ed = st.data_editor(df, num_rows="dynamic", key=f"r{k}")
                rows = []
                for r in ed.fillna("").to_dict("records"):
                    if any(str(v).strip() for v in r.values()):
                        clean_row = {col: str(v).strip() for col, v in r.items()}
                        parsed = parse_date(clean_row.get("date", ""))
                        if parsed:
                            clean_row["date"] = parsed.isoformat()
                        rows.append(clean_row)
            label = "Notes (English)" if doc["type"] == "datesheet" else "English text"
            english = st.text_area(label, doc["english"], height=120, key=f"e{k}")
            urdu = st.text_area(label.replace("English", "Urdu"), doc["urdu"], height=120, key=f"u{k}")
            if st.form_submit_button("💾 Save and re-check", type="primary"):
                doc.update(title=title, cls=cls, section=section, subject=subject, due=due, rows=rows, english=english, urdu=urdu)
                if doc["approved"]:
                    doc["history"].append(f"{datetime.now():%Y-%m-%d %H:%M} edited - approval removed")
                doc["approved"] = False
                doc["v"] += 1  # refresh editor widgets with normalized values
                st.rerun()
        checked = st.checkbox("I compared every [VERIFY] value with the original photo.", key=f"chk{doc['id']}_{doc['v']}")
        if st.button("🟡 Remove all [VERIFY] tags", disabled=not checked):
            strip = lambda v: re.sub(re.escape(VERIFY), "", str(v), flags=re.I).strip()
            for f in ("title", "cls", "subject", "english", "urdu"):
                doc[f] = strip(doc[f])
            doc["rows"] = [{col: strip(v) for col, v in r.items()} for r in doc["rows"]]
            doc["approved"] = False
            doc["v"] += 1
            st.rerun()

    with st.expander("👁️ Preview document"):
        components.html(build_html(doc, school), height=600, scrolling=True)

    st.header("3. Approval")
    blocked = any(l == "error" for l, _ in check(doc))
    if doc["approved"]:
        st.success(f"Approved on {doc['approved_at']}")
    else:
        if blocked:
            st.error("Approval is blocked until all red checks are fixed and saved.")
        sure = st.checkbox("I compared this with the original and approve it for sharing.", disabled=blocked)
        if st.button("✅ Approve", type="primary", disabled=blocked or not sure):
            doc["approved"] = True
            doc["approved_at"] = f"{datetime.now():%Y-%m-%d %H:%M}"
            doc["history"].append(f"{doc['approved_at']} approved by admin")
            st.rerun()
    with st.expander("History"):
        for h in doc["history"]:
            st.caption(h)


def share(doc, school):
    st.header("4. Download and share on WhatsApp (manual)")
    st.info("The app cannot send WhatsApp messages. You open WhatsApp, choose the group and attach the file yourself.")
    page = build_html(doc, school, printable=True)
    st.download_button("⬇️ Download document", page, f"{doc['type']}_{doc['id']}.html", "text/html")
    st.caption("Open the downloaded file in Chrome, click 'Print / Save as PDF' (Destination: Save as PDF), then attach that PDF in WhatsApp.")
    group = st.text_input("WhatsApp group name (label only)", placeholder="Class 9 Parents Group")
    lang = st.radio("Caption language", ["English", "Urdu"], horizontal=True)
    cap = st.text_area("Caption (editable)", caption(doc, school, lang), key=f"cap{doc['id']}{lang}")
    st.code(cap, language=None)
    st.caption("Use the copy icon at the top-right of the box above to copy the caption.")
    st.link_button("💬 Open WhatsApp with caption", "https://wa.me/?text=" + quote(cap))
    if st.button("📌 Record: prepared for manual sharing"):
        st.session_state.setdefault("log", []).append(
            {"time": f"{datetime.now():%Y-%m-%d %H:%M}", "document": f"#{doc['id']} {doc['title'] or doc['subject']}",
             "group": group or "-", "status": "Prepared for manual sharing"})
    if st.session_state.get("log"):
        st.dataframe(pd.DataFrame(st.session_state.log), hide_index=True)


def main():
    st.set_page_config(page_title="SchoolNotice AI", page_icon="📣", layout="wide")
    if not login():
        return
    school = sidebar()
    st.title("📣 SchoolNotice AI")
    with st.expander("🔧 Troubleshooting: Test Groq API connection"):
        st.caption("This test does not display or share your API key.")
        if st.button("Test Groq Connection", key="test_groq_connection"):
            test_status, test_message = test_groq_connection()
            if test_status == "CONNECTED":
                st.success(test_message)
            else:
                st.error(test_message)
    with st.expander("📂 Resume a saved draft"):
        f = st.file_uploader("Draft file (.json)", type=["json"], key="draft_up")
        if f and st.button("Load draft"):
            try:
                kind, keep = parse_draft(f.getvalue().decode("utf-8"))
            except Exception:
                kind, keep = None, None
                st.error("This is not a valid draft file.")
            if kind:
                new_doc(kind, **keep)
    st.header("1. Create")
    kind = st.radio("Document type", ["datesheet", "notice", "homework"], format_func=TYPES.get, horizontal=True)
    if kind == "datesheet":
        create_datesheet()
    else:
        create_text(kind)
    doc = st.session_state.get("doc")
    if doc:
        st.divider()
        review(doc, school)
        if doc["approved"]:
            st.divider()
            share(doc, school)


if __name__ == "__main__":
    main()
