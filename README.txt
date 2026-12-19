SchoolNotice AI - README (Groq API Setup & Fixes)
=================================================

1. Groq API Key (gsk_...)
------------------------
This app uses Groq exclusively via the official `groq` Python SDK.
Your Groq API key must start with `gsk_`.

Add these keys in Streamlit Secrets (`.streamlit/secrets.toml` locally or
Streamlit Community Cloud -> App Settings -> Secrets):

    APP_PASSWORD = "your-admin-password"
    GROQ_API_KEY = "gsk_your_actual_groq_api_key_here"
    SCHOOL_NAME = "My School"
    SCHOOL_ADDRESS = "Street / City"
    SCHOOL_PHONE = "0300-0000000"

    # Optional model overrides:
    GROQ_TEXT_MODEL = "qwen/qwen3.8-27b"
    GROQ_VISION_MODEL = "qwen/qwen3.8-27b"

2. Install & Run
----------------
    pip install streamlit groq pillow pandas
    streamlit run SchoolNotice_app_refined.py

3. Fixes Applied in This Version
--------------------------------
- Date parsing (`parse_date`): Now supports weekday prefixes such as
  "Monday, 11 January 2027" in addition to YYYY-MM-DD, DD-MM-YYYY, DD/MM/YYYY,
  and named-month formats.
- Time parsing (`parse_time`): Handles None/empty safely and supports %I%p.
- Safe dictionary access in `check()`, `build_html()`, and `caption()`: Prevents
  KeyError / AttributeError on missing or malformed draft fields.
- Editor refresh (`doc["v"] += 1` on Save): Keeps `st.data_editor` in sync after
  date normalization.
- Light & full drafts: Added a lightweight draft export option alongside full
  photo drafts, and normalized loaded draft images.
- JSON extraction: Handles markdown code fences and multiple JSON blocks more
  reliably, with `max_tokens=4096` for longer datesheets.
- Groq key check: Validates `gsk_` prefix in `test_groq_connection()` without
  exposing the secret.
- WhatsApp caption cap: Trims overly long captions to avoid URL truncation.
