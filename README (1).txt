Clariq AI — Smart School & Organization Management
=================================================

1. Setup & Secrets (Groq API Key: gsk_...)
-------------------------------------------
Configure Streamlit Secrets (`.streamlit/secrets.toml` or Streamlit Cloud):

    GROQ_API_KEY = "gsk_your_actual_groq_api_key_here"
    APP_PASSWORD = "your-admin-password"
    CLARIQ_AUTH_MODE = "local"   # use "production" for public deployments
    SCHOOL_NAME = "Clariq Academy"
    SCHOOL_ADDRESS = ""
    SCHOOL_PHONE = ""
    GROQ_TEXT_MODEL = "qwen/qwen3.8-27b"
    GROQ_VISION_MODEL = "qwen/qwen3.8-27b"

2. Install & Run
----------------
    pip install -r requirements.txt
    streamlit run clariq_app.py

3. Database Backup & Migration Safety
-------------------------------------
- On startup, `init_db()` automatically copies any existing SQLite DB into
  `backups/<name>_pre_init_<timestamp>.db` before running additive migrations.
- Existing tables, users, and documents are never dropped or overwritten.

4. Key Upgrades Included
------------------------
- Rebranded to Clariq AI ("Smart School & Organization Management") with blue/white UI.
- First-admin passwordless bootstrap in trusted local mode + persistent DB sessions.
- Admin Dashboard with KPIs, Recent Activities, User Management, and Grading Settings.
- Student Marksheet module (AI extraction + manual entry, zero-division guard, percentage,
  Pass/Fail, configurable grades, class stats).
- Separate Organization Management for Billing, Invoice, Payment Receipt, Official Notice,
  Quotation, and Purchase Order.
- Date validation fix supporting "Monday, 11 January 2027", "11 January 2027", and
  "2027-01-11" with weekday mismatch detection and YYYY-MM-DD normalization.
