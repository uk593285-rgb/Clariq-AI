SCHOOLNOTICE AI - DEPLOYMENT GUIDE
===================================

FILES TO PUT IN YOUR GITHUB REPOSITORY ROOT
-------------------------------------------
1. app.py (use the downloaded SchoolNotice_app_refined.py and rename it app.py)
2. requirements.txt (use SchoolNotice_requirements.txt and rename it requirements.txt)

GROQ MODEL UPDATE
-----------------
The app now uses qwen/qwen3.8-27b for BOTH text generation and datesheet
photo reading. Groq currently documents this model for text, images and JSON.
The older model IDs in the original file have been shut down.

STREAMLIT CLOUD SECRETS
-----------------------
Open your app's Settings > Secrets and add these values (replace the example
key and password with your own private values):

GROQ_API_KEY = "YOUR_REAL_GROQ_API_KEY"
APP_PASSWORD = "YOUR_PRIVATE_ADMIN_PASSWORD"
GROQ_TEXT_MODEL = "qwen/qwen3.8-27b"
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"

Optional:
SCHOOL_NAME = "Your School Name"
SCHOOL_ADDRESS = "Your School Address"
SCHOOL_PHONE = "Your School Phone"

Do not paste the example text literally. Use your real API key and choose
your own password. Keep the key ONLY in Streamlit Secrets. Never put it in
app.py, GitHub, screenshots, WhatsApp, or public messages.

GROQ KEY TYPE AND PERMISSIONS
-----------------------------
The supplied screenshot shows key type "Groq Build" and "All permissions"
selected. That is suitable for a general API key. The Agents / Cursor CLI
and SDK permission items are not the model selector.

Model access can separately be restricted at Groq project or organization
level. If the app shows a 403 / permission error, allow qwen/qwen3.8-27b
in the selected project's model permissions.

DEPLOYMENT STEPS
----------------
1. Upload both files to the ROOT of your GitHub repository.
2. Rename them exactly app.py and requirements.txt in GitHub.
3. In Streamlit Cloud, make sure Main file path is app.py.
4. Save Secrets as shown above, then reboot / wait for the app to restart.
5. Log in using APP_PASSWORD.
6. Expand "Troubleshooting: Test Groq API connection".
7. Click "Test Groq Connection".
8. If it says Connected, test a simple notice first, then a clear datesheet photo.

ERROR GUIDE
-----------
MISSING_KEY: GROQ_API_KEY is missing from Streamlit Secrets.
AUTH_ERROR: Groq did not accept the key; replace it with a newly created key.
PERMISSION_ERROR: Check qwen/qwen3.8-27b access in project/org model permissions.
RATE_LIMIT: Wait and try again later.
MODEL_ERROR: Check the model ID in Streamlit Secrets.
OTHER_ERROR: Open Streamlit Cloud Logs and inspect the technical error.

The connection test never displays the API key. Never share the key with anyone.

APP NOTES
---------
- Datesheet extraction must be checked against the original photo.
- Human verification and approval are still required.
- WhatsApp sharing is manual; the app does not send messages automatically.
