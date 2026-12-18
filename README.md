# SpringBridge AI – Indian Sign Language Recognition System

The Next.js client sends a recorded video or a window of live JPEG frames to FastAPI. MediaPipe extracts landmarks. The CNN + BiLSTM recognizes 22 signs, and the greeting router adds **Hi / Hello** and **How are you?**. Hi and Hello share a label. Unknown signs and insufficient observations can produce no text. The system recognizes isolated signs and does not translate continuous sentences or generate sign videos.

## Local setup on Windows

Use Python 3.12, uv, Node.js 22.22.2+ or 24 LTS, npm and a recent browser. Run these PowerShell commands in a new checkout. The first install needs internet access for packages and the verified MediaPipe lite pose asset. A GPU is optional.

~~~powershell
git clone https://github.com/niranjan453/SignBridge-AI.git
Set-Location SignBridge-AI
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r backend/requirements.txt
.venv/Scripts/python.exe ml/prepare_pose.py
.venv/Scripts/python.exe -c "from pathlib import Path; import secrets; p=Path('backend/.env'); p.open('x').write(Path('backend/.env.example').read_text().replace('replace-with-random-secret',secrets.token_hex(48)))"
Set-Location ml
../.venv/Scripts/python.exe -m uvicorn app.main:app --app-dir ../backend --host 127.0.0.1 --port 8100 --ws websockets --ws-max-size 524288 --ws-max-queue 30
~~~

Start the API **from ml** so relative model paths resolve. The environment command creates a new local file and refuses to overwrite an existing one. SQLite tables are created in backend/local.sqlite on startup. Keep this file and backend/.env private. The existing Alembic schema is unchanged. Use a separate database for tests.

In a second terminal at the repository root run

~~~powershell
Set-Location frontend
Copy-Item .env.example .env.local
npm.cmd ci
npm.cmd run build
npm.cmd run start -- --hostname 127.0.0.1 --port 3100
~~~

Open [the client](http://127.0.0.1:3100) and [API readiness](http://127.0.0.1:8100/api/v1/ready). The readiness response includes the database status, device and vocabulary. If you change ports, update backend CORS_ORIGINS and frontend NEXT_PUBLIC_API_URL before building. For live input allow camera access on localhost. Guest history stays in the browser. Signed-in users can disable history in settings.

## Runtime and integrity

The active routes are in backend/app/spring.py. POST /api/v1/translations/sign-to-text accepts raw video bytes up to 100 MiB. The live endpoint is /api/v1/ws/sign-recognition. It accepts a start message followed by binary JPEG frames and uses 24-frame windows. See [API documentation](http://127.0.0.1:8100/docs).

ml/vision.py samples frames and encodes landmarks. ml/net.py defines the network. ml/models/config.json stores normalization, labels and thresholds. ml/inference.py and ml/greeting.py check SHA-256 before loading springbridge_final.pt, router.pt and pose.joblib. Load only trusted artifacts. All three are ordinary Git files. Historical workflow files and mock services are outside the active recognition path.

## Verification

Run from the root after installation. The backend tests use temporary SQLite databases by default. Leave TEST_DATABASE_URL unset.

~~~powershell
npm.cmd --prefix frontend run lint
$env:PYTHONPATH = "$PWD/backend;$PWD/ml"
Set-Location ml
../.venv/Scripts/python.exe -m pytest -q -rs ../backend/tests
Set-Location ..
~~~

Private clips and evaluation manifests are excluded. Set SPRING_FIXTURES to their absolute parent directory before pytest to enable the Bird fixture tests. Retired speech, mock endpoint and old socket protocol tests are marked as skipped. Historical unit tests do not select the runtime.

With both local servers running and the private fixtures available, run the following from the root. Browser tests require Microsoft Edge and Playwright. They create a temporary account and replay recorded media through the browser camera interface.

~~~powershell
npm.cmd install --prefix temp/qa --no-save playwright
$env:NODE_PATH = "$PWD/temp/qa/node_modules"
node tests/browser.cjs
.venv/Scripts/python.exe tests/regression.py
~~~

The browser suite needs demo_samples/Bird_0.mp4, greetings/clips/MVI_0029.MOV, greetings/clips/MVI_0033.MOV and temp/unsupported.mp4. The regression runner reads reports/Complete_ML_Documentation/Raw_Evaluation_Data/uploads.json and its referenced clips. It checks clip hashes, recognition status and text against prior outputs. Agreement measures regression stability, not accuracy. Use TEST_UI and TEST_API for custom local URLs. Test physical camera behavior separately.
