# Clara — Clear reasons before you click.

A **hybrid classical–quantum explainable fake bank transaction email detection system** implementing a complete 9-stage deterministic pipeline.

## 9-Stage Pipeline

1. **User Email Accounts** — Gmail / IMAP test account (optional; demo & manual modes work without credentials).
2. **Secure Email Integration (`email_connector.py`)** — Read-only SSL/TLS IMAP (`readonly=True`) using `BODY.PEEK[]` so messages remain untouched/unread. Credentials come strictly from `.env`.
3. **Automatic Email Monitoring (`monitor.py`)** — Background polling loop storing processed UIDs in SQLite `clara.db` so no email is scanned twice.
4. **Bank Email Identification & Preprocessing (`bank_filter.py`)** — Filters bank/transaction emails (`debited`, `credited`, `UPI`, `IMPS`, `NEFT`, `card`, `OTP`, `KYC`, `bank`, etc.), inspects and cleans HTML, strips zero-width Unicode chars, and masks account/card/OTP values before logging.
5. **Sender Verification + NLP + URL Analysis (`analyzer.py`)** — Extracts SPF/DKIM/DMARC, checks `From`/`Reply-To`/`Return-Path` mismatches, display-name spoofing, lookalike bank domains, urgency/OTP/KYC/generic-greeting cues, static URL red flags (IP host, shorteners, Punycode, `@` obfuscation, anchor-vs-`href` mismatch), hidden HTML, and risky attachments.
6. **Hybrid Intelligence Engine (`train_classical.py`, `train_quantum.py`)**
   - **Classical**: 20,000 balanced rows from `Data/CEAS_08.csv` → `XGBClassifier` (18 numeric features) + `TF-IDF + LogisticRegression` (text) → `models/classical.pkl`.
   - **Quantum**: 250 balanced rows from `Data/CEAS_08.csv` → `StandardScaler` + `PCA(n_components=4)` + `MinMaxScaler(0, pi)` → 4-qubit PennyLane VQC (`default.qubit`, `AngleEmbedding` + `StronglyEntanglingLayers`) → `models/quantum.pkl`.
7. **Explainable AI & Risk Assessment (`xai_engine.py`)** — TreeSHAP for XGBoost, exact 4-qubit Shapley + perturbation attribution for the quantum VQC, deterministic 0–100 Risk Score, `SAFE` / `SUSPICIOUS` / `FAKE` verdict, plain-English bullets, highlighted spans, and recommended action.
8. **Threat Detection & Notifications (`notifier.py`)** — Persists scans and alerts in `clara.db` and supports optional SMTP email and Telegram webhook alerts when `risk_score >= 65`.
9. **Mobile & Laptop Dashboard (`app.py`)** — Responsive Streamlit dashboard running cleanly on desktop and phone browsers via `streamlit run app.py --server.address 0.0.0.0`.

## Quick Start

```powershell
# 1. Create and activate environment (uv recommended)
uv venv .venv --python 3.12
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt

# 2. Configure optional IMAP / SMTP / Telegram settings (never commit .env!)
copy .env.example .env

# 3. Train both models on Data/CEAS_08.csv
python train_classical.py
python train_quantum.py

# 4. Launch the dashboard (laptop + phone on same Wi-Fi)
streamlit run app.py --server.address 0.0.0.0
```

Open on your laptop at `http://localhost:8501`, or on your phone using your laptop's LAN IP printed by Streamlit (`http://<LAN-IP>:8501`).

### Optional Standalone Monitor

```powershell
python monitor.py
```

### Gmail IMAP App Password Setup

1. Enable **2-Step Verification** on your dedicated Gmail test account.
2. Create an **App Password** under Google Account → Security → App passwords.
3. Put the 16-character App Password in `.env` as `IMAP_PASSWORD`. Never hardcode credentials or commit `.env`.

## Sample Test Emails (`samples/`)

- `samples/fake_debit_alert.eml` — Spoofed HDFC debit alert (SPF/DKIM/DMARC fail, Reply-To mismatch, lookalike domain, anchor-vs-`href` mismatch, hidden HTML, zero-width chars, urgency + OTP lure).
- `samples/fake_kyc_freeze.eml` — Spoofed SBI KYC freeze threat (display-name spoofing, IP/shortener/Punycode URLs, harmless dummy `KYC_Update_Form.pdf.exe` attachment stub).
- `samples/legit_bank_alert.eml` — Legitimate HDFC transaction alert (official domain, SPF/DKIM/DMARC pass, masked account, calm factual tone).

## Security Guardrails

- Zero hardcoded email passwords or API tokens (`.env` only).
- Read-only IMAP using `BODY.PEEK[]`.
- Zero live HTTP requests to extracted URLs; URLs are rendered strictly as unclickable text.
- Untrusted email bodies are HTML-escaped (`html.escape`) before injecting highlight `<mark>` tags.
- Account, card, and inline OTP/PIN/CVV digits are masked before logging or DB preview storage.
- 100% deterministic Python + ML risk scoring (no LLM calls).
