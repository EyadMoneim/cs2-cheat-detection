# CS2 Intelligence Lab — Hybrid Deployment Guide

This application uses a deliberately hybrid academic demo architecture:

```text
Browser
  │
  ▼  HTTPS (Static React/Vite SPA)
Vercel Frontend
  │
  │  HTTPS REST API (VITE_API_BASE_URL)
  ▼
Cloudflare Tunnel (cloudflared)
  │
  ▼  HTTP 127.0.0.1:8000
Local FastAPI Backend (Windows)
  │
  ▼
Approved Stage 03 Feature Extractor + Saved scikit-learn Pipelines
```

---

## Step 1: Configure & Run the Local FastAPI Backend

1. From the project root (`d:\UNI\Fifth Semester\ML\Project`), ensure backend dependencies are installed in `.venv`:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
   ```
2. Create `backend/.env` from `backend/.env.example`:
   ```powershell
   Copy-Item backend\.env.example backend\.env
   ```
3. Edit `backend/.env` to include both your local Vite origin and your Vercel production URL (once known):
   ```dotenv
   CS2_LAB_CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,https://YOUR-PROJECT.vercel.app
   CS2_LAB_CORS_ORIGIN_REGEX=
   CS2_LAB_MAX_UPLOAD_BYTES=5242880
   CS2_LAB_HOST=127.0.0.1
   CS2_LAB_PORT=8000
   ```
4. Start the local FastAPI server (binds strictly to `127.0.0.1` so only local processes and Cloudflare Tunnel can reach it):
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
5. Verify locally:
   ```powershell
   Invoke-RestMethod http://127.0.0.1:8000/api/health
   ```

---

## Step 2: Expose the Local Backend with Cloudflare Tunnel

Install `cloudflared` on Windows (if not already installed):
```powershell
winget install --id Cloudflare.cloudflared
```

### Option A — Quick Tunnel (Fastest for a Live University Presentation / TA Demo)
No domain purchase required; generates an ephemeral `https://<random>.trycloudflare.com` URL:
```powershell
cloudflared tunnel --url http://127.0.0.1:8000
```
Copy the printed `https://<something>.trycloudflare.com` URL (no trailing slash). Note that Quick Tunnel URLs change each time you restart `cloudflared`, so you will need to update `VITE_API_BASE_URL` in Vercel and trigger a redeploy if you restart it.

### Option B — Named Persistent Tunnel (Recommended if You Own a Cloudflare Domain)
1. Authenticate once:
   ```powershell
   cloudflared tunnel login
   ```
2. Create a named tunnel:
   ```powershell
   cloudflared tunnel create cs2-intelligence-lab
   ```
3. Map a DNS hostname (e.g., `api.yourdomain.com`):
   ```powershell
   cloudflared tunnel route dns cs2-intelligence-lab api.yourdomain.com
   ```
4. Run the tunnel pointing to your local backend:
   ```powershell
   cloudflared tunnel run --url http://127.0.0.1:8000 cs2-intelligence-lab
   ```
Your stable backend URL is `https://api.yourdomain.com`.

---

## Step 3: Deploy the React/Vite Frontend to Vercel

1. Push your repository to GitHub (when ready).
2. Open [Vercel](https://vercel.com) → **Add New Project** → import your GitHub repository.
3. Configure **Project Settings**:
   - **Root Directory:** `frontend`
   - **Framework Preset:** `Vite`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
4. Add the Environment Variable under **Settings → Environment Variables**:
   - **Name:** `VITE_API_BASE_URL`
   - **Value:** Your Cloudflare Tunnel HTTPS URL (e.g., `https://api.yourdomain.com` or `https://<random>.trycloudflare.com` — **no trailing slash**).
   - Never store secrets in `VITE_*` variables; Vite embeds them into client-side JavaScript.
5. Click **Deploy**. Note the assigned production URL (e.g., `https://cs2-intelligence-lab.vercel.app`).
6. `frontend/vercel.json` is already configured with SPA fallback rewrites so direct navigation to `/analyze`, `/evaluation`, and `/history` works cleanly.

---

## Step 4: Finalize CORS on Your Local Backend

1. Open `backend/.env` and add your exact Vercel production URL to `CS2_LAB_CORS_ORIGINS`:
   ```dotenv
   CS2_LAB_CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,https://cs2-intelligence-lab.vercel.app
   ```
   (If you also use Vercel Preview URLs, set `CS2_LAB_CORS_ORIGIN_REGEX` to a strict regex matching only your project slug, never `*`.)
2. Restart `uvicorn` so the updated CORS allowlist takes effect.

---

## Step 5: Verify End-to-End Flow

1. Open your Vercel frontend URL in a browser.
2. Confirm the sidebar status pill shows **Backend Connected** and **RBF SVM · Ready** with live latency in milliseconds.
3. Verify **Overview Dashboard** loads real `29,597` window counts and Stage 05 test metrics (`93.32%` AP, `86.43%` ROC-AUC).
4. Open **Analyze Window**, drop a real CS2CD `.parquet` file from your local dataset, click **Validate Schema Only**, then click **Analyze Window (RBF SVM)**. Confirm the signed `decision_function` margin, window telemetry, and SHA-256 provenance match.
5. Open **Model Evaluation** and verify that Official RBF SVM shows Frozen Test + Validation while Bonus Random Forest shows Validation Only (Test Locked) and its Top-20 feature importance chart.
6. Open **Analysis History** and verify the prediction summary was recorded locally.
7. Stop `cloudflared` (or `uvicorn`) briefly and verify the UI cleanly transitions to **Backend Offline** without fabricating mock metrics.

---

## Security & Operational Notes

- **CORS is browser-enforced only:** It does not act as authentication. Keep `cloudflared` running only while demonstrating or testing unless you place Cloudflare Access in front of the tunnel.
- **No arbitrary file exposure:** The backend loads only the two verified `.joblib` pipelines and serves only statically whitelisted evaluation PNGs.
- **Upload protection:** Uploads are checked for `.parquet` extension, bounded to 5 MB during streaming read, and validated strictly against the 256×44 float32 Stage 03 schema before inference.
