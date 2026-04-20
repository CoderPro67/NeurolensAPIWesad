# WESAD Stress API — Render Deployment Guide

> **Status:** Production-ready  
> **Deploy target:** Render Web Service (Docker runtime)  
> **Repo type:** Public or Private GitHub repo  

---

## Table of Contents

1. [Pre-deployment Checklist](#1-pre-deployment-checklist)
2. [Push to GitHub](#2-push-to-github)
3. [Deploy on Render — Step by Step](#3-deploy-on-render--step-by-step)
4. [Environment Variables](#4-environment-variables)
5. [First Deploy — What to Expect](#5-first-deploy--what-to-expect)
6. [Using the Live API URL](#6-using-the-live-api-url)
   - [Health Check](#61-health-check)
   - [Single Prediction](#62-single-prediction)
   - [Batch Prediction](#63-batch-prediction)
   - [Interactive Swagger Docs](#64-interactive-swagger-docs)
7. [Calling the API from Python](#7-calling-the-api-from-python)
8. [Calling the API from JavaScript / React / Next.js](#8-calling-the-api-from-javascript--react--nextjs)
9. [Response Schema Reference](#9-response-schema-reference)
10. [CORS & Frontend Integration](#10-cors--frontend-integration)
11. [Troubleshooting Render Deployments](#11-troubleshooting-render-deployments)
12. [Re-deploying After Code Changes](#12-re-deploying-after-code-changes)

---

## 1. Pre-deployment Checklist

Before pushing, verify every file is in place:

```
backendwesadapi/
├── Dockerfile               ✅ required
├── .dockerignore            ✅ required
├── requirements.txt         ✅ required
└── app/
    ├── __init__.py          ✅ required
    ├── main.py              ✅ required
    └── model/
        ├── __init__.py      ✅ required
        ├── cnn_lstm_stress.py   ✅ required
        ├── norm_mean.npy        ✅ required
        ├── norm_std.npy         ✅ required
        └── wesad_model/         ✅ required (entire directory)
            ├── data.pkl
            ├── byteorder
            ├── version
            ├── data/  (0…40)
            └── .data/
```

Run local smoke test one final time:

```bash
# Terminal 1
uvicorn app.main:app --host 0.0.0.0 --port 10000

# Terminal 2
python local_test.py
# → ✅ All tests passed!
```

---

## 2. Push to GitHub

```bash
cd /home/aryan/Documents/Projects/backendwesadapi

git init                          # skip if repo already exists
git add .
git commit -m "feat: production FastAPI WESAD stress detection API"

# Create a new repo on github.com first, then:
git remote add origin https://github.com/<your-username>/backendwesadapi.git
git branch -M main
git push -u origin main
```

> **Important:** The `wesad_model/` folder (binary weights) must be committed.  
> Do NOT add `wesad_model/` or `*.npy` to `.gitignore`.

---

## 3. Deploy on Render — Step by Step

### Step 1 — Create account
Go to **[render.com](https://render.com)** → Sign up / Log in.

### Step 2 — New Web Service
Click **"New +"** → **"Web Service"**

### Step 3 — Connect repository
- Select **"Build and deploy from a Git repository"**
- Click **"Connect GitHub"** and authorize Render
- Search for and select your `backendwesadapi` repo

### Step 4 — Configure the service

| Field | Value |
|-------|-------|
| **Name** | `wesad-stress-api` (or any name) |
| **Region** | Oregon (US West) — lowest latency from PyTorch CDN |
| **Branch** | `main` |
| **Runtime** | **Docker** ← critical, NOT Python |
| **Dockerfile Path** | `./Dockerfile` (auto-detected) |
| **Instance Type** | `Free` (512 MB RAM, CPU only) — works for this model |

> **Do NOT select "Python" as the runtime.** Select **Docker** — Render will use your `Dockerfile` directly.

### Step 5 — Port setting
Render automatically reads the `PORT` environment variable.  
Your Dockerfile already sets `PORT=10000` as default, but Render will override it.  
**No manual port configuration needed.**

### Step 6 — Click "Create Web Service"
Render will:
1. Clone your repo
2. Build the Docker image (~5–10 min first time due to PyTorch download)
3. Start the container
4. Route traffic to your URL

---

## 4. Environment Variables

No environment variables are required for basic deployment.  
These are set automatically or have safe defaults:

| Variable | Set By | Value |
|----------|--------|-------|
| `PORT` | Render (injected) | Dynamic (e.g. `10000`) |
| `PYTHONUNBUFFERED` | Dockerfile | `1` |
| `PYTHONDONTWRITEBYTECODE` | Dockerfile | `1` |

If you want to add optional variables (e.g. an API key for auth in the future), go to:  
**Render Dashboard → Your Service → Environment → Add Environment Variable**

---

## 5. First Deploy — What to Expect

### Build logs (normal)
```
==> Cloning from https://github.com/...
==> Detecting runtime...
==> Building Docker image...
Step 1/10 : FROM python:3.10-slim
Step 4/10 : RUN pip install torch==2.3.1 --index-url https://...
    Downloading torch-2.3.1-...whl (190 MB)    ← takes ~3-5 min
...
Step 8/10 : COPY app/ ./app/
Step 9/10 : EXPOSE 10000
Step 10/10 : CMD uvicorn app.main:app ...
==> Build successful 🎉
```

### Runtime logs (normal)
```
INFO:     Started server process [1]
INFO:     Waiting for application startup.
2026-04-20 | INFO | wesad-api | Loading normalization arrays …
2026-04-20 | INFO | wesad-api | Instantiating StressCNNLSTM …
2026-04-20 | INFO | wesad-api | Loading model weights from: /srv/app/model/wesad_model
2026-04-20 | INFO | wesad-api |   Checkpoint is a directory; re-zipping in memory …
2026-04-20 | INFO | wesad-api | ✅ Model ready (eval mode, CPU inference)
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:10000
```

### Your live URL
Once deployed, Render assigns a URL like:
```
https://wesad-stress-api.onrender.com
```
Find it in: **Render Dashboard → Your Service → top of page**

> **Free tier note:** Free Render services spin down after 15 minutes of inactivity.  
> The first request after a cold start may take **30–60 seconds** (model re-loads).  
> Subsequent requests are fast (~100–500ms).

---

## 6. Using the Live API URL

Replace `https://wesad-stress-api.onrender.com` with your actual Render URL in all examples below.

---

### 6.1 Health Check

```bash
curl https://wesad-stress-api.onrender.com/health
```

**Response:**
```json
{
  "status": "ok",
  "model_loaded": true
}
```

---

### 6.2 Single Prediction

`POST /predict`

**Input shape:** `(6, 3840)` channel-major **OR** `(3840, 6)` time-major — both accepted.

```bash
# Using a pre-saved JSON file (recommended for large arrays)
curl -X POST https://wesad-stress-api.onrender.com/predict \
  -H "Content-Type: application/json" \
  --data-binary @payload.json
```

**Request body structure:**
```json
{
  "data": [
    [ /* 3840 float values — channel 0 (ECG) */ ],
    [ /* 3840 float values — channel 1 (EDA) */ ],
    [ /* 3840 float values — channel 2 (EMG) */ ],
    [ /* 3840 float values — channel 3 (Respiration) */ ],
    [ /* 3840 float values — channel 4 (BVP/Temp) */ ],
    [ /* 3840 float values — channel 5 (ACC) */ ]
  ]
}
```

**Response:**
```json
{
  "prediction": "stress",
  "class_id": 1,
  "confidence": 0.847621,
  "probabilities": {
    "baseline":   0.062134,
    "stress":     0.847621,
    "amusement":  0.051203,
    "meditation": 0.039042
  }
}
```

| Field | Type | Description |
|-------|------|-------------|
| `prediction` | string | Predicted class name |
| `class_id` | int | `0`=baseline, `1`=stress, `2`=amusement, `3`=meditation |
| `confidence` | float | Softmax probability of the predicted class (0.0–1.0) |
| `probabilities` | object | Full softmax distribution across all 4 classes |

---

### 6.3 Batch Prediction

`POST /predict/batch`

Send multiple windows in a single API call (more efficient than N separate requests).

```bash
curl -X POST https://wesad-stress-api.onrender.com/predict/batch \
  -H "Content-Type: application/json" \
  --data-binary @batch_payload.json
```

**Request body:**
```json
{
  "data": [
    [ [/* channel 0 */], [/* channel 1 */], ... ],
    [ [/* channel 0 */], [/* channel 1 */], ... ]
  ]
}
```

**Response:**
```json
{
  "count": 2,
  "results": [
    {
      "prediction": "stress",
      "class_id": 1,
      "confidence": 0.812,
      "probabilities": { "baseline": 0.08, "stress": 0.812, "amusement": 0.06, "meditation": 0.048 }
    },
    {
      "prediction": "baseline",
      "class_id": 0,
      "confidence": 0.743,
      "probabilities": { "baseline": 0.743, "stress": 0.112, "amusement": 0.09, "meditation": 0.055 }
    }
  ]
}
```

---

### 6.4 Interactive Swagger Docs

Visit in your browser:
```
https://wesad-stress-api.onrender.com/docs
```
This gives you a full interactive UI to test all endpoints — no `curl` needed.

ReDoc (alternative):
```
https://wesad-stress-api.onrender.com/redoc
```

---

## 7. Calling the API from Python

```python
import requests
import numpy as np

RENDER_URL = "https://wesad-stress-api.onrender.com"  # ← replace with your URL

def predict_stress(sensor_window: np.ndarray) -> dict:
    """
    Parameters
    ----------
    sensor_window : np.ndarray
        Shape: (6, 3840) channel-major  OR  (3840, 6) time-major.
        dtype: float32 or float64 (both accepted).

    Returns
    -------
    dict with keys: prediction, class_id, confidence, probabilities
    """
    payload = {"data": sensor_window.tolist()}
    response = requests.post(f"{RENDER_URL}/predict", json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


def predict_stress_batch(windows: list[np.ndarray]) -> list[dict]:
    """
    Parameters
    ----------
    windows : list of np.ndarray, each shape (6, 3840) or (3840, 6)

    Returns
    -------
    list of prediction dicts
    """
    payload = {"data": [w.tolist() for w in windows]}
    response = requests.post(f"{RENDER_URL}/predict/batch", json=payload, timeout=120)
    response.raise_for_status()
    return response.json()["results"]


# --- Example usage ---
if __name__ == "__main__":
    # Simulate one 5.5-second sensor window (channel-major format)
    dummy_window = np.random.randn(6, 3840).astype(np.float32)

    result = predict_stress(dummy_window)
    print(f"Prediction : {result['prediction']}")
    print(f"Class ID   : {result['class_id']}")
    print(f"Confidence : {result['confidence']:.4f}")
    print(f"All probs  : {result['probabilities']}")

    # Batch example
    batch_results = predict_stress_batch([dummy_window, dummy_window])
    for i, r in enumerate(batch_results):
        print(f"Window {i}: {r['prediction']} ({r['confidence']:.4f})")
```

---

## 8. Calling the API from JavaScript / React / Next.js

### Vanilla fetch (browser or Node)

```javascript
const RENDER_URL = "https://wesad-stress-api.onrender.com"; // ← replace

async function predictStress(sensorWindow) {
  /**
   * sensorWindow: number[][]  shape (6, 3840) or (3840, 6)
   */
  const response = await fetch(`${RENDER_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ data: sensorWindow }),
  });

  if (!response.ok) {
    const error = await response.json();
    throw new Error(`API error ${response.status}: ${JSON.stringify(error)}`);
  }

  return response.json();
  // Returns: { prediction, class_id, confidence, probabilities }
}

// Example
const window6x3840 = Array.from({ length: 6 }, () =>
  Array.from({ length: 3840 }, () => Math.random() - 0.5)
);

predictStress(window6x3840).then((result) => {
  console.log("Prediction:", result.prediction);
  console.log("Confidence:", result.confidence);
  console.log("All probs:", result.probabilities);
});
```

### Next.js API route (server-side proxy — recommended to hide URL)

```javascript
// app/api/predict/route.js  (Next.js 13+ App Router)
export async function POST(request) {
  const body = await request.json();

  const res = await fetch(`${process.env.WESAD_API_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  const data = await res.json();
  return Response.json(data, { status: res.status });
}
```

Set in your Next.js `.env.local`:
```
WESAD_API_URL=https://wesad-stress-api.onrender.com
```

### Axios (React / Node)

```javascript
import axios from "axios";

const api = axios.create({
  baseURL: "https://wesad-stress-api.onrender.com",
  timeout: 60000,
  headers: { "Content-Type": "application/json" },
});

// Single prediction
const { data } = await api.post("/predict", { data: sensorWindow });
console.log(data.prediction, data.confidence);

// Batch prediction
const { data: batchData } = await api.post("/predict/batch", {
  data: [window1, window2, window3],
});
console.log(batchData.results);  // array of prediction objects
```

---

## 9. Response Schema Reference

### `PredictResponse` (single window)

```typescript
interface PredictResponse {
  prediction:    "baseline" | "stress" | "amusement" | "meditation";
  class_id:      0 | 1 | 2 | 3;
  confidence:    number;   // 0.0 – 1.0, softmax prob of predicted class
  probabilities: {
    baseline:   number;
    stress:     number;
    amusement:  number;
    meditation: number;
  };
}
```

### `BatchPredictResponse`

```typescript
interface BatchPredictResponse {
  count:   number;
  results: PredictResponse[];
}
```

### `HealthResponse`

```typescript
interface HealthResponse {
  status:       "ok";
  model_loaded: boolean;
}
```

### Error responses

| HTTP Code | When |
|-----------|------|
| `422 Unprocessable Entity` | Input shape invalid (not `(6,3840)` or `(3840,6)`) |
| `400 Bad Request` | Empty data, mismatched row lengths, or batch window shape error |
| `503 Service Unavailable` | Model not yet loaded (transient, retry in seconds) |
| `500 Internal Server Error` | Unexpected inference failure (check Render logs) |

---

## 10. CORS & Frontend Integration

CORS is already fully open (`allow_origins=["*"]`), so any frontend domain can call the API directly.

To restrict to your frontend domain only (recommended for production), update `main.py`:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://your-frontend.vercel.app",
        "http://localhost:3000",          # local dev
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
```

Then redeploy.

---

## 11. Troubleshooting Render Deployments

### Build fails: `torch` download times out
Render has a 20-minute build timeout on free tier. The PyTorch CPU wheel is ~190 MB and usually fits.  
**Fix:** Retry the deploy — CDN timeouts are transient.

### `Address already in use`
Render only runs one container instance. This only happens locally if another uvicorn is running.  
```bash
pkill -f "uvicorn app.main"
```

### Model not found at startup
Verify `wesad_model/` was committed to git:
```bash
git ls-files app/model/wesad_model/ | head -10
```
If empty, the folder was gitignored. Add it:
```bash
git add -f app/model/wesad_model/
git commit -m "fix: include model weights"
git push
```

### 502 Bad Gateway immediately after deploy
The service is still starting (model load takes ~5s). Wait 30s and retry.

### Cold start is slow (30–60s)
This is expected on Render's free tier — the container is spun down after 15 min of inactivity.  
**Fix (optional):** Upgrade to Render's Starter plan ($7/mo) to keep the service always-on.  
Or add a cron job / UptimeRobot ping to keep it warm:
```
https://wesad-stress-api.onrender.com/health
```
Ping every 10 minutes.

### `RuntimeError: size mismatch` on startup
The `NUM_CLASSES` constant in `main.py` doesn't match the checkpoint.  
The correct value for this checkpoint is `NUM_CLASSES = 4`.  
Do not change the `StressCNNLSTM` init without retraining the model.

---

## 12. Re-deploying After Code Changes

Render auto-deploys on every push to `main` if you enabled **Auto-Deploy** (it's on by default).

```bash
# Make your changes to app/main.py, then:
git add app/main.py
git commit -m "fix: update preprocessing"
git push origin main
# → Render starts a new build automatically
```

To manually trigger a deploy without a code change:  
**Render Dashboard → Your Service → "Manual Deploy" → "Deploy latest commit"**

---

## Quick Reference Card

```
Base URL:   https://wesad-stress-api.onrender.com

GET  /health            → {"status":"ok","model_loaded":true}
POST /predict           → single window  (6,3840) or (3840,6)
POST /predict/batch     → list of windows
GET  /docs              → Swagger interactive UI
GET  /redoc             → ReDoc UI

Input dtype:   float32 or float64 (auto-converted)
Input layout:  channel-major (6,3840) OR time-major (3840,6) — auto-detected
Output labels: baseline(0)  stress(1)  amusement(2)  meditation(3)
```

---

*Generated for the `backendwesadapi` project — WESAD CNN-LSTM Stress Detection API.*
