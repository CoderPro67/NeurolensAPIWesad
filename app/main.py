"""
WESAD Stress Detection API
==========================
Production-ready FastAPI backend for the CNN-LSTM stress detection model
trained on the WESAD (Wearable Stress and Affect Detection) dataset.

Deployment target: Render (Docker image)
Author: backendwesadapi
"""

import io
import logging
import os
import sys
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, field_validator

# ---------------------------------------------------------------------------
# Logging — structured, visible in Render log stream
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("wesad-api")

# ---------------------------------------------------------------------------
# Paths — resolved relative to this file so they work inside Docker too
# ---------------------------------------------------------------------------
MODEL_DIR = Path(__file__).parent / "model"
MODEL_WEIGHTS_PATH = MODEL_DIR / "wesad_model"
NORM_MEAN_PATH = MODEL_DIR / "norm_mean.npy"
NORM_STD_PATH = MODEL_DIR / "norm_std.npy"

# ---------------------------------------------------------------------------
# Expected tensor dimensions
# ---------------------------------------------------------------------------
NUM_CHANNELS = 6       # Physiological signal streams
WINDOW_SIZE = 3840     # Time-steps per window (~5.5 s at 700 Hz)
# The saved checkpoint was trained with 4 WESAD protocol classes:
#   0 = baseline, 1 = stress, 2 = amusement, 3 = meditation
NUM_CLASSES = 4
CLASS_LABELS = {0: "baseline", 1: "stress", 2: "amusement", 3: "meditation"}

# ---------------------------------------------------------------------------
# Global singletons — loaded ONCE at startup, reused across requests
# ---------------------------------------------------------------------------
_model: torch.nn.Module = None
_norm_mean: np.ndarray = None   # shape (1, 1, 6)  broadcastable
_norm_std: np.ndarray = None    # shape (1, 1, 6)


def _zip_checkpoint_dir(checkpoint_dir: Path) -> io.BytesIO:
    """
    PyTorch saves checkpoints as a zip file, but the wesad_model directory
    is the *extracted* contents of that zip.  torch.load() needs a file-like
    object, so we re-zip the directory into an in-memory BytesIO buffer.

    PyTorch's zip format stores every file under an 'archive/' prefix:
        archive/data.pkl
        archive/data/0  … archive/data/40
        archive/byteorder
        archive/version
        archive/.data/serialization_id
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for file_path in sorted(checkpoint_dir.rglob("*")):
            if file_path.is_file():
                # Map  wesad_model/<rest>  →  archive/<rest>
                arcname = "archive/" + str(file_path.relative_to(checkpoint_dir))
                zf.write(file_path, arcname)
    buf.seek(0)
    return buf


def _load_artifacts() -> None:
    """
    Load model weights and normalization arrays into module-level globals.
    Called exactly once during the application lifespan startup hook.
    """
    global _model, _norm_mean, _norm_std

    # --- Import model class (lives inside the app/model package) ---
    from app.model.cnn_lstm_stress import StressCNNLSTM  # noqa: PLC0415

    logger.info("Loading normalization arrays …")
    _norm_mean = np.load(NORM_MEAN_PATH).astype(np.float32)   # (1, 1, 6)
    _norm_std  = np.load(NORM_STD_PATH).astype(np.float32)    # (1, 1, 6)
    logger.info("  norm_mean shape: %s  norm_std shape: %s", _norm_mean.shape, _norm_std.shape)

    logger.info("Instantiating StressCNNLSTM …")
    _model = StressCNNLSTM(input_channels=NUM_CHANNELS, num_classes=NUM_CLASSES)

    logger.info("Loading model weights from: %s", MODEL_WEIGHTS_PATH)
    if MODEL_WEIGHTS_PATH.is_dir():
        # Checkpoint was stored as an extracted directory — re-zip in memory
        logger.info("  Checkpoint is a directory; re-zipping in memory …")
        checkpoint_buf = _zip_checkpoint_dir(MODEL_WEIGHTS_PATH)
        state_dict = torch.load(checkpoint_buf, map_location="cpu", weights_only=True)
    else:
        # Standard single-file checkpoint (.pt / .pth)
        state_dict = torch.load(MODEL_WEIGHTS_PATH, map_location="cpu", weights_only=True)

    _model.load_state_dict(state_dict)
    _model.eval()   # switch to inference mode (disables BatchNorm / Dropout randomness)
    logger.info("✅ Model ready (eval mode, CPU inference)")


# ---------------------------------------------------------------------------
# Lifespan — FastAPI's recommended startup/shutdown hook (replaces @on_event)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all heavy resources before the server starts accepting requests."""
    _load_artifacts()
    yield
    # Shutdown: nothing to clean up for a stateless inference service


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="WESAD Stress Detection API",
    description=(
        "Deploys a **CNN-BiLSTM** model trained on the WESAD dataset for binary "
        "stress classification from physiological time-series data.\n\n"
        "**Input:** 6-channel sensor window of 3840 time-steps (≈ 5.5 s @ 700 Hz).\n\n"
        "**Output:** `stress` or `no_stress` with a confidence score."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Allow all origins — tighten this in production if needed
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    """
    Physiological sensor data for stress inference.

    The `data` field accepts either:
    - **(3840, 6)** — time-major layout (rows = timesteps, cols = channels)
    - **(6, 3840)** — channel-major layout (rows = channels, cols = timesteps)

    Both layouts are automatically detected and handled.

    **Example (channel-major, truncated):**
    ```json
    {
      "data": [
        [0.1, 0.2, ..., 0.9],   // channel 0 — 3840 values
        [0.3, 0.1, ..., 0.4],   // channel 1
        ...
        [0.2, 0.5, ..., 0.7]    // channel 5
      ]
    }
    ```
    """

    data: List[List[float]]

    @field_validator("data")
    @classmethod
    def validate_shape(cls, v: List[List[float]]) -> List[List[float]]:
        rows = len(v)
        if rows == 0:
            raise ValueError("data must not be empty.")

        col_lengths = {len(row) for row in v}
        if len(col_lengths) != 1:
            raise ValueError(
                f"All rows must have the same length, got lengths: {col_lengths}"
            )
        cols = col_lengths.pop()

        valid_shapes = {(WINDOW_SIZE, NUM_CHANNELS), (NUM_CHANNELS, WINDOW_SIZE)}
        if (rows, cols) not in valid_shapes:
            raise ValueError(
                f"Invalid shape ({rows}, {cols}). "
                f"Expected one of: {[(r,c) for r,c in valid_shapes]}"
            )
        return v


class PredictResponse(BaseModel):
    prediction: str          # "stress" or "no_stress"
    class_id: int            # 1 or 0
    confidence: float        # 0.0 – 1.0
    probabilities: dict      # {"no_stress": float, "stress": float}


class BatchPredictRequest(BaseModel):
    """
    Batch inference — list of individual windows.
    Each element follows the same rules as PredictRequest.data.
    """
    data: List[List[List[float]]]


class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]
    count: int


class HealthResponse(BaseModel):
    # model_loaded starts with 'model_' which Pydantic v2 treats as a
    # protected namespace by default. We opt-out explicitly.
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool


# ---------------------------------------------------------------------------
# Helper — preprocessing + inference (shared by single & batch endpoints)
# ---------------------------------------------------------------------------
def _preprocess(raw: List[List[float]]) -> torch.Tensor:
    """
    Convert raw Python list to a model-ready tensor.

    Steps:
      1. Convert to numpy array
      2. Detect and normalize to (T=3840, C=6) layout
      3. Apply per-channel z-score normalization
      4. Transpose to (C=6, T=3840)
      5. Add batch dim → (1, 6, 3840)
      6. Cast to float32 torch tensor
    """
    arr = np.array(raw, dtype=np.float32)  # (rows, cols)

    # --- Detect layout ---
    if arr.shape == (NUM_CHANNELS, WINDOW_SIZE):
        # Channel-major (6, 3840) → transpose to time-major (3840, 6)
        arr = arr.T

    # arr is now (3840, 6)
    # --- Z-score normalization ---
    # _norm_mean / _norm_std are (1, 1, 6) → broadcast over (1, T, 6)
    arr = arr[np.newaxis, :, :]      # → (1, 3840, 6)
    arr = (arr - _norm_mean) / _norm_std

    # --- Channel-first for PyTorch Conv1d ---
    arr = np.transpose(arr, (0, 2, 1))   # → (1, 6, 3840)

    return torch.from_numpy(arr)         # float32


def _run_inference(tensor: torch.Tensor) -> dict:
    """
    Run a single forward pass and return decoded results dict.
    tensor shape: (N, 6, 3840)
    """
    with torch.no_grad():
        logits = _model(tensor.float())                 # ensure float32 going in
        probs = F.softmax(logits, dim=-1)               # (N, num_classes)

    results = []
    for i in range(tensor.shape[0]):
        p = probs[i].cpu().numpy()
        class_id = int(np.argmax(p))
        results.append({
            "prediction": CLASS_LABELS[class_id],
            "class_id": class_id,
            "confidence": float(round(float(p[class_id]), 6)),
            "probabilities": {
                label: float(round(float(p[idx]), 6))
                for idx, label in CLASS_LABELS.items()
            },
        })
    return results


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["Utility"],
)
async def health() -> HealthResponse:
    """Returns `ok` when the service is running and the model is loaded."""
    return HealthResponse(status="ok", model_loaded=_model is not None)


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Single-window stress prediction",
    tags=["Inference"],
)
async def predict(request: PredictRequest) -> PredictResponse:
    """
    Run stress inference on a **single** physiological sensor window.

    ### Input
    - `data`: 2-D list of shape **(3840, 6)** or **(6, 3840)**.

    ### Output
    - `prediction`: `"stress"` or `"no_stress"`
    - `class_id`: `1` (stress) or `0` (no stress)
    - `confidence`: probability of the predicted class
    - `probabilities`: full softmax distribution

    ### Example request (6×3840 channel-major)
    ```json
    POST /predict
    {
      "data": [[0.1, 0.2, ...], ...]
    }
    ```
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    try:
        logger.info("Received single predict request.")
        tensor = _preprocess(request.data)   # (1, 6, 3840)
        results = _run_inference(tensor)
        result = results[0]
        logger.info("Prediction: %s (%.4f)", result["prediction"], result["confidence"])
        return PredictResponse(**result)
    except ValueError as e:
        logger.warning("Input validation error: %s", e)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Inference error: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error during inference.")


@app.post(
    "/predict/batch",
    response_model=BatchPredictResponse,
    summary="Batch stress prediction",
    tags=["Inference"],
)
async def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    """
    Run stress inference on **multiple** sensor windows in a single call.

    ### Input
    - `data`: list of 2-D arrays, each of shape **(3840, 6)** or **(6, 3840)**.

    ### Notes
    - All windows are stacked into a single tensor and processed in one forward pass.
    - More efficient than calling `/predict` N times.

    ### Example request
    ```json
    POST /predict/batch
    {
      "data": [
        [[...], ...],   // window 1 — (6, 3840)
        [[...], ...]    // window 2 — (6, 3840)
      ]
    }
    ```
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    if not request.data:
        raise HTTPException(status_code=400, detail="`data` must not be empty.")

    try:
        logger.info("Received batch predict request — %d windows.", len(request.data))

        tensors = []
        for idx, window in enumerate(request.data):
            arr = np.array(window, dtype=np.float32)
            # Shape validation per window
            if arr.shape not in [(NUM_CHANNELS, WINDOW_SIZE), (WINDOW_SIZE, NUM_CHANNELS)]:
                raise ValueError(
                    f"Window {idx} has invalid shape {arr.shape}. "
                    f"Expected ({NUM_CHANNELS}, {WINDOW_SIZE}) or ({WINDOW_SIZE}, {NUM_CHANNELS})."
                )
            tensors.append(_preprocess(window))  # each is (1, 6, 3840)

        # Stack along batch dim → (N, 6, 3840)
        batch_tensor = torch.cat(tensors, dim=0)
        results = _run_inference(batch_tensor)

        logger.info("Batch inference complete — %d predictions.", len(results))
        return BatchPredictResponse(
            results=[PredictResponse(**r) for r in results],
            count=len(results),
        )
    except ValueError as e:
        logger.warning("Batch input validation error: %s", e)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Batch inference error: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error during batch inference.")


# ---------------------------------------------------------------------------
# Entry-point for local development:
#   python -m app.main
# For Docker / Render, uvicorn is launched via CMD in Dockerfile.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=False)
