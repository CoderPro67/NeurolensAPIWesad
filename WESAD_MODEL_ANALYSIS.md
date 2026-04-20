# WESAD Model — Comprehensive Technical Analysis

> **Project:** `backendwesadapi`
> **Model Type:** CNN-LSTM Hybrid Stress Detector
> **Dataset:** WESAD (Wearable Stress and Affect Detection)
> **Framework:** PyTorch
> **Training Device:** CUDA (GPU — `cuda:0`)
> **Pickle Protocol:** 2 (PyTorch save format v3, little-endian)

---

## Table of Contents

1. [Project File Structure](#1-project-file-structure)
2. [Dataset Background — WESAD](#2-dataset-background--wesad)
3. [Model Architecture: StressCNNLSTM](#3-model-architecture-stresscnnlstm)
   - [Input Specification](#31-input-specification)
   - [CNN Feature Extractor](#32-cnn-feature-extractor)
   - [BiLSTM Temporal Encoder](#33-bilstm-temporal-encoder)
   - [Classifier Head](#34-classifier-head)
   - [Forward Pass Flow](#35-forward-pass-flow)
4. [All Model Parameters (State Dict)](#4-all-model-parameters-state-dict)
5. [Architecture Evolution — Commented Code vs Active Code](#5-architecture-evolution--commented-code-vs-active-code)
6. [Normalization Files](#6-normalization-files)
7. [Saved Model Artifact](#7-saved-model-artifact)
8. [Data Flow Summary](#8-data-flow-summary)
9. [Key Design Decisions](#9-key-design-decisions)
10. [Parameter Count Breakdown](#10-parameter-count-breakdown)

---

## 1. Project File Structure

```
backendwesadapi/
├── cnn_lstm_stress.py          # Model class definition + test harness
├── norm_mean.npy               # Per-channel mean for z-score normalization (shape: 1,1,6)
├── norm_std.npy                # Per-channel std for z-score normalization  (shape: 1,1,6)
└── wesad_model/                # Saved PyTorch model (torch.save)
    ├── data.pkl                # Model state_dict (weights & biases, 41 tensors)
    ├── data/                   # Raw tensor binary storage (41 binary blobs)
    │   ├── 0 … 40              # Individual tensor storage buffers
    ├── .data/
    │   └── serialization_id    # Unique model serialization ID
    ├── byteorder               # "little" — little-endian byte order
    └── version                 # "3" — PyTorch save format version
```

**File Roles:**

| File | Purpose |
|------|---------|
| `cnn_lstm_stress.py` | Defines `StressCNNLSTM` class; also contains the earlier (commented-out) 4-class architecture |
| `norm_mean.npy` | Mean values of each sensor channel (shape `[1,1,6]`), computed over training data |
| `norm_std.npy` | Std-dev values of each sensor channel (shape `[1,1,6]`), computed over training data |
| `wesad_model/` | Complete PyTorch model checkpoint saved with `torch.save(model.state_dict(), ...)` |

---

## 2. Dataset Background — WESAD

**WESAD** (Wearable Stress and Affect Detection) is a multimodal benchmark dataset for physiological stress/affect recognition, collected from 15 subjects wearing chest and wrist sensors.

### Physiological Signals Used

The model operates on **6 input channels**, matching a curated subset of WESAD's chest-sensor signals:

| Channel Index | Signal | Typical Sampling Rate |
|:---:|---|---|
| 0 | ECG (Electrocardiogram) — or a derived feature | ~700 Hz |
| 1 | EDA (Electrodermal Activity / GSR) | ~700 Hz |
| 2 | EMG (Electromyogram) | ~700 Hz |
| 3 | Respiration | ~700 Hz |
| 4 | BVP / Temperature (wrist) | variable |
| 5 | ACC (Accelerometer, one axis) | ~700 Hz |

> **Note:** The exact channel assignment depends on the preprocessing pipeline. The model was trained expecting `input_channels=6` time-series features.

### Class Labels

The **active model** is configured for **binary classification** (`num_classes=2`):

| Class ID | Meaning |
|:---:|---|
| 0 | **No stress** (baseline / amusement) |
| 1 | **Stress** (TSST protocol induced stress) |

The earlier commented-out version targeted **4-class** classification (baseline, stress, amusement, meditation).

---

## 3. Model Architecture: StressCNNLSTM

### 3.1 Input Specification

```python
# Input tensor shape
x.shape == (batch_size, 6, 3840)
#            ─────────  ─  ────
#             N samples  C  T timesteps
```

- **Batch size:** flexible (e.g., 2 in the test harness)
- **Channels (C):** 6 physiological signal streams
- **Time steps (T):** 3840 samples (≈ 5.5 seconds at 700 Hz)

---

### 3.2 CNN Feature Extractor

The CNN acts as a **local feature extractor**, learning short-range temporal patterns in each channel.

```
Input:   (N, 6, 3840)
         ↓
[Block 1] Conv1d(6 → 32, kernel=5, pad=2)   → (N, 32, 3840)
          BatchNorm1d(32)
          ReLU
          MaxPool1d(2)                        → (N, 32, 1920)
         ↓
[Block 2] Conv1d(32 → 64, kernel=5, pad=2)  → (N, 64, 1920)
          BatchNorm1d(64)
          ReLU
          MaxPool1d(2)                        → (N, 64, 960)
         ↓
[Block 3] Conv1d(64 → 96, kernel=5, pad=2)  → (N, 96, 960)
          BatchNorm1d(96)
          ReLU
          MaxPool1d(2)                        → (N, 96, 480)
         ↓
Dropout(p=0.4)                               → (N, 96, 480)
```

**CNN Layer Details:**

| Layer | Type | In Channels | Out Channels | Kernel | Padding | Output Shape |
|-------|------|:-----------:|:------------:|:------:|:-------:|:------------:|
| `cnn.0` | Conv1d | 6 | 32 | 5 | 2 | `(N, 32, 3840)` |
| `cnn.1` | BatchNorm1d | 32 | 32 | — | — | `(N, 32, 3840)` |
| ReLU | Activation | — | — | — | — | — |
| MaxPool1d | Pooling | — | — | 2 | — | `(N, 32, 1920)` |
| `cnn.4` | Conv1d | 32 | 64 | 5 | 2 | `(N, 64, 1920)` |
| `cnn.5` | BatchNorm1d | 64 | 64 | — | — | `(N, 64, 1920)` |
| ReLU | Activation | — | — | — | — | — |
| MaxPool1d | Pooling | — | — | 2 | — | `(N, 64, 960)` |
| `cnn.8` | Conv1d | 64 | 96 | 5 | 2 | `(N, 96, 960)` |
| `cnn.9` | BatchNorm1d | 96 | 96 | — | — | `(N, 96, 960)` |
| ReLU | Activation | — | — | — | — | — |
| MaxPool1d | Pooling | — | — | 2 | — | `(N, 96, 480)` |

> **Why `cnn.0`, `cnn.4`, `cnn.8`?**  
> `nn.Sequential` counts all sublayers including ReLU and MaxPool. Each block is 4 sublayers: Conv → BN → ReLU → MaxPool → so the Convs land at indices 0, 4, 8.

---

### 3.3 BiLSTM Temporal Encoder

After the CNN extracts local features, the sequence is transposed and fed into a **Bidirectional LSTM** to capture long-range temporal dependencies.

```
CNN output:  (N, 96, 480)
             ↓ transpose(1,2)
LSTM input:  (N, 480, 96)   [batch_first=True]
             ↓
BiLSTM(input=96, hidden=64, layers=2, dropout=0.3, bidirectional=True)
             ↓
Output:      (N, 480, 128)  [128 = 64 forward + 64 backward]
             ↓ take last timestep: out[:, -1, :]
             ↓
Last hidden: (N, 128)
             ↓
Dropout(p=0.4)
             ↓ → Classifier
```

**LSTM Configuration:**

| Parameter | Value | Notes |
|-----------|-------|-------|
| `input_size` | 96 | Must match CNN's last out-channels |
| `hidden_size` | 64 | Per-direction hidden state size |
| `num_layers` | 2 | Stacked LSTM layers |
| `batch_first` | `True` | Input/output as `(N, T, F)` |
| `bidirectional` | `True` | Doubles effective hidden size → 128 |
| `dropout` | 0.3 | Applied **between** LSTM layers (only active when `num_layers > 1`) |

**Bidirectional Output Size:** `hidden_size × 2 = 64 × 2 = 128`

---

### 3.4 Classifier Head

```
Input:  (N, 128)
        ↓
Linear(128 → 64)         → (N, 64)
ReLU
Dropout(p=0.3)
Linear(64 → 2)           → (N, 2)   ← raw logits
```

**Final output:** Raw logits for 2 classes (apply `softmax` or `sigmoid` at inference).

| Layer | Type | Input Dim | Output Dim |
|-------|------|:---------:|:----------:|
| `classifier.0` | Linear | 128 | 64 |
| `classifier.1` | ReLU | — | — |
| `classifier.2` | Dropout(0.3) | — | — |
| `classifier.3` | Linear | 64 | 2 |

---

### 3.5 Forward Pass Flow

```
x (N, 6, 3840)
    │
    ▼
[CNN Block 1–3]         Local temporal features
    │
    ▼ Dropout(0.4)
    │
    ▼ .transpose(1, 2)  Reshape for LSTM: (N, 96, 480) → (N, 480, 96)
    │
    ▼
[BiLSTM × 2 layers]     Long-range dependencies (forward + backward)
    │
    ▼ out[:, -1, :]     Take final timestep hidden state (N, 128)
    │
    ▼ Dropout(0.4)
    │
    ▼
[Classifier]            Linear → ReLU → Dropout → Linear
    │
    ▼
logits (N, 2)           Raw scores: [class_0_score, class_1_score]
```

---

## 4. All Model Parameters (State Dict)

The saved model (`wesad_model/data.pkl`) contains **41 named tensors**:

### CNN Layers

| # | Key | Shape | Description |
|:--:|-----|-------|-------------|
| 0 | `cnn.0.weight` | `(32, 6, 5)` | Conv1d layer 1 weights |
| 1 | `cnn.0.bias` | `(32,)` | Conv1d layer 1 biases |
| 2 | `cnn.1.weight` | `(32,)` | BatchNorm1 affine weight (γ) |
| 3 | `cnn.1.bias` | `(32,)` | BatchNorm1 affine bias (β) |
| 4 | `cnn.1.running_mean` | `(32,)` | BatchNorm1 running mean (EMA) |
| 5 | `cnn.1.running_var` | `(32,)` | BatchNorm1 running variance (EMA) |
| 6 | `cnn.1.num_batches_tracked` | scalar | Count of BN update steps |
| 7 | `cnn.4.weight` | `(64, 32, 5)` | Conv1d layer 2 weights |
| 8 | `cnn.4.bias` | `(64,)` | Conv1d layer 2 biases |
| 9 | `cnn.5.weight` | `(64,)` | BatchNorm2 affine weight (γ) |
| 10 | `cnn.5.bias` | `(64,)` | BatchNorm2 affine bias (β) |
| 11 | `cnn.5.running_mean` | `(64,)` | BatchNorm2 running mean |
| 12 | `cnn.5.running_var` | `(64,)` | BatchNorm2 running variance |
| 13 | `cnn.5.num_batches_tracked` | scalar | BN2 update count |
| 14 | `cnn.8.weight` | `(96, 64, 5)` | Conv1d layer 3 weights |
| 15 | `cnn.8.bias` | `(96,)` | Conv1d layer 3 biases |
| 16 | `cnn.9.weight` | `(96,)` | BatchNorm3 affine weight (γ) |
| 17 | `cnn.9.bias` | `(96,)` | BatchNorm3 affine bias (β) |
| 18 | `cnn.9.running_mean` | `(96,)` | BatchNorm3 running mean |
| 19 | `cnn.9.running_var` | `(96,)` | BatchNorm3 running variance |
| 20 | `cnn.9.num_batches_tracked` | scalar | BN3 update count |

### BiLSTM Layers

Each LSTM layer has 4 weight matrices (ih = input→hidden, hh = hidden→hidden) × 2 directions:

| # | Key | Shape | Description |
|:--:|-----|-------|-------------|
| 21 | `lstm.weight_ih_l0` | `(256, 96)` | L0 forward: input→hidden (4 gates × 64) |
| 22 | `lstm.weight_hh_l0` | `(256, 64)` | L0 forward: hidden→hidden |
| 23 | `lstm.bias_ih_l0` | `(256,)` | L0 forward input gate biases |
| 24 | `lstm.bias_hh_l0` | `(256,)` | L0 forward hidden gate biases |
| 25 | `lstm.weight_ih_l0_reverse` | `(256, 96)` | L0 backward: input→hidden |
| 26 | `lstm.weight_hh_l0_reverse` | `(256, 64)` | L0 backward: hidden→hidden |
| 27 | `lstm.bias_ih_l0_reverse` | `(256,)` | L0 backward input biases |
| 28 | `lstm.bias_hh_l0_reverse` | `(256,)` | L0 backward hidden biases |
| 29 | `lstm.weight_ih_l1` | `(256, 128)` | L1 forward: input (128=2×64 from l0) →hidden |
| 30 | `lstm.weight_hh_l1` | `(256, 64)` | L1 forward: hidden→hidden |
| 31 | `lstm.bias_ih_l1` | `(256,)` | L1 forward input biases |
| 32 | `lstm.bias_hh_l1` | `(256,)` | L1 forward hidden biases |
| 33 | `lstm.weight_ih_l1_reverse` | `(256, 128)` | L1 backward: input→hidden |
| 34 | `lstm.weight_hh_l1_reverse` | `(256, 64)` | L1 backward: hidden→hidden |
| 35 | `lstm.bias_ih_l1_reverse` | `(256,)` | L1 backward input biases |
| 36 | `lstm.bias_hh_l1_reverse` | `(256,)` | L1 backward hidden biases |

> **Why 256?** An LSTM has 4 gates (input, forget, cell, output), each of size `hidden_size=64`. So weight matrices have first dim `4 × 64 = 256`.

### Classifier Layers

| # | Key | Shape | Description |
|:--:|-----|-------|-------------|
| 37 | `classifier.0.weight` | `(64, 128)` | FC1 weight matrix |
| 38 | `classifier.0.bias` | `(64,)` | FC1 biases |
| 39 | `classifier.3.weight` | `(2, 64)` | FC2 weight matrix (output layer) |
| 40 | `classifier.3.bias` | `(2,)` | FC2 biases (2 class scores) |

---

## 5. Architecture Evolution — Commented Code vs Active Code

The file `cnn_lstm_stress.py` preserves an earlier version (commented out) alongside the production version:

| Aspect | Old (Commented-out) | Active (Production) |
|--------|---------------------|---------------------|
| `num_classes` | 4 (baseline, stress, amusement, meditation) | **2** (no-stress vs stress) |
| `lstm_layers` | 1 | **2** |
| LSTM dropout | N/A (single layer, no inter-layer dropout) | **0.3** (between layer 0 and 1) |
| Main dropout | 0.5 (after CNN) | **0.4** (reduced regularization) |
| Classifier dropout | 0.5 | **0.3** (reduced to avoid over-suppression) |
| Bidirectional | Yes | Yes (unchanged) |

**Rationale for changes (from inline comments):**
- Reduced from 4→2 classes for binary stress detection (simpler, more practical task).
- Added second LSTM layer to enable inter-layer dropout.
- Relaxed dropout rates (0.5 → 0.4 / 0.3) — "stronger regularization was hurting training".

---

## 6. Normalization Files

Two `.npy` files store **per-channel normalization statistics** computed from the training data. They are used at inference time to z-score normalize each incoming signal.

### `norm_mean.npy`

```
Shape: (1, 1, 6)   ← broadcastable over (batch, time, channels)

Values:
  Ch 0:  1.65657186e-05
  Ch 1: -3.28866554e-05
  Ch 2:  9.42408038e-03
  Ch 3: -4.18585094e-05
  Ch 4: -2.50660831e-03
  Ch 5: -9.60886309e-04
```

### `norm_std.npy`

```
Shape: (1, 1, 6)

Values:
  Ch 0:  0.9993052
  Ch 1:  1.00113278
  Ch 2:  0.99431385
  Ch 3:  1.00060831
  Ch 4:  1.00173466
  Ch 5:  1.00053444
```

> All standard deviations are very close to **1.0**, confirming that the data was already pre-normalized before computing these statistics (e.g., scaled to unit variance per signal). The means are near **zero**, confirming zero-centering.

**Inference normalization formula:**
```python
import numpy as np
mean = np.load("norm_mean.npy")   # (1, 1, 6)
std  = np.load("norm_std.npy")    # (1, 1, 6)

# x_raw: (N, T, 6) — raw sensor windows
x_norm = (x_raw - mean) / std

# Then transpose for PyTorch: (N, T, 6) → (N, 6, T)
x_input = np.transpose(x_norm, (0, 2, 1))  # → (N, 6, T)
```

---

## 7. Saved Model Artifact

Located at: `wesad_model/`

| File | Role |
|------|------|
| `data.pkl` | Python pickle containing the state_dict mapping (parameter name → tensor metadata + storage reference) |
| `data/0 … 40` | Raw binary tensor data (one file per tensor), stored in little-endian float32 |
| `byteorder` | `"little"` — confirms little-endian storage |
| `version` | `"3"` — PyTorch zip-based save format v3 |
| `.data/serialization_id` | Unique UUID for this checkpoint |

**Loading the model:**
```python
import torch
from cnn_lstm_stress import StressCNNLSTM

model = StressCNNLSTM(input_channels=6, num_classes=2)
state_dict = torch.load("wesad_model", map_location="cpu")
model.load_state_dict(state_dict)
model.eval()
```

> The model was trained on CUDA (`cuda:0`). Use `map_location="cpu"` when loading on CPU-only machines.

---

## 8. Data Flow Summary

```
Raw sensor data (6 channels, 700 Hz)
          │
          ▼
Window slicing  →  (N, T=3840, 6)      ~5.5 second windows
          │
          ▼
Z-score normalization using norm_mean.npy / norm_std.npy
          │
          ▼
Transpose  →  (N, 6, T=3840)           PyTorch Conv1d expects channels-first
          │
          ▼
┌─────────────────────────────────────────┐
│          StressCNNLSTM                  │
│                                         │
│  CNN (3 × Conv+BN+ReLU+Pool)           │
│      ↓  (N, 96, 480)                   │
│  Dropout(0.4)                           │
│  Transpose → (N, 480, 96)              │
│  BiLSTM × 2 layers                     │
│      ↓  (N, 480, 128) → last step      │
│  Dropout(0.4)                           │
│  FC(128→64) + ReLU + Dropout(0.3)      │
│  FC(64→2)                              │
└─────────────────────────────────────────┘
          │
          ▼
Logits  (N, 2)
          │
          ▼
argmax or softmax  →  Class prediction
  0 = No Stress
  1 = Stress
```

---

## 9. Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **CNN before LSTM** | 3-block CNN | Extracts local patterns (heartbeat waveforms, GSR peaks) before temporal sequence modeling |
| **Kernel size 5** | All Conv layers | ~7ms context window at 700 Hz; captures local signal morphology |
| **BatchNorm after Conv** | All 3 blocks | Stabilizes training, acts as regularizer, reduces sensitivity to learning rate |
| **MaxPool ×3** | Stride-2 each | Reduces T from 3840 → 480 (8× compression) before LSTM, crucial for memory efficiency |
| **Bidirectional LSTM** | Yes | Signal classification benefits from full-sequence context (future ECG peaks inform past EDA interpretation) |
| **2 LSTM layers** | vs 1 | Enables hierarchical temporal abstraction AND activates inter-layer dropout |
| **Dropout at 4 points** | 0.4 (post-CNN), 0.3 (inter-LSTM), 0.4 (post-LSTM), 0.3 (mid-classifier) | Comprehensive regularization chain to combat small medical dataset overfitting |
| **Binary output** | 2 classes | Practical deployment: stress vs. no-stress is actionable; 4-class was harder to calibrate |

---

## 10. Parameter Count Breakdown

| Component | Parameters |
|-----------|:----------:|
| CNN Block 1 (Conv + BN) | 32×6×5 + 32 + 4×32 = 1,120 |
| CNN Block 2 (Conv + BN) | 64×32×5 + 64 + 4×64 = 10,624 |
| CNN Block 3 (Conv + BN) | 96×64×5 + 96 + 4×96 = 31,200 |
| BiLSTM L0 (fwd + bwd) | 2 × (256×96 + 256×64 + 2×256) = 83,968 |
| BiLSTM L1 (fwd + bwd) | 2 × (256×128 + 256×64 + 2×256) = 99,328 |
| Classifier FC1 (128→64) | 64×128 + 64 = 8,256 |
| Classifier FC2 (64→2) | 2×64 + 2 = 130 |
| **Total (approx.)** | **~234,626** |

> This is a compact model (~234K parameters), making it well-suited for edge deployment or embedded systems for real-time stress monitoring.

---

*Generated by Antigravity — Analysis of `backendwesadapi` project.*
