# VisionLab — Image Classification AI

VisionLab is a local, end-to-end **Image Classification AI** web application powered by **PyTorch**, **Torchvision**, **FastAPI**, **SQLite**, and a clean **Vanilla HTML/CSS/JavaScript** SaaS interface with real-time WebSocket training updates.

It focuses strictly on **Image Classification** — no chatbots, no text generation, no object detection, and no heavy frontend frameworks.

---

## Features

- **Dashboard**: Real-time overview of datasets, trained models, training sessions, server health, PyTorch status, CPU/RAM usage, CUDA/GPU detection, and recent activity.
- **Dataset Management**: Create `torchvision.datasets.ImageFolder`-compatible datasets, manage classes, bulk-upload images (`JPG`, `JPEG`, `PNG`, `WEBP`) with strict content verification via Pillow, preview thumbnails, and delete images/classes/datasets.
- **PyTorch Training Engine**:
  - Architectures: **Custom CNN** (from scratch), **ResNet18** (transfer learning), and **MobileNetV3 Small** (lightweight CPU-friendly transfer learning).
  - Configurable epochs, batch size, learning rate, train/validation split, image size, optimizer (`Adam` / `SGD`), `CrossEntropyLoss`, and optional early stopping.
  - Dynamic output layer sizing based on dataset class count.
  - Safe single-job lock and graceful **Stop Training** cancellation.
- **Real-Time Training Monitor**: WebSocket-powered live epoch progress, progress bar, elapsed duration, and live HTML5 Canvas loss and accuracy charts.
- **Image Classification**: Select any trained model, drag & drop an image, run real PyTorch inference with matching preprocessing, and view predicted class, confidence score, Top-3 predictions, and processing time.
- **Model Management**: Save models as PyTorch `state_dict` (`.pth`) with full JSON metadata (architecture, class names, image size, normalization mean/std, training config). Activate, inspect, or delete models across server restarts.
- **Training History**: All training runs persisted in SQLite with full hyperparameters and metrics.

---

## Project Structure

```text
Image-Classification/
├── backend/
│   ├── main.py                 # FastAPI app, WebSocket endpoint, static serving
│   ├── config.py               # Paths, upload limits, architectures, defaults
│   ├── database.py             # SQLite schema and query helpers
│   ├── requirements.txt        # Python dependencies
│   ├── api/
│   │   ├── datasets.py         # Dataset/class/image CRUD + validation
│   │   ├── training.py         # Training lifecycle + WebSocket broadcast
│   │   ├── classification.py   # Real-time inference endpoint
│   │   └── models.py           # Model listing, activation, deletion
│   ├── engine/
│   │   ├── architectures.py    # CustomCNN, ResNet18, MobileNetV3 Small
│   │   ├── dataset_loader.py   # ImageFolder loader, augmentation, split
│   │   ├── evaluator.py        # Validation metrics & confusion matrix
│   │   ├── trainer.py          # Training loop, checkpointing, early stopping
│   │   └── classifier.py       # Saved checkpoint inference + caching
│   ├── storage/
│   │   ├── datasets/           # ImageFolder datasets
│   │   ├── models/             # Saved .pth weights and .json metadata
│   │   └── checkpoints/        # Best epoch checkpoints
│   └── utils/
│       ├── image_utils.py      # Content validation, sanitization, path safety
│       └── system_info.py      # CPU/RAM/PyTorch/CUDA inspection
├── frontend/
│   ├── index.html              # Minimalist SaaS 2026 SPA shell
│   ├── css/style.css           # Clean white & soft-purple responsive styling
│   └── js/
│       ├── api.js              # Fetch & WebSocket helpers
│       ├── app.js              # Navigation, History, Settings
│       ├── dashboard.js        # Dashboard KPIs and system status
│       ├── datasets.js         # Dataset & multi-image upload UI
│       ├── training.js         # Real-time training monitor & charts
│       ├── classification.js   # Drag & drop inference UI
│       └── models.js           # Model management table
├── data/                       # SQLite database directory
├── run.py                      # Single-command application launcher
└── README.md
```

---

## System Requirements

- **Python**: 3.10 or 3.11+ (recommended: Python 3.11)
- **RAM**: 4 GB minimum (8 GB+ recommended)
- **GPU**: Optional. CUDA GPU is used automatically when available; otherwise CPU mode is used.

---

## Installation

1. **Create and activate a virtual environment**

   ```bash
   python -m venv .venv
   # Linux / macOS:
   source .venv/bin/activate
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   ```

2. **Install PyTorch**

   For CPU-only systems (lightweight and fast to install):
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   ```

   For NVIDIA CUDA systems, follow the official command at [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/).

3. **Install remaining dependencies**

   ```bash
   pip install -r backend/requirements.txt
   ```

---

## Running the Application

Start the server with a single command:

```bash
python run.py
```

`run.py` verifies required packages (without automatically reinstalling them), initializes SQLite and storage folders, starts FastAPI with Uvicorn, and prints the local URL:

- **Web Interface**: `http://127.0.0.1:8000`
- **API Docs (Swagger)**: `http://127.0.0.1:8000/docs`

---

## Quick Start Guide

### 1. Create a Dataset
1. Open the **Datasets** tab.
2. Create a dataset (e.g., `animals`).
3. Add at least 2 classes (e.g., `cat`, `dog`, `bird`).
4. Upload multiple images per class via drag & drop or file picker.

Folder structure created automatically under `backend/storage/datasets/`:
```text
backend/storage/datasets/
└── animals/
    ├── cat/
    ├── dog/
    └── bird/
```

### 2. Train a Model
1. Open the **Training** tab.
2. Select your dataset and enter a model name (e.g., `animals-mobilenet-v1`).
3. Choose an architecture:
   - **MobileNetV3 Small**: Best balance of speed and accuracy on CPU.
   - **ResNet18**: Strong transfer learning baseline.
   - **Custom CNN**: Lightweight network trained from scratch.
4. Adjust epochs, batch size, learning rate, train split, image size, and optimizer.
5. Click **Start Training** and watch live loss/accuracy curves update over WebSocket.
6. Click **Stop** anytime to safely halt training.

### 3. Classify New Images
1. Open the **Classification** tab.
2. Select a trained model (active model is pre-selected).
3. Drag & drop or browse for an image.
4. Click **Classify Image** to view the predicted class, confidence score, Top-3 predictions, and inference time.

---

## Model Storage

Saved models are stored in `backend/storage/models/`:
- `<model-slug>.pth` — PyTorch `state_dict` weights.
- `<model-slug>.json` — Metadata including architecture, class names, image size, normalization parameters, validation metrics, and training configuration.

Best-epoch checkpoints created during training are stored in `backend/storage/checkpoints/`.

---

## Security Notes

- Every uploaded file is verified by actual image content (not just file extension) using Pillow and re-encoded to strip unsafe payloads.
- All file paths are validated against directory traversal using strict root-directory resolution.
- Upload size and per-request file counts are bounded.
- Only one training job can execute at a time to prevent resource exhaustion.

---

## Troubleshooting

- **Missing dependencies error**: Run `pip install -r backend/requirements.txt` inside your active virtual environment.
- **Slow training on CPU**: Select **MobileNetV3 Small**, reduce image size to `128` or `160`, and lower batch size to `8`.
- **Out of memory (RAM/VRAM)**: Reduce `batch_size` (e.g. `4` or `8`) and `image_size` (`128`).
- **Offline transfer learning**: If pretrained weights cannot be downloaded, the backend automatically falls back to initializing the architecture with random weights so training can still proceed.
- **Dataset error ("at least 2 class folders")**: Ensure your dataset has at least two classes and at least 4 valid images total.
