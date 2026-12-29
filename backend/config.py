"""Application configuration for VisionLab Image Classification."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
FRONTEND_DIR = BASE_DIR / "frontend"
DATA_DIR = BASE_DIR / "data"

STORAGE_DIR = BACKEND_DIR / "storage"
DATASETS_DIR = STORAGE_DIR / "datasets"
MODELS_DIR = STORAGE_DIR / "models"
CHECKPOINTS_DIR = STORAGE_DIR / "checkpoints"

DATABASE_PATH = DATA_DIR / "image_classification.db"

# Upload and validation constraints
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_UPLOAD_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB per image
MAX_FILES_PER_UPLOAD = 100

# Supported model architectures
SUPPORTED_ARCHITECTURES = {
    "custom_cnn": {
        "label": "Custom CNN",
        "description": "Lightweight convolutional network trained from scratch.",
        "transfer_learning": False,
        "recommended_image_size": 128,
    },
    "resnet18": {
        "label": "ResNet18",
        "description": "Transfer learning with pretrained ResNet18 backbone.",
        "transfer_learning": True,
        "recommended_image_size": 224,
    },
    "mobilenet_v3_small": {
        "label": "MobileNetV3 Small",
        "description": "Fast, low-memory transfer learning model ideal for CPU.",
        "transfer_learning": True,
        "recommended_image_size": 224,
    },
}

# Supported optimizers
SUPPORTED_OPTIMIZERS = {"adam", "sgd"}

# Default ImageNet normalization parameters
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CUSTOM_CNN_MEAN = [0.5, 0.5, 0.5]
CUSTOM_CNN_STD = [0.5, 0.5, 0.5]

# Server configuration
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

# Default training settings
DEFAULT_TRAINING_CONFIG = {
    "architecture": "mobilenet_v3_small",
    "epochs": 10,
    "batch_size": 16,
    "learning_rate": 0.001,
    "train_split": 0.8,
    "image_size": 224,
    "optimizer": "adam",
    "early_stopping": True,
    "early_stopping_patience": 4,
    "use_pretrained": True,
    "seed": 42,
}


def ensure_directories() -> None:
    """Create all required storage and data directories."""
    for path in (DATA_DIR, STORAGE_DIR, DATASETS_DIR, MODELS_DIR, CHECKPOINTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
