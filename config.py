from pathlib import Path
import random
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
RESULT_DIR = ARTIFACT_DIR / "results"
CLASS_NAMES = ["Meningioma", "Glioma", "Pituitary"]
IMAGE_SIZE = (128, 128)
SEED = 42
BATCH_SIZE = 16
EPOCHS = 15

def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def make_directories():
    for path in (ARTIFACT_DIR, MODEL_DIR, RESULT_DIR):
        path.mkdir(parents=True, exist_ok=True)
