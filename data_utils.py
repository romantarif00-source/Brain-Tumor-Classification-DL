from pathlib import Path
import json
import numpy as np
import hdf5storage
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from .config import DATA_DIR, ARTIFACT_DIR, IMAGE_SIZE, SEED, CLASS_NAMES

def _unwrap(value):
    while isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    return value

def _get_field(struct, name):
    struct = _unwrap(struct)
    if isinstance(struct, np.void) and struct.dtype.names and name in struct.dtype.names:
        return _unwrap(struct[name])
    if isinstance(struct, np.ndarray) and struct.dtype.names and name in struct.dtype.names:
        return _unwrap(struct[name])
    if isinstance(struct, dict) and name in struct:
        return _unwrap(struct[name])
    raise KeyError(f"Field '{name}' not found in cjdata structure.")

def read_mat_file(path):
    mat = hdf5storage.loadmat(str(path))
    if "cjdata" not in mat:
        raise ValueError(f"No cjdata field in {path.name}")
    cj = _unwrap(mat["cjdata"])
    image = np.asarray(_get_field(cj, "image")).squeeze()
    label = int(np.asarray(_get_field(cj, "label")).squeeze())
    pid = _get_field(cj, "PID")
    if isinstance(pid, bytes):
        pid = pid.decode("utf-8", errors="ignore")
    pid_arr = np.asarray(pid).squeeze()
    pid = str(pid_arr.item() if pid_arr.size == 1 else pid)
    return image, label, pid

def _to_uint8(image):
    image = np.nan_to_num(np.asarray(image, dtype=np.float32))
    lo, hi = float(image.min()), float(image.max())
    if hi <= lo:
        return np.zeros(image.shape, dtype=np.uint8)
    return ((image - lo) / (hi - lo) * 255).astype(np.uint8)

def load_dataset(data_dir=DATA_DIR):
    paths = sorted(Path(data_dir).rglob("*.mat"))
    if not paths:
        raise FileNotFoundError(
            f"No .mat files found under {data_dir}. Run: python download_dataset.py"
        )
    images, labels, groups, errors = [], [], [], []
    label_map = {1: 0, 2: 1, 3: 2}
    for i, path in enumerate(paths, start=1):
        try:
            image, raw_label, pid = read_mat_file(path)
            if raw_label not in label_map:
                raise ValueError(f"Unexpected label {raw_label}")
            image = _to_uint8(image)
            image = tf.image.resize(image[..., None], IMAGE_SIZE).numpy()
            images.append(np.clip(image.squeeze(), 0, 255).astype(np.uint8))
            labels.append(label_map[raw_label])
            groups.append(pid)
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
        if i % 250 == 0:
            print(f"Read {i}/{len(paths)} files")
    if errors:
        (Path(data_dir).parent / "mat_read_errors.txt").write_text(
            "\n".join(errors), encoding="utf-8"
        )
        print(f"Skipped {len(errors)} unreadable files; see data/mat_read_errors.txt")
    if not images:
        raise RuntimeError("No readable MRI samples were found.")
    X, y, groups = np.stack(images), np.asarray(labels), np.asarray(groups)
    print("Loaded image array:", X.shape)
    print("Class counts:", {CLASS_NAMES[i]: int((y == i).sum()) for i in range(3)})
    return X, y, groups

def patient_split(y, groups):
    # GroupShuffleSplit keeps a patient's slices in one partition.
    split1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    trainval_idx, test_idx = next(split1.split(np.zeros(len(y)), y, groups))
    split2 = GroupShuffleSplit(
        n_splits=1, test_size=0.15 / 0.85, random_state=SEED
    )
    train_rel, val_rel = next(
        split2.split(np.zeros(len(trainval_idx)), y[trainval_idx], groups[trainval_idx])
    )
    return trainval_idx[train_rel], trainval_idx[val_rel], test_idx

def save_split_metadata(groups, train_idx, val_idx, test_idx):
    payload = {
        "seed": SEED,
        "train_indices": train_idx.tolist(),
        "validation_indices": val_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "train_patients": sorted(set(groups[train_idx].tolist())),
        "validation_patients": sorted(set(groups[val_idx].tolist())),
        "test_patients": sorted(set(groups[test_idx].tolist())),
        "class_names": CLASS_NAMES,
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "split_metadata.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

def make_tf_dataset(X, y, training=False, batch_size=16):
    y_cat = tf.keras.utils.to_categorical(y, num_classes=3)
    ds = tf.data.Dataset.from_tensor_slices((X, y_cat))
    if training:
        ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True)
    def prepare(image, label):
        image = tf.cast(image[..., None], tf.float32)
        image = tf.image.resize(image, IMAGE_SIZE)
        image = tf.image.grayscale_to_rgb(image)
        if training:
            image = tf.image.random_flip_left_right(image)
            image = tf.image.random_brightness(image, max_delta=10.0)
        return image, label
    return ds.map(prepare, num_parallel_calls=tf.data.AUTOTUNE).batch(
        batch_size
    ).prefetch(tf.data.AUTOTUNE)

def get_class_weights(y_train):
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    return {int(c): float(w) for c, w in zip(classes, weights)}
