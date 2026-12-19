import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from src.config import (
    MODEL_DIR, RESULT_DIR, CLASS_NAMES, BATCH_SIZE, EPOCHS,
    set_seeds, make_directories
)
from src.data_utils import (
    load_dataset, patient_split, save_split_metadata,
    make_tf_dataset, get_class_weights
)
from src.models import build_ann, build_cnn, build_mobilenetv2

def save_learning_curves(history, model_name):
    hist = pd.DataFrame(history.history)
    hist.to_csv(RESULT_DIR / f"{model_name}_history.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(hist["accuracy"], label="Train")
    axes[0].plot(hist["val_accuracy"], label="Validation")
    axes[0].set_title(f"{model_name} Accuracy")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy"); axes[0].legend()
    axes[1].plot(hist["loss"], label="Train")
    axes[1].plot(hist["val_loss"], label="Validation")
    axes[1].set_title(f"{model_name} Loss")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"{model_name}_learning_curves.png", dpi=150)
    plt.close(fig)

def evaluate_model(model, test_ds, y_test, model_name, test_images):
    probs = model.predict(test_ds, verbose=0)
    pred = probs.argmax(axis=1)
    acc = accuracy_score(y_test, pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])
    report = classification_report(
        y_test, pred, labels=[0, 1, 2], target_names=CLASS_NAMES,
        output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(
        RESULT_DIR / f"{model_name}_classification_report.csv"
    )
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title(f"{model_name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / f"{model_name}_confusion_matrix.png", dpi=150)
    plt.close()
    mistakes = np.where(pred != y_test)[0]
    error_dir = RESULT_DIR / f"{model_name}_failure_cases"
    error_dir.mkdir(exist_ok=True)
    rows = []
    for rank, idx in enumerate(mistakes[:20], start=1):
        rows.append({
            "case": rank,
            "actual": CLASS_NAMES[int(y_test[idx])],
            "predicted": CLASS_NAMES[int(pred[idx])],
            "confidence": float(probs[idx].max()),
            "test_array_index": int(idx),
        })
        plt.imsave(error_dir / f"failure_{rank:02d}.png",
                   test_images[idx], cmap="gray")
    pd.DataFrame(rows).to_csv(
        RESULT_DIR / f"{model_name}_failure_cases.csv", index=False
    )
    return {
        "model": model_name, "accuracy": acc,
        "macro_precision": precision, "macro_recall": recall,
        "macro_f1": f1, "test_errors": int(len(mistakes)),
        "saved_failure_cases": min(20, len(mistakes)),
    }

def main():
    set_seeds()
    make_directories()
    X, y, groups = load_dataset()
    train_idx, val_idx, test_idx = patient_split(y, groups)
    save_split_metadata(groups, train_idx, val_idx, test_idx)
    print("Split sizes:", len(train_idx), len(val_idx), len(test_idx))
    for label, idx in [("train", train_idx), ("validation", val_idx), ("test", test_idx)]:
        print(label, {CLASS_NAMES[c]: int((y[idx] == c).sum()) for c in range(3)})
    train_ds = make_tf_dataset(X[train_idx], y[train_idx], True, BATCH_SIZE)
    val_ds = make_tf_dataset(X[val_idx], y[val_idx], False, BATCH_SIZE)
    test_ds = make_tf_dataset(X[test_idx], y[test_idx], False, BATCH_SIZE)
    weights = get_class_weights(y[train_idx])
    builders = {"ANN": build_ann, "CNN": build_cnn, "MobileNetV2": build_mobilenetv2}
    results = []
    for name, builder in builders.items():
        print(f"\\n========== Training {name} ==========")
        model = builder()
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="categorical_crossentropy", metrics=["accuracy"]
        )
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6
            ),
        ]
        start = time.time()
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=EPOCHS,
            class_weight=weights, callbacks=callbacks, verbose=1
        )
        seconds = time.time() - start
        save_learning_curves(history, name)
        model_path = MODEL_DIR / f"{name.lower()}.keras"
        model.save(model_path)
        row = evaluate_model(model, test_ds, y[test_idx], name, X[test_idx])
        row["training_seconds"] = round(seconds, 2)
        row["model_size_mb"] = round(model_path.stat().st_size / (1024 * 1024), 2)
        results.append(row)
        print(row)
        del model
        tf.keras.backend.clear_session()
    comparison = pd.DataFrame(results)
    comparison.to_csv(RESULT_DIR / "model_comparison.csv", index=False)
    print("\\nMODEL COMPARISON\\n", comparison.to_string(index=False))
    print("Training complete. Check artifacts/results and artifacts/models.")

if __name__ == "__main__":
    main()
