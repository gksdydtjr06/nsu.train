import os
import json
import random
import re
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)

try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:
    StratifiedGroupKFold = None

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks


ACTIONS = [
    "gandanhada",
    "sada",
    "gamsahamnida",
    "joesonghada",
    "banggeum",
    "billida",
    "mannada",
    "byeongyeong",
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.environ.get("NSU_DATA_PATH", os.path.join(BASE_DIR, "dataset_fusion_hold_v4_flags"))
OUTPUT_DIR = os.environ.get("NSU_OUTPUT_DIR")
MODEL_MODE = os.environ.get("NSU_MODEL_MODE", "both").strip().lower()

SEQ_LENGTH = 60
VISION_DIM = 126
RAW_SENSOR_DIM = 26
SENSOR_FLAG_DIM = 6
SENSOR_DIM = RAW_SENSOR_DIM + SENSOR_FLAG_DIM
FEATURE_DIM = VISION_DIM + SENSOR_DIM
RANDOM_SEED = 42

TEST_RATIO = 0.15
VAL_RATIO = 0.15
MIN_SAMPLES_PER_CLASS = 5
LEGACY_GROUP_BLOCK_SIZE = 5

EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 1e-3


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_min_required_samples_per_class():
    # Conservative guard so stratified train/val/test split has room to allocate each class.
    return max(MIN_SAMPLES_PER_CLASS, 3)


def resolve_output_dir(mode):
    if OUTPUT_DIR:
        base_output = OUTPUT_DIR if os.path.isabs(OUTPUT_DIR) else os.path.join(BASE_DIR, OUTPUT_DIR)
        if MODEL_MODE == "both":
            return f"{base_output}_{mode}"
        return base_output

    prefix = "fusion" if mode == "fusion" else "vision_only"
    pattern = re.compile(rf"^{re.escape(prefix)}_v(\d+)$")
    existing_versions = []

    for name in os.listdir(BASE_DIR):
        full_path = os.path.join(BASE_DIR, name)
        if not os.path.isdir(full_path):
            continue
        match = pattern.match(name)
        if match:
            existing_versions.append(int(match.group(1)))

    next_version = (max(existing_versions) + 1) if existing_versions else 1
    return os.path.join(BASE_DIR, f"{prefix}_v{next_version}")


def infer_legacy_group_key(action, file_name):
    stem = os.path.splitext(file_name)[0]
    match = re.search(r"_(\d+)$", stem)
    if match:
        sample_idx = int(match.group(1))
        block_idx = sample_idx // LEGACY_GROUP_BLOCK_SIZE
        return f"legacy_block::{action}::{block_idx:04d}", "legacy_index_block"
    return f"legacy_file::{action}::{stem}", "legacy_file"


def read_collect_session_id(meta_path):
    if not os.path.exists(meta_path):
        return None

    try:
        with np.load(meta_path, allow_pickle=True) as meta:
            if "collect_session_id" not in meta:
                return None
            value = meta["collect_session_id"]
            if np.ndim(value) == 0:
                return str(value.item())
            flat = np.ravel(value)
            if flat.size == 0:
                return None
            return str(flat[0])
    except Exception:
        return None


def build_sample_group_info(file_path, action, file_name):
    stem = os.path.splitext(file_path)[0]
    meta_path = f"{stem}_meta.npz"
    collect_session_id = read_collect_session_id(meta_path)

    if collect_session_id:
        return {
            "meta_path": meta_path.replace("\\", "/"),
            "collect_session_id": collect_session_id,
            "group_key": f"session::{collect_session_id}",
            "group_source": "collect_session_id",
        }

    group_key, group_source = infer_legacy_group_key(action, file_name)
    return {
        "meta_path": meta_path.replace("\\", "/") if os.path.exists(meta_path) else None,
        "collect_session_id": None,
        "group_key": group_key,
        "group_source": group_source,
    }


def load_dataset():
    X = []
    y = []
    sample_sources = []
    class_counts = {}
    active_actions = []
    skipped_actions = {}

    for action in ACTIONS:
        action_dir = os.path.join(DATA_PATH, action)

        if not os.path.exists(action_dir):
            raise FileNotFoundError(f"Directory not found: {action_dir}")

        files = sorted(
            f for f in os.listdir(action_dir)
            if f.endswith(".npy")
        )
        class_counts[action] = len(files)

        if len(files) < get_min_required_samples_per_class():
            skipped_actions[action] = (
                f"too_few_samples({len(files)} < {get_min_required_samples_per_class()})"
            )
            continue

        label_idx = len(active_actions)
        active_actions.append(action)
        for file_name in files:
            file_path = os.path.join(action_dir, file_name)
            arr = np.load(file_path)
            group_info = build_sample_group_info(file_path, action, file_name)

            if arr.shape == (SEQ_LENGTH, FEATURE_DIM):
                final_arr = arr
            elif arr.shape == (SEQ_LENGTH, VISION_DIM + RAW_SENSOR_DIM):
                # Backward compatibility for older fusion data without frame flags.
                flag_pad = np.zeros((SEQ_LENGTH, SENSOR_FLAG_DIM), dtype=np.float32)
                final_arr = np.concatenate([arr.astype(np.float32), flag_pad], axis=1)
            else:
                raise ValueError(
                    f"{file_path} shape must be {(SEQ_LENGTH, FEATURE_DIM)} "
                    f"or {(SEQ_LENGTH, VISION_DIM + RAW_SENSOR_DIM)}, got {arr.shape}"
                )

            X.append(final_arr.astype(np.float32))
            y.append(label_idx)
            sample_sources.append(
                {
                    "action": action,
                    "file": file_name,
                    "path": file_path.replace("\\", "/"),
                    "meta_path": group_info["meta_path"],
                    "collect_session_id": group_info["collect_session_id"],
                    "group_key": group_info["group_key"],
                    "group_source": group_info["group_source"],
                }
            )

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    if len(active_actions) < 2:
        raise ValueError(
            "Not enough trainable classes after filtering. "
            f"Need at least 2 classes with >= {get_min_required_samples_per_class()} samples."
        )

    return X, y, class_counts, active_actions, skipped_actions, sample_sources


def split_dataset_random_stratified(X, y):
    indices = np.arange(len(X), dtype=np.int32)
    X_train_val, X_test, y_train_val, y_test, idx_train_val, idx_test = train_test_split(
        X,
        y,
        indices,
        test_size=TEST_RATIO,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    val_relative_ratio = VAL_RATIO / (1.0 - TEST_RATIO)

    X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
        X_train_val,
        y_train_val,
        idx_train_val,
        test_size=val_relative_ratio,
        random_state=RANDOM_SEED,
        stratify=y_train_val,
    )

    split_indices = {
        "train": idx_train.astype(np.int32),
        "val": idx_val.astype(np.int32),
        "test": idx_test.astype(np.int32),
    }
    split_meta = {
        "strategy": "random_stratified",
        "warning": "Random split may overestimate real-time performance when samples are temporally correlated.",
        "group_count": 0,
        "session_group_count": 0,
        "legacy_group_count": 0,
    }
    return X_train, X_val, X_test, y_train, y_val, y_test, split_indices, split_meta


def choose_best_group_fold(splits, y, target_size):
    best_pair = None
    best_score = None

    for train_idx, test_idx in splits:
        score = (
            abs(len(test_idx) - target_size),
            -len(np.unique(y[test_idx])),
            -len(np.unique(y[train_idx])),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_pair = (train_idx, test_idx)

    return best_pair


def collect_group_class_sets(y, sample_sources):
    group_to_classes = {}
    for label_idx, item in zip(y, sample_sources):
        group_key = item["group_key"]
        if group_key not in group_to_classes:
            group_to_classes[group_key] = set()
        group_to_classes[group_key].add(int(label_idx))
    return group_to_classes


def find_complete_eval_groups(y, sample_sources):
    required_classes = set(int(v) for v in np.unique(y))
    group_to_classes = collect_group_class_sets(y, sample_sources)
    complete_groups = sorted(
        group_key for group_key, class_set in group_to_classes.items()
        if class_set >= required_classes
    )
    incomplete_groups = sorted(
        group_key for group_key, class_set in group_to_classes.items()
        if class_set < required_classes
    )
    return required_classes, complete_groups, incomplete_groups


def split_dataset_grouped(X, y, sample_sources):
    if StratifiedGroupKFold is None:
        raise ValueError("StratifiedGroupKFold is unavailable in this scikit-learn version.")

    groups = np.array([item["group_key"] for item in sample_sources], dtype=object)
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError(f"Need at least 3 unique groups, got {len(unique_groups)}.")

    required_classes, complete_eval_groups, incomplete_groups = find_complete_eval_groups(y, sample_sources)

    if len(complete_eval_groups) < 3:
        raise ValueError(
            "Need at least 3 complete session groups containing every class "
            f"for grouped val/test split, got {len(complete_eval_groups)} complete groups."
        )

    eval_mask = np.isin(groups, np.array(complete_eval_groups, dtype=object))
    forced_train_mask = ~eval_mask
    eval_indices = np.where(eval_mask)[0].astype(np.int32)
    forced_train_indices = np.where(forced_train_mask)[0].astype(np.int32)

    X_eval = X[eval_indices]
    y_eval = y[eval_indices]
    groups_eval = groups[eval_indices]

    outer_splits = min(5, len(np.unique(groups_eval)))
    if outer_splits < 2:
        raise ValueError("Need at least 2 group folds for test split.")

    dummy_X = np.zeros((len(y_eval), 1), dtype=np.float32)
    outer_cv = StratifiedGroupKFold(
        n_splits=outer_splits,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    outer_candidates = list(outer_cv.split(dummy_X, y_eval, groups_eval))
    eval_train_val_rel, eval_test_rel = choose_best_group_fold(
        outer_candidates,
        y_eval,
        target_size=max(1, int(round(len(y_eval) * TEST_RATIO))),
    )

    idx_train_val_eval = eval_indices[eval_train_val_rel].astype(np.int32)
    idx_test = eval_indices[eval_test_rel].astype(np.int32)

    y_train_val = y[idx_train_val_eval]
    groups_train_val = groups[idx_train_val_eval]
    unique_train_val_groups = np.unique(groups_train_val)
    inner_splits = min(5, len(unique_train_val_groups))
    if inner_splits < 2:
        raise ValueError("Need at least 2 remaining group folds for val split.")

    inner_cv = StratifiedGroupKFold(
        n_splits=inner_splits,
        shuffle=True,
        random_state=RANDOM_SEED + 1,
    )
    inner_candidates = list(inner_cv.split(
        np.zeros((len(idx_train_val_eval), 1), dtype=np.float32),
        y_train_val,
        groups_train_val,
    ))
    train_rel, val_rel = choose_best_group_fold(
        inner_candidates,
        y_train_val,
        target_size=max(1, int(round(len(idx_train_val_eval) * (VAL_RATIO / (1.0 - TEST_RATIO))))),
    )

    idx_train = idx_train_val_eval[train_rel].astype(np.int32)
    idx_val = idx_train_val_eval[val_rel].astype(np.int32)
    idx_test = idx_test.astype(np.int32)

    if forced_train_indices.size > 0:
        idx_train = np.concatenate([idx_train, forced_train_indices]).astype(np.int32)
        idx_train = np.unique(idx_train).astype(np.int32)

    split_indices = {
        "train": idx_train,
        "val": idx_val,
        "test": idx_test,
    }
    session_groups = {
        item["group_key"] for item in sample_sources
        if item["group_source"] == "collect_session_id"
    }
    legacy_groups = {
        item["group_key"] for item in sample_sources
        if item["group_source"] != "collect_session_id"
    }
    split_meta = {
        "strategy": "group_session_stratified",
        "warning": (
            "Group/session split used to reduce leakage across temporally related samples. "
            "Legacy samples without session metadata fall back to coarse index blocks. "
            "Incomplete session groups are forced into train and excluded from val/test."
        ),
        "group_count": int(len(unique_groups)),
        "session_group_count": int(len(session_groups)),
        "legacy_group_count": int(len(legacy_groups)),
        "complete_eval_group_count": int(len(complete_eval_groups)),
        "incomplete_group_count": int(len(incomplete_groups)),
        "train_group_count": int(len(np.unique(groups[idx_train]))),
        "val_group_count": int(len(np.unique(groups[idx_val]))),
        "test_group_count": int(len(np.unique(groups[idx_test]))),
    }

    return (
        X[idx_train],
        X[idx_val],
        X[idx_test],
        y[idx_train],
        y[idx_val],
        y[idx_test],
        split_indices,
        split_meta,
    )


def split_dataset(X, y, sample_sources):
    try:
        return split_dataset_grouped(X, y, sample_sources)
    except ValueError as group_error:
        try:
            result = split_dataset_random_stratified(X, y)
            result[-1]["warning"] += f" Group split fallback reason: {group_error}"
            return result
        except ValueError as e:
            raise ValueError(
                "Dataset split failed. "
                "Check per-class sample counts, split ratios, and session grouping. "
                f"Group split error: {group_error}. "
                f"Random split error: {e}"
            ) from e


def split_modalities(X):
    X_vision = X[:, :, :VISION_DIM]
    X_sensor = X[:, :, VISION_DIM:]
    return X_vision.astype(np.float32), X_sensor.astype(np.float32)


def fit_scaler(X_train, feature_dim):
    scaler = StandardScaler()
    X_train_2d = X_train.reshape(-1, feature_dim)
    scaler.fit(X_train_2d)
    return scaler


def transform_with_scaler(X, scaler, feature_dim):
    orig_shape = X.shape
    X_2d = X.reshape(-1, feature_dim)
    X_scaled = scaler.transform(X_2d)
    return X_scaled.reshape(orig_shape).astype(np.float32)


def fit_vision_scaler_preserve_zero(X_train_vision):
    vision_scaler = StandardScaler()
    X_train_2d = X_train_vision.reshape(-1, VISION_DIM)
    nonzero_mask = np.any(np.abs(X_train_2d) > 1e-6, axis=1)

    if np.any(nonzero_mask):
        vision_scaler.fit(X_train_2d[nonzero_mask])
    else:
        vision_scaler.fit(X_train_2d)

    return vision_scaler


def transform_vision_with_preserved_zero(X_vision, vision_scaler):
    orig_shape = X_vision.shape
    X_vision_2d = X_vision.reshape(-1, VISION_DIM).astype(np.float32)
    nonzero_mask = np.any(np.abs(X_vision_2d) > 1e-6, axis=1)

    X_vision_scaled = np.zeros_like(X_vision_2d, dtype=np.float32)
    if np.any(nonzero_mask):
        X_vision_scaled[nonzero_mask] = vision_scaler.transform(
            X_vision_2d[nonzero_mask]
        ).astype(np.float32)

    return X_vision_scaled.reshape(orig_shape).astype(np.float32)


def fit_sensor_scaler_preserve_flags(X_train_sensor):
    raw_scaler = StandardScaler()
    X_train_raw_2d = X_train_sensor[:, :, :RAW_SENSOR_DIM].reshape(-1, RAW_SENSOR_DIM)
    raw_scaler.fit(X_train_raw_2d)

    sensor_mean = np.concatenate(
        [
            raw_scaler.mean_.astype(np.float32),
            np.zeros(SENSOR_FLAG_DIM, dtype=np.float32),
        ]
    )
    sensor_scale = np.concatenate(
        [
            raw_scaler.scale_.astype(np.float32),
            np.ones(SENSOR_FLAG_DIM, dtype=np.float32),
        ]
    )
    sensor_scale = np.where(np.abs(sensor_scale) < 1e-8, 1.0, sensor_scale).astype(np.float32)

    return {
        "raw_scaler": raw_scaler,
        "mean_": sensor_mean,
        "scale_": sensor_scale,
    }


def transform_sensor_with_preserved_flags(X_sensor, sensor_scaler):
    orig_shape = X_sensor.shape
    X_sensor_2d = X_sensor.reshape(-1, SENSOR_DIM).astype(np.float32)

    X_sensor_raw = X_sensor_2d[:, :RAW_SENSOR_DIM]
    X_sensor_flags = X_sensor_2d[:, RAW_SENSOR_DIM:]
    X_sensor_raw_scaled = sensor_scaler["raw_scaler"].transform(X_sensor_raw).astype(np.float32)

    X_sensor_scaled = np.concatenate([X_sensor_raw_scaled, X_sensor_flags], axis=1).astype(np.float32)
    return X_sensor_scaled.reshape(orig_shape).astype(np.float32)


def build_fusion_model(num_classes):
    vision_input = layers.Input(
        shape=(SEQ_LENGTH, VISION_DIM),
        name="vision_input",
    )
    sensor_input = layers.Input(
        shape=(SEQ_LENGTH, SENSOR_DIM),
        name="sensor_input",
    )

    vision_branch = layers.LSTM(128, return_sequences=True)(vision_input)
    vision_branch = layers.Dropout(0.3)(vision_branch)
    vision_branch = layers.LSTM(64)(vision_branch)
    vision_branch = layers.Dropout(0.3)(vision_branch)

    sensor_branch = layers.LSTM(64, return_sequences=True)(sensor_input)
    sensor_branch = layers.Dropout(0.3)(sensor_branch)
    sensor_branch = layers.LSTM(32)(sensor_branch)
    sensor_branch = layers.Dropout(0.3)(sensor_branch)

    sensor_proj = layers.Dense(64, activation="relu", name="sensor_project")(sensor_branch)
    fusion_context = layers.Concatenate(name="fusion_context")([vision_branch, sensor_proj])
    sensor_gate = layers.Dense(
        64,
        activation="sigmoid",
        bias_initializer=tf.keras.initializers.Constant(-1.5),
        name="sensor_gate",
    )(fusion_context)
    sensor_delta = layers.Dense(64, activation="tanh", name="sensor_delta")(sensor_proj)
    gated_sensor = layers.Multiply(name="gated_sensor")([sensor_delta, sensor_gate])
    adapted_vision = layers.Add(name="adapted_vision")([vision_branch, gated_sensor])
    fused = layers.Concatenate(name="fusion_concat")([vision_branch, adapted_vision, sensor_proj])
    fused = layers.Dense(96, activation="relu")(fused)
    fused = layers.Dropout(0.3)(fused)
    output = layers.Dense(num_classes, activation="softmax")(fused)

    model = models.Model(
        inputs=[vision_input, sensor_input],
        outputs=output,
        name="vision_guided_sensor_gate_lstm",
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_vision_only_model(num_classes):
    vision_input = layers.Input(
        shape=(SEQ_LENGTH, VISION_DIM),
        name="vision_input",
    )

    x = layers.LSTM(128, return_sequences=True)(vision_input)
    x = layers.Dropout(0.3)(x)
    x = layers.LSTM(64)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(96, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(
        inputs=vision_input,
        outputs=output,
        name="vision_only_lstm",
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history, output_dir):
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training / Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_curve.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="train_acc")
    plt.plot(history.history["val_accuracy"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training / Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "accuracy_curve.png"))
    plt.close()


def plot_confusion_matrix(cm, labels, save_path):
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha="right")
    plt.yticks(tick_marks, labels)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def evaluate_split(model, X_inputs, y, split_name):
    loss, acc = model.evaluate(X_inputs, y, verbose=0)
    probs = model.predict(X_inputs, verbose=0)
    preds = np.argmax(probs, axis=1)

    macro_f1 = f1_score(y, preds, average="macro")
    weighted_f1 = f1_score(y, preds, average="weighted")

    print(f"\n===== {split_name} =====")
    print(f"Loss        : {loss:.4f}")
    print(f"Accuracy    : {acc:.4f}")
    print(f"Macro F1    : {macro_f1:.4f}")
    print(f"Weighted F1 : {weighted_f1:.4f}")

    return {
        "loss": float(loss),
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "preds": preds,
    }


def measure_latency_ms(model, model_inputs, warmup=10):
    if isinstance(model_inputs, list):
        sample_count = len(model_inputs[0])
        get_sample = lambda i: [arr[i:i + 1] for arr in model_inputs]
    else:
        sample_count = len(model_inputs)
        get_sample = lambda i: model_inputs[i:i + 1]

    for i in range(min(warmup, sample_count)):
        _ = model.predict(get_sample(i), verbose=0)

    times_ms = []
    for i in range(sample_count):
        start = time.perf_counter()
        _ = model.predict(get_sample(i), verbose=0)
        end = time.perf_counter()
        times_ms.append((end - start) * 1000.0)

    return float(np.mean(times_ms)), float(np.std(times_ms))


def run_experiment(
    mode,
    class_counts,
    active_actions,
    skipped_actions,
    split_meta,
    split_indices,
    sample_sources,
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    X_train_vision,
    X_val_vision,
    X_test_vision,
    X_train_sensor,
    X_val_sensor,
    X_test_sensor,
    vision_scaler,
    sensor_scaler,
):
    output_dir = resolve_output_dir(mode)
    os.makedirs(output_dir, exist_ok=True)

    combined_mean = np.concatenate(
        [vision_scaler.mean_, sensor_scaler["mean_"]]
    ).astype(np.float32)
    combined_scale = np.concatenate(
        [vision_scaler.scale_, sensor_scaler["scale_"]]
    ).astype(np.float32)

    with open(os.path.join(output_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(active_actions, f, ensure_ascii=False, indent=2)

    config = {
        "seq_length": SEQ_LENGTH,
        "vision_dim": VISION_DIM,
        "sensor_dim": SENSOR_DIM,
        "sensor_raw_dim": RAW_SENSOR_DIM,
        "sensor_flag_dim": SENSOR_FLAG_DIM,
        "sensor_flag_names": [
            "left_detected",
            "right_detected",
            "left_held",
            "right_held",
            "overlap_flag",
            "ambiguous_flag",
        ],
        "feature_dim": FEATURE_DIM,
        "input_format": None,
        "num_classes": len(active_actions),
        "actions": active_actions,
        "split_strategy": split_meta["strategy"],
        "split_warning": split_meta["warning"],
        "split_group_count": split_meta["group_count"],
        "split_session_group_count": split_meta["session_group_count"],
        "split_legacy_group_count": split_meta["legacy_group_count"],
        "min_samples_per_class": get_min_required_samples_per_class(),
        "skipped_actions": skipped_actions,
        "split_index_file": "split_indices.npz",
        "sample_source_file": "sample_sources.json",
    }
    np.savez(
        os.path.join(output_dir, "split_indices.npz"),
        train=split_indices["train"],
        val=split_indices["val"],
        test=split_indices["test"],
    )
    with open(os.path.join(output_dir, "sample_sources.json"), "w", encoding="utf-8") as f:
        json.dump(sample_sources, f, ensure_ascii=False, indent=2)

    if mode == "vision_only":
        model = build_vision_only_model(num_classes=len(active_actions))
        train_inputs = X_train_vision
        val_inputs = X_val_vision
        test_inputs = X_test_vision
        best_model_filename = "vision_only_best.keras"
        final_model_filename = "vision_only_final.keras"
        scaler_filename = "vision_scaler.npz"
        input_format = "vision_only_lstm"
        model_name = "vision_only_lstm"
    elif mode == "fusion":
        model = build_fusion_model(num_classes=len(active_actions))
        train_inputs = [X_train_vision, X_train_sensor]
        val_inputs = [X_val_vision, X_val_sensor]
        test_inputs = [X_test_vision, X_test_sensor]
        best_model_filename = "fusion_lstm_best.keras"
        final_model_filename = "fusion_lstm_final.keras"
        scaler_filename = "fusion_scaler.npz"
        input_format = "vision_guided_sensor_gate_lstm"
        model_name = "vision_guided_sensor_gate_lstm"
    else:
        raise ValueError(
            f"Unsupported mode='{mode}'. "
            "Use 'fusion' or 'vision_only'."
        )

    if mode == "vision_only":
        np.savez(
            os.path.join(output_dir, scaler_filename),
            mean=vision_scaler.mean_.astype(np.float32),
            scale=vision_scaler.scale_.astype(np.float32),
        )
    else:
        np.savez(
            os.path.join(output_dir, scaler_filename),
            mean=combined_mean,
            scale=combined_scale,
            vision_mean=vision_scaler.mean_.astype(np.float32),
            vision_scale=vision_scaler.scale_.astype(np.float32),
            sensor_mean=sensor_scaler["mean_"].astype(np.float32),
            sensor_scale=sensor_scaler["scale_"].astype(np.float32),
        )
    config["input_format"] = input_format
    config["model_type"] = model_name
    config["model_mode"] = mode
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"[Train start] {mode}")
    print("=" * 60)
    model.summary()

    cb_list = [
        callbacks.ModelCheckpoint(
            filepath=os.path.join(output_dir, best_model_filename),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print("\n===== Train =====")
    history = model.fit(
        train_inputs,
        y_train,
        validation_data=(val_inputs, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cb_list,
        verbose=1,
    )

    plot_history(history, output_dir)

    best_model_path = os.path.join(output_dir, best_model_filename)
    model = tf.keras.models.load_model(best_model_path)

    train_result = evaluate_split(
        model,
        train_inputs,
        y_train,
        "TRAIN",
    )
    val_result = evaluate_split(
        model,
        val_inputs,
        y_val,
        "VAL",
    )
    test_result = evaluate_split(
        model,
        test_inputs,
        y_test,
        "TEST",
    )

    test_preds = test_result["preds"]
    label_indices = list(range(len(active_actions)))
    report = classification_report(
        y_test,
        test_preds,
        labels=label_indices,
        target_names=active_actions,
        digits=4,
        zero_division=0,
    )
    print("\n===== TEST Classification Report =====")
    print(report)

    cm = confusion_matrix(y_test, test_preds, labels=label_indices)
    np.save(os.path.join(output_dir, "confusion_matrix.npy"), cm)
    plot_confusion_matrix(
        cm,
        active_actions,
        os.path.join(output_dir, "confusion_matrix.png"),
    )

    final_model_path = os.path.join(output_dir, final_model_filename)
    model.save(final_model_path)

    with open(os.path.join(output_dir, "train_summary.txt"), "w", encoding="utf-8") as f:
        f.write("===== Samples per class =====\n")
        for action in ACTIONS:
            f.write(f"{action:10s} : {class_counts[action]}\n")

        f.write("\n===== Trainable classes =====\n")
        f.write(", ".join(active_actions) + "\n")

        if skipped_actions:
            f.write("\n===== Skipped classes =====\n")
            for action, reason in skipped_actions.items():
                f.write(f"{action:10s} : {reason}\n")

        f.write("\n===== Split result =====\n")
        f.write(f"Train: {X_train.shape}, {y_train.shape}\n")
        f.write(f"Val  : {X_val.shape}, {y_val.shape}\n")
        f.write(f"Test : {X_test.shape}, {y_test.shape}\n")

        f.write("\n===== Split metadata =====\n")
        f.write(f"Strategy         : {split_meta['strategy']}\n")
        f.write(f"Warning          : {split_meta['warning']}\n")
        f.write(f"Group count      : {split_meta['group_count']}\n")
        f.write(f"Session groups   : {split_meta['session_group_count']}\n")
        f.write(f"Legacy groups    : {split_meta['legacy_group_count']}\n")
        f.write(f"Min/class used   : {get_min_required_samples_per_class()}\n")
        f.write(f"Split index file : {os.path.join(output_dir, 'split_indices.npz')}\n")
        f.write(f"Sample source file: {os.path.join(output_dir, 'sample_sources.json')}\n")
        f.write(f"Train count      : {len(split_indices['train'])}\n")
        f.write(f"Val count        : {len(split_indices['val'])}\n")
        f.write(f"Test count       : {len(split_indices['test'])}\n")
        if "train_group_count" in split_meta:
            f.write(f"Train groups     : {split_meta['train_group_count']}\n")
            f.write(f"Val groups       : {split_meta['val_group_count']}\n")
            f.write(f"Test groups      : {split_meta['test_group_count']}\n")

        f.write("\n===== Modal Split =====\n")
        f.write(f"Vision Train: {X_train_vision.shape}\n")
        f.write(f"Sensor Train: {X_train_sensor.shape}\n")
        f.write(f"Vision Val  : {X_val_vision.shape}\n")
        f.write(f"Sensor Val  : {X_val_sensor.shape}\n")
        f.write(f"Vision Test : {X_test_vision.shape}\n")
        f.write(f"Sensor Test : {X_test_sensor.shape}\n")

        f.write("\n===== Final metrics =====\n")
        f.write(f"TRAIN Loss        : {train_result['loss']:.4f}\n")
        f.write(f"TRAIN Accuracy    : {train_result['accuracy']:.4f}\n")
        f.write(f"TRAIN Macro F1    : {train_result['macro_f1']:.4f}\n")
        f.write(f"TRAIN Weighted F1 : {train_result['weighted_f1']:.4f}\n\n")

        f.write(f"VAL Loss          : {val_result['loss']:.4f}\n")
        f.write(f"VAL Accuracy      : {val_result['accuracy']:.4f}\n")
        f.write(f"VAL Macro F1      : {val_result['macro_f1']:.4f}\n")
        f.write(f"VAL Weighted F1   : {val_result['weighted_f1']:.4f}\n\n")

        f.write(f"TEST Loss         : {test_result['loss']:.4f}\n")
        f.write(f"TEST Accuracy     : {test_result['accuracy']:.4f}\n")
        f.write(f"TEST Macro F1     : {test_result['macro_f1']:.4f}\n")
        f.write(f"TEST Weighted F1  : {test_result['weighted_f1']:.4f}\n\n")

        f.write("===== TEST Classification Report =====\n")
        f.write(report)

    print("\n===== Training complete =====")
    print(f"Output dir       : {output_dir}")
    print(f"Best model saved : {best_model_path}")
    print(f"Loss plot saved  : {os.path.join(output_dir, 'loss_curve.png')}")
    print(f"Acc plot saved   : {os.path.join(output_dir, 'accuracy_curve.png')}")
    print(f"CM saved         : {os.path.join(output_dir, 'confusion_matrix.png')}")
    print(f"Summary saved    : {os.path.join(output_dir, 'train_summary.txt')}")
    print(f"Scaler saved     : {os.path.join(output_dir, scaler_filename)}")
    print(f"Labels saved     : {os.path.join(output_dir, 'labels.json')}")
    print(f"Split saved      : {os.path.join(output_dir, 'split_indices.npz')}")
    print(f"Sources saved    : {os.path.join(output_dir, 'sample_sources.json')}")

    return {
        "mode": mode,
        "output_dir": output_dir,
        "test_accuracy": float(test_result["accuracy"]),
        "test_macro_f1": float(test_result["macro_f1"]),
        "summary_path": os.path.join(output_dir, "train_summary.txt"),
    }


def main():
    set_seed(RANDOM_SEED)

    print("===== Load dataset =====")
    X, y, class_counts, active_actions, skipped_actions, sample_sources = load_dataset()

    print(f"Full X shape: {X.shape}")
    print(f"Full y shape: {y.shape}")
    print("\n===== Samples per class =====")
    for action in ACTIONS:
        print(f"{action:10s} : {class_counts[action]}")
    print("\n===== Trainable classes =====")
    print(", ".join(active_actions))
    if skipped_actions:
        print("\n===== Skipped classes =====")
        for action, reason in skipped_actions.items():
            print(f"{action:10s} : {reason}")

    X_train, X_val, X_test, y_train, y_val, y_test, split_indices, split_meta = split_dataset(X, y, sample_sources)

    print("\n===== Split result =====")
    print(f"Train: {X_train.shape}, {y_train.shape}")
    print(f"Val  : {X_val.shape}, {y_val.shape}")
    print(f"Test : {X_test.shape}, {y_test.shape}")

    X_train_vision, X_train_sensor = split_modalities(X_train)
    X_val_vision, X_val_sensor = split_modalities(X_val)
    X_test_vision, X_test_sensor = split_modalities(X_test)

    vision_scaler = fit_vision_scaler_preserve_zero(X_train_vision)
    sensor_scaler = fit_sensor_scaler_preserve_flags(X_train_sensor)

    X_train_vision = transform_vision_with_preserved_zero(X_train_vision, vision_scaler)
    X_val_vision = transform_vision_with_preserved_zero(X_val_vision, vision_scaler)
    X_test_vision = transform_vision_with_preserved_zero(X_test_vision, vision_scaler)

    X_train_sensor = transform_sensor_with_preserved_flags(X_train_sensor, sensor_scaler)
    X_val_sensor = transform_sensor_with_preserved_flags(X_val_sensor, sensor_scaler)
    X_test_sensor = transform_sensor_with_preserved_flags(X_test_sensor, sensor_scaler)

    if MODEL_MODE == "both":
        modes_to_run = ["vision_only", "fusion"]
    elif MODEL_MODE in {"vision_only", "fusion"}:
        modes_to_run = [MODEL_MODE]
    else:
        raise ValueError(
            f"Unsupported NSU_MODEL_MODE='{MODEL_MODE}'. "
            "Use 'both', 'fusion', or 'vision_only'."
        )

    results = []
    for mode in modes_to_run:
        results.append(
            run_experiment(
                mode=mode,
                class_counts=class_counts,
                active_actions=active_actions,
                skipped_actions=skipped_actions,
                split_meta=split_meta,
                split_indices=split_indices,
                sample_sources=sample_sources,
                X_train=X_train,
                X_val=X_val,
                X_test=X_test,
                y_train=y_train,
                y_val=y_val,
                y_test=y_test,
                X_train_vision=X_train_vision,
                X_val_vision=X_val_vision,
                X_test_vision=X_test_vision,
                X_train_sensor=X_train_sensor,
                X_val_sensor=X_val_sensor,
                X_test_sensor=X_test_sensor,
                vision_scaler=vision_scaler,
                sensor_scaler=sensor_scaler,
            )
        )

    if len(results) > 1:
        print("\n===== Combined Result Summary =====")
        for item in results:
            print(
                f"{item['mode']:12s} | "
                f"TEST Accuracy: {item['test_accuracy']:.4f} | "
                f"Macro F1: {item['test_macro_f1']:.4f} | "
                f"Summary: {item['summary_path']}"
            )


if __name__ == "__main__":
    main()
