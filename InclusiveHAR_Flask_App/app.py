import io
import json
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, send_file, abort
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

try:
    import tensorflow as tf
except ImportError:
    tf = None

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "instance" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = "replace-this-with-a-random-secret-key"
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload limit
ALLOWED_EXTENSIONS = {".csv"}
STATISTICS = ["mean", "std", "min", "max", "range", "median", "rms"]


def load_artifacts():
    metadata_path = MODEL_DIR / "model_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            "Missing models/model_metadata.json. Export the selected model "
            "and its supporting files from the training notebook into the models folder."
        )

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    model_name = str(metadata.get("best_model_name", ""))
    if model_name == "1D CNN" or (MODEL_DIR / "best_cnn_model.keras").exists():
        if tf is None:
            raise RuntimeError("TensorFlow is required because the selected model is a CNN.")
        model_path = MODEL_DIR / "best_cnn_model.keras"
        scaling_path = MODEL_DIR / "cnn_scaling.npz"
        classes_path = MODEL_DIR / "cnn_class_labels.pkl"
        for p in (model_path, scaling_path, classes_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing CNN support file: {p.name}")
        model = tf.keras.models.load_model(model_path)
        scaling = np.load(scaling_path)
        classes = [str(c) for c in joblib.load(classes_path)]
        return {
            "metadata": metadata, "kind": "cnn", "model": model,
            "medians": scaling["medians"], "means": scaling["means"],
            "stds": scaling["stds"], "classes": classes, "encoder": None,
            "feature_columns": None,
        }

    model_path = MODEL_DIR / "best_model.pkl"
    columns_path = MODEL_DIR / "traditional_feature_columns.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            "Missing models/best_model.pkl. Export the selected best model from the notebook."
        )
    if not columns_path.exists():
        raise FileNotFoundError(
            "Missing models/traditional_feature_columns.pkl. Export the training feature schema."
        )

    model = joblib.load(model_path)
    feature_columns = joblib.load(columns_path)
    encoder_path = MODEL_DIR / "xgboost_label_encoder.pkl"
    encoder = joblib.load(encoder_path) if encoder_path.exists() else None

    # Infer whether predictions are encoded integer classes (XGBoost workflow).
    is_xgb = model_name.lower() == "xgboost" and encoder is not None
    if is_xgb:
        classes = [str(c) for c in encoder.classes_]
    else:
        classes = [str(c) for c in metadata.get("classes", [])]

    return {
        "metadata": metadata, "kind": "traditional", "model": model,
        "medians": None, "means": None, "stds": None,
        "classes": classes, "encoder": encoder if is_xgb else None,
        "feature_columns": list(feature_columns),
    }


ARTIFACT_ERROR = None
ARTIFACTS = None
try:
    ARTIFACTS = load_artifacts()
except Exception as exc:
    ARTIFACT_ERROR = str(exc)


def get_sensor_columns():
    return list((ARTIFACTS or {}).get("metadata", {}).get("sensor_columns", []))


def clean_csv(df):
    if df.empty:
        raise ValueError("The uploaded CSV contains no data rows.")

    required = get_sensor_columns()
    if not required:
        raise ValueError("The model metadata does not define sensor_columns.")

    missing = [c for c in required if c not in df.columns]
    if missing:
        preview = ", ".join(missing[:8])
        suffix = " ..." if len(missing) > 8 else ""
        raise ValueError(f"Missing required sensor columns: {preview}{suffix}")

    df = df.copy()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "UserID" not in df.columns:
        # A single uploaded recording is treated as one participant/session.
        df["UserID"] = "uploaded_session"

    df["UserID"] = df["UserID"].astype(str)
    if df["UserID"].isna().any():
        raise ValueError("UserID contains missing values.")

    # Preserve original row order: the provided dataset has no known timestamp column.
    return df


def make_inference_windows(df, window_size, window_step, sensor_columns):
    """Create label-independent sliding windows, grouped by UserID."""
    windows, owners, starts = [], [], []
    for uid, part in df.groupby("UserID", sort=False):
        part = part.reset_index(drop=True)
        values = part[sensor_columns].to_numpy(dtype=np.float32)
        if len(values) < window_size:
            continue
        for start in range(0, len(values) - window_size + 1, window_step):
            windows.append(values[start:start + window_size])
            owners.append(str(uid))
            starts.append(start)

    if not windows:
        raise ValueError(
            f"No windows could be created. Each participant/session needs at least "
            f"{window_size} rows. Check the CSV and window settings."
        )
    return np.stack(windows), np.asarray(owners), np.asarray(starts)


def impute_sequences(X, medians):
    X = X.copy()
    for j in range(X.shape[-1]):
        mask = ~np.isfinite(X[:, :, j])
        X[:, :, j][mask] = medians[j]
    return X


def sequence_features(X, sensor_columns):
    """Match the training notebook's windows_to_features feature names/order."""
    rows = []
    names = []
    for col in sensor_columns:
        names.extend([f"{col}_{stat}" for stat in STATISTICS])

    for window in X:
        with np.errstate(all="ignore"):
            mean = np.nanmean(window, axis=0)
            std = np.nanstd(window, axis=0)
            minimum = np.nanmin(window, axis=0)
            maximum = np.nanmax(window, axis=0)
            median = np.nanmedian(window, axis=0)
            rms = np.sqrt(np.nanmean(window ** 2, axis=0))
        row = []
        for j in range(len(sensor_columns)):
            row.extend([
                mean[j], std[j], minimum[j], maximum[j],
                maximum[j] - minimum[j], median[j], rms[j]
            ])
        rows.append(row)
    return pd.DataFrame(rows, columns=names).replace([np.inf, -np.inf], np.nan)


def infer_labels_for_windows(df, owners, starts, window_size):
    """Optional ground-truth evaluation if a label column was included in the upload."""
    if "label" not in df.columns:
        return None
    labels = []
    for uid, start in zip(owners, starts):
        part = df[df["UserID"] == uid].reset_index(drop=True)
        window_labels = part["label"].iloc[int(start):int(start) + window_size]
        valid = window_labels.dropna().astype(str)
        if valid.empty:
            labels.append(None)
        else:
            modes = valid.mode()
            labels.append(str(modes.iloc[0]))
    return np.asarray(labels, dtype=object)


def predict_windows(X):
    meta = ARTIFACTS["metadata"]
    if ARTIFACTS["kind"] == "cnn":
        Xp = impute_sequences(X, ARTIFACTS["medians"])
        means = ARTIFACTS["means"]
        stds = ARTIFACTS["stds"].copy()
        stds[stds == 0] = 1.0
        Xp = (Xp - means) / stds
        probs = ARTIFACTS["model"].predict(Xp, verbose=0)
        ids = np.argmax(probs, axis=1)
        labels = np.asarray([ARTIFACTS["classes"][i] for i in ids], dtype=object)
        confidence = np.max(probs, axis=1)
        return labels, confidence

    sensor_columns = list(meta["sensor_columns"])
    features = sequence_features(X, sensor_columns)
    features = features.reindex(columns=ARTIFACTS["feature_columns"])
    model = ARTIFACTS["model"]

    raw_predictions = model.predict(features)
    encoder = ARTIFACTS["encoder"]
    if encoder is not None:
        raw_predictions = encoder.inverse_transform(np.asarray(raw_predictions, dtype=int))
    labels = np.asarray([str(x) for x in raw_predictions], dtype=object)

    confidence = np.full(len(labels), np.nan, dtype=float)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        confidence = np.max(probabilities, axis=1)
    return labels, confidence


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        metadata=(ARTIFACTS or {}).get("metadata", {}),
        artifact_error=ARTIFACT_ERROR,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if ARTIFACTS is None:
        flash(f"Model is not ready: {ARTIFACT_ERROR}", "error")
        return redirect(url_for("index"))

    upload = request.files.get("file")
    if not upload or not upload.filename:
        flash("Choose a CSV file to upload.", "error")
        return redirect(url_for("index"))
    if Path(upload.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        flash("Only CSV files are supported.", "error")
        return redirect(url_for("index"))

    mode = request.form.get("mode", "batch")
    try:
        raw_df = pd.read_csv(upload)
        df = clean_csv(raw_df)

        meta = ARTIFACTS["metadata"]
        window_size = int(meta.get("window_size", 30))
        window_step = int(meta.get("window_step", 15))
        sensor_columns = get_sensor_columns()

        X, owners, starts = make_inference_windows(
            df, window_size, window_step, sensor_columns
        )
        if mode == "single":
            X = X[:1]
            owners = owners[:1]
            starts = starts[:1]

        predicted, confidence = predict_windows(X)
        output = pd.DataFrame({
            "window_number": np.arange(1, len(predicted) + 1),
            "UserID": owners,
            "start_row": starts,
            "end_row_exclusive": starts + window_size,
            "predicted_activity": predicted,
            "confidence": confidence,
        })
        output["confidence"] = output["confidence"].round(4)

        # Optional evaluation only when the uploaded CSV includes true labels.
        true_labels = infer_labels_for_windows(df, owners, starts, window_size)
        evaluation = None
        if true_labels is not None:
            valid = np.asarray([x is not None for x in true_labels])
            if valid.any():
                y_true = true_labels[valid].astype(str)
                y_pred = predicted[valid].astype(str)
                evaluation = {
                    "n": int(valid.sum()),
                    "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                    "precision_macro": round(float(precision_score(
                        y_true, y_pred, average="macro", zero_division=0
                    )), 4),
                    "recall_macro": round(float(recall_score(
                        y_true, y_pred, average="macro", zero_division=0
                    )), 4),
                    "f1_macro": round(float(f1_score(
                        y_true, y_pred, average="macro", zero_division=0
                    )), 4),
                }

        counts = output["predicted_activity"].value_counts().to_dict()
        result_id = uuid.uuid4().hex
        csv_path = RESULTS_DIR / f"{result_id}.csv"
        output.to_csv(csv_path, index=False)

        # Save a small JSON summary for the results page.
        summary_path = RESULTS_DIR / f"{result_id}.json"
        summary = {
            "model_name": str(meta.get("best_model_name", "Selected model")),
            "window_count": int(len(output)),
            "class_counts": {str(k): int(v) for k, v in counts.items()},
            "evaluation": evaluation,
            "rows": output.head(200).where(pd.notna(output), None).to_dict(orient="records"),
            "truncated": len(output) > 200,
        }
        summary_path.write_text(json.dumps(summary, allow_nan=False), encoding="utf-8")

        return render_template("results.html", summary=summary, result_id=result_id)

    except Exception as exc:
        flash(f"Could not process this CSV: {exc}", "error")
        return redirect(url_for("index"))


@app.route("/download/<result_id>", methods=["GET"])
def download(result_id):
    if not result_id.isalnum() or len(result_id) != 32:
        abort(404)
    path = RESULTS_DIR / f"{result_id}.csv"
    if not path.exists():
        abort(404)
    return send_file(
        path, as_attachment=True,
        download_name="inclusivehar_predictions.csv",
        mimetype="text/csv"
    )


@app.errorhandler(413)
def too_large(_error):
    flash("The uploaded file exceeds the 50 MB limit.", "error")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
