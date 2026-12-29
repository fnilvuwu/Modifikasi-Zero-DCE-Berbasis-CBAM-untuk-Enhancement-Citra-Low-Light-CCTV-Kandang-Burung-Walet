import base64
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import streamlit as st

ROOT = Path(__file__).resolve().parent
EPOCH_DIRS = {"100 Epoch": ROOT / "100 Epoch", "200 Epoch": ROOT / "200 Epoch"}
ZERODCE_CBAM_DATASET_DIR = ROOT / "Dataset" / "TESIS_WALET_MURNI-4_zerodce_cbam"
if (ZERODCE_CBAM_DATASET_DIR / "content").exists():
    ZERODCE_CBAM_DATASET_DIR = ZERODCE_CBAM_DATASET_DIR / "content"
DATASET_DIRS = {
    "Original": ROOT / "Dataset" / "TESIS_WALET_MURNI-4_original",
    "Zero-DCE": ROOT / "Dataset" / "TESIS_WALET_MURNI-4_zerodce",
    "Zero-DCE + CBAM": ZERODCE_CBAM_DATASET_DIR,
}
DATASET_ORDER = ["Original", "Zero-DCE", "Zero-DCE + CBAM"]
SCENARIOS = [
    "Baseline",
    "CBAM",
    "Zero-DCE",
    "Zero-DCE + CBAM",
    "Preprocess Zero-DCE + CBAM",
]
SCENARIO_DATASETS = {
    "Baseline": "Original",
    "CBAM": "Original",
    "Zero-DCE": "Zero-DCE",
    "Zero-DCE + CBAM": "Zero-DCE",
    "Preprocess Zero-DCE + CBAM": "Zero-DCE + CBAM",
}
SPLITS = ["train", "valid", "test"]
SPLIT_LABELS = {"train": "Train", "valid": "Valid", "test": "Test"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HIST_BINS = 32
HIST_CENTERS = tuple(round((index + 0.5) * 255.0 / HIST_BINS, 1) for index in range(HIST_BINS))

st.set_page_config(
    page_title="Dashboard Penelitian Deteksi Burung Walet",
    page_icon="🐦",
    layout="wide",
)


def classify_scenario(text):
    lowered = text.lower().replace("zero-dce", "zero_dce").replace("zerodce", "zero_dce")
    has_preprocess = "preprocess" in lowered
    has_zero_dce = "zero_dce" in lowered
    has_cbam = "cbam" in lowered
    if has_preprocess and has_zero_dce and has_cbam:
        return "Preprocess Zero-DCE + CBAM"
    if has_zero_dce and has_cbam:
        return "Zero-DCE + CBAM"
    if has_zero_dce:
        return "Zero-DCE"
    if has_cbam:
        return "CBAM"
    return "Baseline"


def find_notebook(epoch_dir, scenario):
    for notebook in sorted(epoch_dir.glob("*.ipynb")):
        if classify_scenario(notebook.name) == scenario:
            return notebook
    return None


def discover_models():
    models = []
    for epoch_name, epoch_dir in EPOCH_DIRS.items():
        if not epoch_dir.exists():
            continue
        match = re.search(r"(\d+)", epoch_name)
        epochs = int(match.group(1)) if match else 0
        for csv_path in sorted(epoch_dir.rglob("results.csv")):
            run_dir = csv_path.parent
            scenario = classify_scenario(str(csv_path.relative_to(epoch_dir)))
            weights_dir = run_dir / "weights"
            eval_dirs = sorted(
                [
                    path
                    for path in run_dir.parent.iterdir()
                    if path.is_dir()
                    and path.name.lower().startswith("val")
                    and any(path.iterdir())
                ],
                key=lambda path: (0 if path.name.lower() == "val" else 1, path.name),
            )
            models.append(
                {
                    "key": f"{epochs}:{scenario}",
                    "epochs": epochs,
                    "scenario": scenario,
                    "dataset": SCENARIO_DATASETS[scenario],
                    "run_dir": run_dir,
                    "results_csv": csv_path,
                    "weights_best": weights_dir / "best.pt",
                    "weights_last": weights_dir / "last.pt",
                    "args_yaml": run_dir / "args.yaml",
                    "notebook": find_notebook(epoch_dir, scenario),
                    "eval_dirs": eval_dirs,
                }
            )
    models.sort(key=lambda item: (item["epochs"], SCENARIOS.index(item["scenario"])))
    return models


def model_label(model):
    return f"{model['epochs']} Epoch • {model['scenario']}"


def pick_column(df, must_include, exclude=()):
    for column in df.columns:
        lowered = column.strip().lower()
        if all(token in lowered for token in must_include) and not any(
            token in lowered for token in exclude
        ):
            return column
    return None


@st.cache_data(show_spinner=False)
def load_results(csv_path):
    raw = pd.read_csv(csv_path)
    raw.columns = [column.strip() for column in raw.columns]
    mapping = {
        "epoch": pick_column(raw, ("epoch",)),
        "time_sec": pick_column(raw, ("time",)),
        "precision": pick_column(raw, ("precision",)),
        "recall": pick_column(raw, ("recall",)),
        "map50": pick_column(raw, ("map50",), ("95",)),
        "map50_95": pick_column(raw, ("map50", "95")),
        "train_box_loss": pick_column(raw, ("train", "box_loss")),
        "train_cls_loss": pick_column(raw, ("train", "cls_loss")),
        "train_dfl_loss": pick_column(raw, ("train", "dfl_loss")),
        "val_box_loss": pick_column(raw, ("val", "box_loss")),
        "val_cls_loss": pick_column(raw, ("val", "cls_loss")),
        "val_dfl_loss": pick_column(raw, ("val", "dfl_loss")),
    }
    output = pd.DataFrame()
    for name, column in mapping.items():
        if column is not None:
            output[name] = pd.to_numeric(raw[column], errors="coerce")
    if "epoch" not in output.columns:
        return pd.DataFrame()
    output = output.dropna(subset=["epoch"]).reset_index(drop=True)
    if output.empty:
        return output
    output["epoch"] = output["epoch"].astype(int)
    for name in ("precision", "recall", "map50", "map50_95"):
        if name not in output.columns:
            output[name] = np.nan
    output["fitness"] = 0.1 * output["map50"] + 0.9 * output["map50_95"]
    return output


ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
TEST_METRICS_RE = re.compile(
    r"^\s*all\s+(\d+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)",
    re.MULTILINE,
)
TEST_SCAN_RE = re.compile(r"(TESIS_WALET_MURNI-4(?:_zerodce_cbam|_zerodce)?)[/\\]test")
TEST_DATA_RE = re.compile(r"(TESIS_WALET_MURNI-4(?:_zerodce_cbam|_zerodce)?)[/\\]data\.yaml")


def dataset_name_from_token(token):
    lowered = token.lower()
    if "zerodce_cbam" in lowered:
        return "Zero-DCE + CBAM"
    if "zerodce" in lowered:
        return "Zero-DCE"
    return "Original"


@st.cache_data(show_spinner=False)
def parse_notebook_test_evals(notebook_path):
    notebook = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    evals = []
    for cell in notebook.get("cells", []):
        source = "".join(cell.get("source", []))
        if "model.val" not in source:
            continue
        chunks = []
        for output in cell.get("outputs", []) or []:
            if "text" in output:
                text = output["text"]
                chunks.append("".join(text) if isinstance(text, list) else str(text))
            data = output.get("data")
            if isinstance(data, dict) and "text/plain" in data:
                text = data["text/plain"]
                chunks.append("".join(text) if isinstance(text, list) else str(text))
        combined = ANSI_RE.sub("", "\n".join(chunks))
        matches = list(TEST_METRICS_RE.finditer(combined))
        if not matches:
            continue
        images, instances, precision, recall, map50, map50_95 = matches[-1].groups()
        scan = TEST_SCAN_RE.search(combined) or TEST_DATA_RE.search(source)
        dataset = dataset_name_from_token(scan.group(1)) if scan else "Original"
        evals.append(
            {
                "dataset": dataset,
                "images": int(images),
                "instances": int(instances),
                "precision": float(precision),
                "recall": float(recall),
                "map50": float(map50),
                "map50_95": float(map50_95),
            }
        )
    return tuple(evals)


def get_test_evals(model):
    notebook = model.get("notebook")
    if not notebook:
        return ()
    return parse_notebook_test_evals(str(notebook))


def primary_test_eval(evals, dataset):
    for evaluation in evals:
        if evaluation["dataset"] == dataset:
            return evaluation
    return evals[-1] if evals else None


def build_summary(models):
    rows = []
    for model in models:
        results = load_results(str(model["results_csv"]))
        if results.empty:
            continue
        best = results.loc[results["fitness"].idxmax()]
        evals = get_test_evals(model)
        primary = primary_test_eval(evals, model["dataset"])
        rows.append(
            {
                "Epoch": model["epochs"],
                "Skenario": model["scenario"],
                "Dataset": model["dataset"],
                "Epoch Terbaik": int(best["epoch"]),
                "P (val)": float(best["precision"]),
                "R (val)": float(best["recall"]),
                "mAP50 (val)": float(best["map50"]),
                "mAP50-95 (val)": float(best["map50_95"]),
                "P (test)": float(primary["precision"]) if primary else np.nan,
                "R (test)": float(primary["recall"]) if primary else np.nan,
                "mAP50 (test)": float(primary["map50"]) if primary else np.nan,
                "mAP50-95 (test)": float(primary["map50_95"]) if primary else np.nan,
            }
        )
    return pd.DataFrame(rows)


def show_table(df, decimals=3):
    display = df.copy()
    column_config = {}
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].round(decimals)
            column_config[column] = st.column_config.NumberColumn(format=f"%.{decimals}f")
    kwargs = {"hide_index": True, "use_container_width": True}
    if column_config:
        kwargs["column_config"] = column_config
    st.dataframe(display, **kwargs)


def show_svg(path, caption=None, max_width=None):
    file_path = Path(path)
    if not file_path.exists():
        return False
    svg = file_path.read_text(encoding="utf-8", errors="replace")
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    style = "width:100%;height:auto;display:block;"
    if max_width:
        style = f"width:100%;max-width:{max_width}px;height:auto;display:block;"
    st.markdown(
        f'<img src="data:image/svg+xml;base64,{encoded}" style="{style}" alt="{caption or file_path.name}">',
        unsafe_allow_html=True,
    )
    if caption:
        st.caption(caption)
    return True


def show_image_file(path, caption=None):
    file_path = Path(path)
    if not file_path.exists():
        return False
    st.image(str(file_path), caption=caption, use_container_width=True)
    return True


@st.cache_data(show_spinner=False)
def list_image_names(dataset, split):
    image_dir = DATASET_DIRS[dataset] / split / "images"
    if not image_dir.exists():
        return ()
    return tuple(
        sorted(
            path.name
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    )


def image_path(dataset, split, name):
    return DATASET_DIRS[dataset] / split / "images" / name


def label_path(dataset, split, name):
    return DATASET_DIRS[dataset] / split / "labels" / f"{Path(name).stem}.txt"


@st.cache_data(show_spinner="Menghitung statistik anotasi...")
def dataset_split_stats(dataset, split):
    names = list_image_names(dataset, split)
    per_image = []
    missing_labels = 0
    for name in names:
        path = label_path(dataset, split, name)
        if path.exists():
            count = sum(
                1
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.strip()
            )
        else:
            count = 0
            missing_labels += 1
        per_image.append(count)
    total = int(sum(per_image))
    return {
        "images": len(names),
        "label_files": len(names) - missing_labels,
        "instances": total,
        "avg_objects": float(total / len(names)) if names else 0.0,
        "min_objects": int(min(per_image)) if per_image else 0,
        "max_objects": int(max(per_image)) if per_image else 0,
        "per_image": per_image,
    }


@st.cache_data(show_spinner=False)
def pairing_stats(split):
    original = set(list_image_names("Original", split))
    comparisons = {}
    for dataset in DATASET_ORDER[1:]:
        other = set(list_image_names(dataset, split))
        matched = sorted(original & other)
        compared = 0
        identical = 0
        for name in matched:
            original_label = label_path("Original", split, name)
            other_label = label_path(dataset, split, name)
            if original_label.exists() and other_label.exists():
                compared += 1
                if original_label.read_text(encoding="utf-8", errors="replace").strip() == other_label.read_text(
                    encoding="utf-8", errors="replace"
                ).strip():
                    identical += 1
        comparisons[dataset] = {
            "images": len(other),
            "matched": len(matched),
            "only_original": len(original - other),
            "only_dataset": len(other - original),
            "labels_compared": compared,
            "labels_identical": identical,
        }
    return {"original": len(original), "comparisons": comparisons}


def luminance_array(image):
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    return 0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2]


def luminance_entropy(lum):
    histogram, _ = np.histogram(lum, bins=256, range=(0.0, 255.0))
    histogram = histogram[histogram > 0].astype(np.float64)
    if histogram.size == 0:
        return 0.0
    probabilities = histogram / histogram.sum()
    return float(-(probabilities * np.log2(probabilities)).sum())


def luminance_stats_from_image(image):
    lum = luminance_array(image)
    return {
        "width": image.width,
        "height": image.height,
        "mean": float(lum.mean()),
        "contrast": float(lum.std()),
        "entropy": luminance_entropy(lum),
    }


@st.cache_data(show_spinner="Menganalisis kualitas citra (luminansi)...")
def dataset_image_stats(dataset, split, sample_size):
    names = list_image_names(dataset, split)
    total = len(names)
    empty_result = {
        "total_images": total,
        "sampled": 0,
        "mean_brightness": 0.0,
        "std_across_images": 0.0,
        "mean_contrast": 0.0,
        "mean_entropy": 0.0,
        "hist": [0.0] * HIST_BINS,
    }
    if total == 0:
        return empty_result
    if sample_size and sample_size < total:
        indices = np.linspace(0, total - 1, int(sample_size)).astype(int)
        picked = [names[index] for index in indices]
    else:
        picked = list(names)
    means = []
    contrasts = []
    entropies = []
    histogram_sum = np.zeros(HIST_BINS, dtype=np.float64)
    for name in picked:
        try:
            with Image.open(image_path(dataset, split, name)) as image:
                lum = luminance_array(image)
        except Exception:
            continue
        means.append(float(lum.mean()))
        contrasts.append(float(lum.std()))
        entropies.append(luminance_entropy(lum))
        histogram, _ = np.histogram(lum, bins=HIST_BINS, range=(0.0, 255.0))
        histogram_sum += histogram
    if not means:
        return empty_result
    if histogram_sum.sum() > 0:
        histogram_sum = histogram_sum / histogram_sum.sum()
    return {
        "total_images": total,
        "sampled": len(means),
        "mean_brightness": float(np.mean(means)),
        "std_across_images": float(np.std(means)),
        "mean_contrast": float(np.mean(contrasts)),
        "mean_entropy": float(np.mean(entropies)),
        "hist": histogram_sum.tolist(),
    }


def read_yolo_labels(path):
    file_path = Path(path)
    if not file_path.exists():
        return []
    labels = []
    for line in file_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            labels.append(
                (
                    int(float(parts[0])),
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                    float(parts[4]),
                )
            )
        except ValueError:
            continue
    return labels


def draw_yolo_overlay(image, labels):
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    line_width = max(2, int(min(width, height) / 320))
    for _, center_x, center_y, box_width, box_height in labels:
        x1 = (center_x - box_width / 2.0) * width
        y1 = (center_y - box_height / 2.0) * height
        x2 = (center_x + box_width / 2.0) * width
        y2 = (center_y + box_height / 2.0) * height
        draw.rectangle(
            [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
            outline=(255, 64, 64),
            width=line_width,
        )
    return canvas


@st.cache_data(show_spinner=False, max_entries=8)
def read_bytes(path):
    return Path(path).read_bytes()


def parse_simple_yaml(text):
    parsed = {}
    for line in text.splitlines():
        if not line or line.lstrip().startswith(("#", "-")):
            continue
        if line[0] in (" ", "\t"):
            continue
        if ":" in line:
            key, value = line.split(":", 1)
            parsed[key.strip()] = value.strip()
    return parsed


@st.cache_resource(show_spinner="Memuat model YOLO...")
def load_model(weights_path):
    from ultralytics import YOLO

    return YOLO(weights_path)


def tensor_to_numpy(values):
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy"):
        values = values.numpy()
    return np.asarray(values)


def detect_image(model, image, confidence):
    results = model.predict(image, imgsz=640, conf=confidence, verbose=False)
    result = results[0]
    annotated_bgr = result.plot()
    annotated_rgb = annotated_bgr[..., ::-1].copy()
    rows = []
    boxes = result.boxes
    if boxes is not None and len(boxes) > 0:
        xyxy = tensor_to_numpy(boxes.xyxy)
        confidences = tensor_to_numpy(boxes.conf)
        classes = tensor_to_numpy(boxes.cls).astype(int)
        names = result.names
        for (x1, y1, x2, y2), score, class_id in zip(xyxy, confidences, classes):
            if isinstance(names, dict):
                name = names.get(int(class_id), str(class_id))
            else:
                name = names[int(class_id)]
            rows.append(
                {
                    "Objek": name,
                    "Confidence": float(score),
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2),
                }
            )
    detections = pd.DataFrame(rows, columns=["Objek", "Confidence", "x1", "y1", "x2", "y2"])
    if not detections.empty:
        detections["Confidence"] = detections["Confidence"].round(3)
        for column in ("x1", "y1", "x2", "y2"):
            detections[column] = detections[column].round(1)
    return annotated_rgb, detections


def show_detection_result(annotated, detections):
    st.image(annotated, caption=f"Hasil deteksi — {len(detections)} objek", use_container_width=True)
    if detections.empty:
        st.info("Tidak ada objek yang terdeteksi pada threshold ini.")
        return
    cards = st.columns(3)
    cards[0].metric("Jumlah objek", len(detections))
    cards[1].metric("Rata-rata confidence", f"{detections['Confidence'].mean():.3f}")
    cards[2].metric("Confidence tertinggi", f"{detections['Confidence'].max():.3f}")
    with st.expander("Detail bounding box"):
        show_table(detections)


def process_video(model, uploaded_video, confidence):
    import os
    import subprocess
    import tempfile

    import cv2

    temp_dir = tempfile.mkdtemp(prefix="walet_")
    input_path = os.path.join(temp_dir, "input_video.mp4")
    output_path = os.path.join(temp_dir, "output_video.mp4")
    with open(input_path, "wb") as handle:
        handle.write(uploaded_video.getbuffer())
    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        st.error("Gagal membuka video.")
        return
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    progress = st.progress(0)
    status = st.empty()
    frame_index = 0
    while capture.isOpened():
        ok, frame = capture.read()
        if not ok:
            break
        frame_index += 1
        results = model.predict(frame, imgsz=640, conf=confidence, verbose=False)
        annotated = results[0].plot()
        writer.write(annotated)
        if total_frames > 0:
            percent = min(int(frame_index / total_frames * 100), 100)
            progress.progress(percent)
            status.text(f"Memproses frame {frame_index}/{total_frames} ({percent}%)")
    capture.release()
    writer.release()
    final_path = output_path
    try:
        converted_path = os.path.join(temp_dir, "final_output.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                output_path,
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "fast",
                converted_path,
            ],
            check=True,
            capture_output=True,
        )
        final_path = converted_path
    except Exception:
        pass
    progress.progress(100)
    status.empty()
    try:
        video_bytes = Path(final_path).read_bytes()
    except Exception as error:
        st.error(f"Gagal membaca video hasil: {error}")
        return
    st.success("Deteksi video selesai.")
    st.video(video_bytes)
    st.download_button(
        "Unduh video hasil (MP4)",
        data=video_bytes,
        file_name="hasil_deteksi_walet.mp4",
        mime="video/mp4",
        key="download_video",
    )


def page_overview():
    st.title("🐦 Dashboard Penelitian Deteksi Burung Walet")
    st.caption(
        "Modifikasi Zero-DCE Berbasis CBAM untuk Enhancement Citra Low-Light CCTV Inframerah pada Kandang Burung Walet — YOLO12n"
    )

    models = discover_models()
    dataset_totals = {
        dataset: sum(dataset_split_stats(dataset, split)["images"] for split in SPLITS)
        for dataset in DATASET_ORDER
    }
    instances_totals = {
        dataset: sum(dataset_split_stats(dataset, split)["instances"] for split in SPLITS)
        for dataset in DATASET_ORDER
    }
    summary = build_summary(models) if models else pd.DataFrame()

    top = st.columns(5)
    top[0].metric("Gambar Original", f"{dataset_totals['Original']:,}")
    top[1].metric("Gambar Zero-DCE", f"{dataset_totals['Zero-DCE']:,}")
    top[2].metric("Gambar Zero-DCE + CBAM", f"{dataset_totals['Zero-DCE + CBAM']:,}")
    top[3].metric(
        "Total model",
        f"{len(models)}",
        help="5 skenario × 2 konfigurasi epoch",
    )
    if not summary.empty and "mAP50-95 (test)" in summary.columns and summary["mAP50-95 (test)"].notna().any():
        best_row = summary.loc[summary["mAP50-95 (test)"].idxmax()]
        top[4].metric(
            "Test mAP50-95 terbaik",
            f"{best_row['mAP50-95 (test)']:.3f}",
            help=f"{best_row['Epoch']} Epoch · {best_row['Skenario']}",
        )
    else:
        top[4].metric("Test mAP50-95 terbaik", "-")

    st.subheader("Statistik Dataset")
    dataset_rows = []
    for dataset in DATASET_ORDER:
        for split in SPLITS:
            stats = dataset_split_stats(dataset, split)
            dataset_rows.append(
                {
                    "Dataset": dataset,
                    "Split": SPLIT_LABELS[split],
                    "Gambar": stats["images"],
                    "Objek walet": stats["instances"],
                    "Rata-rata objek/gambar": round(stats["avg_objects"], 2),
                    "Maks objek/gambar": stats["max_objects"],
                }
            )
    show_table(pd.DataFrame(dataset_rows), decimals=2)
    st.caption(
        "Total objek walet: "
        + " · ".join(
            f"{dataset} {instances_totals[dataset]:,}" for dataset in DATASET_ORDER
        )
        + " (anotasi identik)."
    )

    if summary.empty:
        st.warning("Tidak menemukan results.csv pada folder '100 Epoch' atau '200 Epoch'.")
        return

    st.subheader("Peringkat Model")
    show_table(summary)

    if "mAP50-95 (test)" in summary.columns and summary["mAP50-95 (test)"].notna().any():
        best_test = summary.loc[summary["mAP50-95 (test)"].idxmax()]
        best_val = summary.loc[summary["mAP50-95 (val)"].idxmax()]
        st.success(
            f"**Terbaik (test)** — {best_test['Epoch']} Epoch · {best_test['Skenario']} "
            f"(mAP50 {best_test['mAP50 (test)']:.3f}, mAP50-95 {best_test['mAP50-95 (test)']:.3f}). "
            f"**Terbaik (val)** — {best_val['Epoch']} Epoch · {best_val['Skenario']} "
            f"(mAP50-95 {best_val['mAP50-95 (val)']:.3f})."
        )
    else:
        st.info("Metrik test belum tersedia di notebook.")

    st.subheader("Grafik Perbandingan")
    tab_test_chart, tab_val_chart = st.tabs(
        ["Skor Test (mAP50-95)", "Skor Validasi Terbaik (mAP50-95)"]
    )
    with tab_test_chart:
        if "mAP50-95 (test)" in summary.columns:
            pivot = summary.pivot_table(
                index="Skenario",
                columns="Epoch",
                values="mAP50-95 (test)",
                aggfunc="first",
            ).reindex(SCENARIOS)
            pivot.columns = [f"{int(column)} Epoch" for column in pivot.columns]
            if pivot.notna().any().any():
                st.bar_chart(pivot)
            else:
                st.info("Data test mAP50-95 tidak tersedia.")
    with tab_val_chart:
        pivot_val = summary.pivot_table(
            index="Skenario",
            columns="Epoch",
            values="mAP50-95 (val)",
            aggfunc="first",
        ).reindex(SCENARIOS)
        pivot_val.columns = [f"{int(column)} Epoch" for column in pivot_val.columns]
        st.bar_chart(pivot_val)

    with st.expander("Keterangan skenario penelitian"):
        st.markdown(
            "- **Baseline** — YOLO12n pada citra Original (tanpa enhancement).\n"
            "- **CBAM** — YOLO12n + CBAM pada citra Original.\n"
            "- **Zero-DCE** — YOLO12n pada citra hasil enhancement Zero-DCE.\n"
            "- **Zero-DCE + CBAM** — YOLO12n + CBAM pada citra hasil enhancement Zero-DCE.\n"
            "- **Preprocess Zero-DCE + CBAM** — YOLO12n pada citra hasil preprocessing Zero-DCE yang dimodifikasi CBAM."
        )


def page_comparison():
    st.title("📊 Perbandingan Model")
    models = discover_models()
    if not models:
        st.warning("Belum ada model yang ditemukan.")
        return

    epoch_options = sorted({model["epochs"] for model in models})
    left, right = st.columns(2)
    with left:
        selected_epochs = st.multiselect(
            "Konfigurasi epoch",
            epoch_options,
            default=epoch_options,
            format_func=lambda value: f"{value} Epoch",
        )
    with right:
        selected_scenarios = st.multiselect("Skenario", SCENARIOS, default=SCENARIOS)

    filtered = [
        model
        for model in models
        if model["epochs"] in selected_epochs and model["scenario"] in selected_scenarios
    ]
    if not filtered:
        st.info("Pilih minimal satu model.")
        return

    summary = build_summary(filtered)
    if summary.empty:
        st.warning("Data results.csv tidak dapat dibaca untuk model terpilih.")
        return

    st.subheader("Ringkasan metrik")
    show_table(summary)

    st.subheader("Kurva Metrik Validasi")
    metric_options = {
        "mAP@0.5:0.95": "map50_95",
        "mAP@0.5": "map50",
        "Precision": "precision",
        "Recall": "recall",
    }
    metric_label = st.selectbox("Metrik", list(metric_options.keys()), key="comparison_metric")
    metric_key = metric_options[metric_label]
    curves = {}
    for model in filtered:
        results = load_results(str(model["results_csv"]))
        if results.empty or metric_key not in results.columns:
            continue
        curves[model_label(model)] = results.set_index("epoch")[metric_key]
    if curves:
        curve_df = pd.concat(curves, axis=1)
        curve_df.index.name = "Epoch"
        st.line_chart(curve_df)

    st.subheader("Perbandingan Skor Akhir")
    val_tab, test_tab = st.tabs(["Validasi (epoch terbaik)", "Test set (notebook)"])
    with val_tab:
        val_columns = {
            "mAP50-95": "mAP50-95 (val)",
            "mAP50": "mAP50 (val)",
            "Precision": "P (val)",
            "Recall": "R (val)",
        }
        chosen_val = st.selectbox(
            "Metrik validasi", list(val_columns.keys()), key="comparison_val_metric"
        )
        val_column = val_columns[chosen_val]
        labels_index = (
            summary["Epoch"].astype(str) + " Epoch · " + summary["Skenario"]
        )
        bar_val = summary.set_index(labels_index)[[val_column]].dropna()
        bar_val.index.name = "Model"
        bar_val.columns = [chosen_val]
        if bar_val.empty:
            st.info("Data validasi tidak tersedia.")
        else:
            st.bar_chart(bar_val)
    with test_tab:
        test_columns = {
            "mAP50-95": "mAP50-95 (test)",
            "mAP50": "mAP50 (test)",
            "Precision": "P (test)",
            "Recall": "R (test)",
        }
        chosen_test = st.selectbox(
            "Metrik test", list(test_columns.keys()), key="comparison_test_metric"
        )
        test_column = test_columns[chosen_test]
        labels_index = (
            summary["Epoch"].astype(str) + " Epoch · " + summary["Skenario"]
        )
        bar_test = summary.set_index(labels_index)[[test_column]].dropna()
        bar_test.index.name = "Model"
        bar_test.columns = [chosen_test]
        if bar_test.empty:
            st.info("Data test tidak tersedia.")
        else:
            st.bar_chart(bar_test)

    st.subheader("Kurva Loss")
    loss_options = {
        "Train box loss": "train_box_loss",
        "Train cls loss": "train_cls_loss",
        "Train dfl loss": "train_dfl_loss",
        "Val box loss": "val_box_loss",
        "Val cls loss": "val_cls_loss",
        "Val dfl loss": "val_dfl_loss",
    }
    loss_label = st.selectbox("Komponen loss", list(loss_options.keys()), key="comparison_loss")
    loss_key = loss_options[loss_label]
    loss_curves = {}
    for model in filtered:
        results = load_results(str(model["results_csv"]))
        if results.empty or loss_key not in results.columns:
            continue
        loss_curves[model_label(model)] = results.set_index("epoch")[loss_key]
    if loss_curves:
        loss_df = pd.concat(loss_curves, axis=1)
        loss_df.index.name = "Epoch"
        st.line_chart(loss_df)

    st.subheader("Evaluasi Test (dari notebook)")
    test_rows = []
    for model in filtered:
        for evaluation in get_test_evals(model):
            test_rows.append(
                {
                    "Epoch": model["epochs"],
                    "Skenario": model["scenario"],
                    "Dataset uji": evaluation["dataset"],
                    "Sesuai dataset latih": "Ya" if evaluation["dataset"] == model["dataset"] else "Tidak",
                    "Gambar": evaluation["images"],
                    "Objek": evaluation["instances"],
                    "P": evaluation["precision"],
                    "R": evaluation["recall"],
                    "mAP50": evaluation["map50"],
                    "mAP50-95": evaluation["map50_95"],
                }
            )
    if test_rows:
        show_table(pd.DataFrame(test_rows))
    else:
        st.info("Data evaluasi test tidak ditemukan di notebook.")

    if "Baseline" in selected_scenarios and summary["mAP50-95 (test)"].notna().any():
        delta_rows = []
        for epoch in sorted(summary["Epoch"].unique()):
            subset = summary[summary["Epoch"] == epoch]
            baseline_values = subset.loc[subset["Skenario"] == "Baseline", "mAP50-95 (test)"]
            baseline = (
                float(baseline_values.iloc[0])
                if len(baseline_values) and pd.notna(baseline_values.iloc[0])
                else np.nan
            )
            for _, row in subset.iterrows():
                value = row["mAP50-95 (test)"]
                delta = value - baseline if pd.notna(value) and pd.notna(baseline) else np.nan
                delta_percent = (delta / baseline * 100.0) if pd.notna(delta) and baseline else np.nan
                delta_rows.append(
                    {
                        "Epoch": int(row["Epoch"]),
                        "Skenario": row["Skenario"],
                        "mAP50-95 (test)": value,
                        "Δ vs Baseline": delta,
                        "Δ (%)": delta_percent,
                    }
                )
        st.subheader("Peningkatan terhadap Baseline (test)")
        show_table(pd.DataFrame(delta_rows))


def page_model_detail():
    st.title("🔎 Detail Model")
    models = discover_models()
    if not models:
        st.warning("Belum ada model yang ditemukan.")
        return

    labels = [model_label(model) for model in models]
    selected_label = st.selectbox("Pilih model", labels)
    model = models[labels.index(selected_label)]
    results = load_results(str(model["results_csv"]))
    if results.empty:
        st.error("File results.csv kosong atau tidak dapat dibaca.")
        return
    best = results.loc[results["fitness"].idxmax()]
    last = results.iloc[-1]
    evals = get_test_evals(model)
    primary = primary_test_eval(evals, model["dataset"])
    run_dir = model["run_dir"]
    curve_specs = [
        ("BoxPR_curve.svg", "Precision–Recall Curve"),
        ("BoxF1_curve.svg", "F1 Curve"),
        ("BoxP_curve.svg", "Precision Curve"),
        ("BoxR_curve.svg", "Recall Curve"),
    ]

    st.subheader(selected_label)
    st.caption(f"Dataset latih: **{model['dataset']}** · Folder: `{run_dir}`")

    cards = st.columns(5)
    cards[0].metric("Test mAP50", f"{primary['map50']:.3f}" if primary else "-")
    cards[1].metric("Test mAP50-95", f"{primary['map50_95']:.3f}" if primary else "-")
    cards[2].metric("Val mAP50 (terbaik)", f"{best['map50']:.3f}")
    cards[3].metric("Val mAP50-95 (terbaik)", f"{best['map50_95']:.3f}")
    cards[4].metric("Epoch terbaik", f"{int(best['epoch'])}")
    if primary:
        st.caption(
            f"Test (dataset {primary['dataset']}): Precision {primary['precision']:.3f} · Recall {primary['recall']:.3f} · "
            f"{primary['images']} gambar · {primary['instances']} objek"
        )

    args_path = model["args_yaml"]
    if Path(args_path).exists():
        with st.expander("Konfigurasi training (args.yaml)"):
            config = parse_simple_yaml(
                Path(args_path).read_text(encoding="utf-8", errors="replace")
            )
            keys = [
                "model",
                "data",
                "epochs",
                "batch",
                "imgsz",
                "optimizer",
                "lr0",
                "lrf",
                "patience",
                "save_period",
                "seed",
                "amp",
                "workers",
                "cos_lr",
                "warmup_epochs",
                "close_mosaic",
            ]
            config_rows = [
                {"Parameter": key, "Nilai": config.get(key, "-")} for key in keys if key in config
            ]
            if config_rows:
                st.dataframe(
                    pd.DataFrame(config_rows), hide_index=True, use_container_width=True
                )

    tab_training, tab_validation, tab_test, tab_batches, tab_downloads = st.tabs(
        ["📈 Kurva Training", "✅ Validasi", "🧪 Evaluasi Test", "🖼️ Batch Visual", "⬇️ Weight & Artefak"]
    )

    with tab_training:
        metric_df = results.set_index("epoch")[
            ["precision", "recall", "map50", "map50_95"]
        ].rename(
            columns={
                "precision": "Precision",
                "recall": "Recall",
                "map50": "mAP@0.5",
                "map50_95": "mAP@0.5:0.95",
            }
        )
        metric_df.index.name = "Epoch"
        st.markdown("**Metrik validasi per epoch**")
        st.line_chart(metric_df)
        loss_columns = [
            column
            for column in [
                "train_box_loss",
                "train_cls_loss",
                "train_dfl_loss",
                "val_box_loss",
                "val_cls_loss",
                "val_dfl_loss",
            ]
            if column in results.columns
        ]
        if loss_columns:
            loss_df = results.set_index("epoch")[loss_columns].rename(
                columns={
                    "train_box_loss": "Train box",
                    "train_cls_loss": "Train cls",
                    "train_dfl_loss": "Train dfl",
                    "val_box_loss": "Val box",
                    "val_cls_loss": "Val cls",
                    "val_dfl_loss": "Val dfl",
                }
            )
            loss_df.index.name = "Epoch"
            st.markdown("**Loss per epoch**")
            st.line_chart(loss_df)
        st.markdown("**Ringkasan epoch**")
        summary_rows = pd.DataFrame(
            [
                {
                    "Epoch": int(best["epoch"]),
                    "Jenis": "Terbaik (fitness)",
                    "Precision": best["precision"],
                    "Recall": best["recall"],
                    "mAP50": best["map50"],
                    "mAP50-95": best["map50_95"],
                },
                {
                    "Epoch": int(last["epoch"]),
                    "Jenis": "Terakhir",
                    "Precision": last["precision"],
                    "Recall": last["recall"],
                    "mAP50": last["map50"],
                    "mAP50-95": last["map50_95"],
                },
            ]
        )
        show_table(summary_rows)
        if Path(run_dir / "results.svg").exists():
            with st.expander("Lihat results.svg bawaan Ultralytics"):
                show_svg(run_dir / "results.svg", "results.svg")

    with tab_validation:
        st.caption("Kurva dan confusion matrix validasi (split valid) dari folder run training.")
        curve_columns = st.columns(2)
        for index, (file_name, caption) in enumerate(curve_specs):
            with curve_columns[index % 2]:
                show_svg(run_dir / file_name, caption)
        matrix_columns = st.columns(2)
        with matrix_columns[0]:
            show_svg(run_dir / "confusion_matrix.svg", "Confusion Matrix")
        with matrix_columns[1]:
            show_svg(run_dir / "confusion_matrix_normalized.svg", "Confusion Matrix (normalized)")
        st.markdown("**Visual batch validasi**")
        for batch_index in (0, 1):
            pair_columns = st.columns(2)
            with pair_columns[0]:
                show_image_file(
                    run_dir / f"val_batch{batch_index}_labels.jpg",
                    f"Ground truth — batch {batch_index}",
                )
            with pair_columns[1]:
                show_image_file(
                    run_dir / f"val_batch{batch_index}_pred.jpg",
                    f"Prediksi — batch {batch_index}",
                )

    with tab_test:
        if not evals:
            st.info("Data evaluasi test tidak ditemukan di notebook.")
        else:
            eval_rows = [
                {
                    "Dataset uji": evaluation["dataset"],
                    "Sesuai dataset latih": "Ya" if evaluation["dataset"] == model["dataset"] else "Tidak",
                    "Gambar": evaluation["images"],
                    "Objek": evaluation["instances"],
                    "Precision": evaluation["precision"],
                    "Recall": evaluation["recall"],
                    "mAP50": evaluation["map50"],
                    "mAP50-95": evaluation["map50_95"],
                }
                for evaluation in evals
            ]
            st.markdown("**Metrik test (model.val split=test)**")
            show_table(pd.DataFrame(eval_rows))

        eval_dirs = model["eval_dirs"]
        if not eval_dirs:
            st.info("Folder evaluasi (val / val-2) tidak ditemukan.")
        for index, eval_dir in enumerate(eval_dirs):
            evaluation = evals[index] if index < len(evals) else None
            dataset_name = evaluation["dataset"] if evaluation else eval_dir.name
            with st.expander(
                f"Evaluasi test — {dataset_name} ({eval_dir.name})", expanded=index == 0
            ):
                if evaluation:
                    st.caption(
                        f"P {evaluation['precision']:.3f} · R {evaluation['recall']:.3f} · "
                        f"mAP50 {evaluation['map50']:.3f} · mAP50-95 {evaluation['map50_95']:.3f} · "
                        f"{evaluation['images']} gambar · {evaluation['instances']} objek"
                    )
                matrix_columns = st.columns(2)
                with matrix_columns[0]:
                    show_svg(eval_dir / "confusion_matrix.svg", "Confusion Matrix")
                with matrix_columns[1]:
                    show_svg(
                        eval_dir / "confusion_matrix_normalized.svg",
                        "Confusion Matrix (normalized)",
                    )
                curve_columns = st.columns(2)
                for curve_index, (file_name, caption) in enumerate(curve_specs):
                    with curve_columns[curve_index % 2]:
                        show_svg(eval_dir / file_name, caption)
                for batch_index in (0, 1):
                    pair_columns = st.columns(2)
                    with pair_columns[0]:
                        show_image_file(
                            eval_dir / f"val_batch{batch_index}_labels.jpg",
                            f"Ground truth — batch {batch_index}",
                        )
                    with pair_columns[1]:
                        show_image_file(
                            eval_dir / f"val_batch{batch_index}_pred.jpg",
                            f"Prediksi — batch {batch_index}",
                        )

    with tab_batches:
        labels_overview = run_dir / "labels.jpg"
        if labels_overview.exists():
            st.markdown("**Distribusi label dataset (labels.jpg)**")
            st.image(str(labels_overview), use_container_width=True)
        st.markdown("**Sampel batch training**")
        batch_files = sorted(run_dir.glob("train_batch*.jpg"))[:6]
        if batch_files:
            batch_columns = st.columns(3)
            for index, batch_file in enumerate(batch_files):
                with batch_columns[index % 3]:
                    st.image(
                        str(batch_file),
                        caption=batch_file.name,
                        use_container_width=True,
                    )
        else:
            st.info("Tidak ada gambar batch training.")

    with tab_downloads:
        slug = model["scenario"].lower().replace(" ", "_").replace("+", "plus")
        weight_columns = st.columns(2)
        weight_specs = [
            (weight_columns[0], "best.pt", Path(model["weights_best"])),
            (weight_columns[1], "last.pt", Path(model["weights_last"])),
        ]
        for column, label, weight_path in weight_specs:
            with column:
                if weight_path.exists():
                    size_mb = weight_path.stat().st_size / 1_048_576
                    st.download_button(
                        f"Unduh {label} ({size_mb:.1f} MB)",
                        data=read_bytes(str(weight_path)),
                        file_name=f"{model['epochs']}Epoch_{slug}_{label}",
                        mime="application/octet-stream",
                        key=f"download_{model['key']}_{label}".replace(" ", "_"),
                    )
                else:
                    st.caption(f"{label} tidak tersedia.")
        artifact_columns = st.columns(2)
        with artifact_columns[0]:
            if Path(model["results_csv"]).exists():
                st.download_button(
                    "Unduh results.csv",
                    data=read_bytes(str(model["results_csv"])),
                    file_name=f"{model['epochs']}Epoch_{slug}_results.csv",
                    mime="text/csv",
                    key=f"download_csv_{model['key']}".replace(" ", "_"),
                )
        with artifact_columns[1]:
            if Path(args_path).exists():
                st.download_button(
                    "Unduh args.yaml",
                    data=read_bytes(str(args_path)),
                    file_name=f"{model['epochs']}Epoch_{slug}_args.yaml",
                    mime="text/yaml",
                    key=f"download_args_{model['key']}".replace(" ", "_"),
                )


def page_dataset():
    st.title("🖼️ Inspeksi Dataset: Original, Zero-DCE, Zero-DCE + CBAM")
    st.caption(
        "Membandingkan citra CCTV inframerah original dengan citra hasil enhancement Zero-DCE dan Zero-DCE + CBAM. Anotasi bounding box walet identik untuk ketiga dataset."
    )

    pairing = {split: pairing_stats(split) for split in SPLITS}
    total_original = sum(pairing[split]["original"] for split in SPLITS)
    total_images = {
        dataset: sum(pairing[split]["comparisons"][dataset]["images"] for split in SPLITS)
        for dataset in DATASET_ORDER[1:]
    }
    total_matched = {
        dataset: sum(pairing[split]["comparisons"][dataset]["matched"] for split in SPLITS)
        for dataset in DATASET_ORDER[1:]
    }
    total_compared = {
        dataset: sum(
            pairing[split]["comparisons"][dataset]["labels_compared"] for split in SPLITS
        )
        for dataset in DATASET_ORDER[1:]
    }
    total_identical = {
        dataset: sum(
            pairing[split]["comparisons"][dataset]["labels_identical"] for split in SPLITS
        )
        for dataset in DATASET_ORDER[1:]
    }

    cards = st.columns(5)
    cards[0].metric("Gambar Original", f"{total_original:,}")
    cards[1].metric("Gambar Zero-DCE", f"{total_images['Zero-DCE']:,}")
    cards[2].metric("Gambar Zero-DCE + CBAM", f"{total_images['Zero-DCE + CBAM']:,}")
    cards[3].metric(
        "Pasangan nama cocok",
        " / ".join(f"{total_matched[dataset]:,}" for dataset in DATASET_ORDER[1:]),
        help="Original ↔ Zero-DCE / Original ↔ Zero-DCE + CBAM",
    )
    cards[4].metric(
        "Anotasi identik",
        " / ".join(
            f"{total_identical[dataset]:,}/{total_compared[dataset]:,}"
            for dataset in DATASET_ORDER[1:]
        ),
        help="Zero-DCE / Zero-DCE + CBAM",
    )

    tab_stats, tab_compare, tab_labels = st.tabs(
        ["📋 Statistik Dataset", "🔍 Perbandingan Gambar", "🏷️ Anotasi"]
    )

    with tab_stats:
        st.markdown("**Ringkasan per split**")
        rows = []
        for dataset in DATASET_ORDER:
            for split in SPLITS:
                stats = dataset_split_stats(dataset, split)
                rows.append(
                    {
                        "Dataset": dataset,
                        "Split": SPLIT_LABELS[split],
                        "Gambar": stats["images"],
                        "File label": stats["label_files"],
                        "Objek walet": stats["instances"],
                        "Rata-rata objek": round(stats["avg_objects"], 2),
                        "Min objek": stats["min_objects"],
                        "Maks objek": stats["max_objects"],
                    }
                )
        show_table(pd.DataFrame(rows), decimals=2)

        st.markdown("**Kecocokan pasangan dataset**")
        pair_rows = []
        for split in SPLITS:
            stats = pairing[split]
            for dataset, comparison in stats["comparisons"].items():
                pair_rows.append(
                    {
                        "Split": SPLIT_LABELS[split],
                        "Dataset pembanding": dataset,
                        "Gambar Original": stats["original"],
                        "Gambar pembanding": comparison["images"],
                        "Nama cocok": comparison["matched"],
                        "Hanya Original": comparison["only_original"],
                        "Hanya pembanding": comparison["only_dataset"],
                        "Label identik": f"{comparison['labels_identical']}/{comparison['labels_compared']}",
                    }
                )
        st.dataframe(pd.DataFrame(pair_rows), hide_index=True, use_container_width=True)

        st.markdown("**Analisis kualitas citra (luminansi)**")
        quality_controls = st.columns(2)
        with quality_controls[0]:
            quality_split = st.selectbox(
                "Split untuk analisis",
                SPLITS,
                index=2,
                format_func=lambda split: SPLIT_LABELS[split],
                key="quality_split",
            )
        with quality_controls[1]:
            sample_size = st.slider(
                "Jumlah sampel gambar per dataset",
                min_value=10,
                max_value=200,
                value=60,
                step=10,
            )
        quality_stats = {
            dataset: dataset_image_stats(dataset, quality_split, sample_size)
            for dataset in DATASET_ORDER
        }
        quality_rows = []
        for name, stats in quality_stats.items():
            quality_rows.append(
                {
                    "Dataset": name,
                    "Gambar tersedia": stats["total_images"],
                    "Sampel dianalisis": stats["sampled"],
                    "Rata-rata kecerahan": stats["mean_brightness"],
                    "Simpangan kecerahan": stats["std_across_images"],
                    "Kontras rata-rata": stats["mean_contrast"],
                    "Entropi rata-rata": stats["mean_entropy"],
                }
            )
        show_table(pd.DataFrame(quality_rows))

        result_columns = st.columns(2)
        with result_columns[0]:
            brightness_df = pd.DataFrame(
                {
                    "Rata-rata kecerahan": [
                        quality_stats[dataset]["mean_brightness"]
                        for dataset in DATASET_ORDER
                    ]
                },
                index=DATASET_ORDER,
            )
            brightness_df.index.name = "Dataset"
            st.caption("Rata-rata kecerahan (luminansi 0–255)")
            st.bar_chart(brightness_df)
        with result_columns[1]:
            hist_df = pd.DataFrame(
                {
                    dataset: quality_stats[dataset]["hist"]
                    for dataset in DATASET_ORDER
                },
                index=list(HIST_CENTERS),
            )
            hist_df.index.name = "Luminansi"
            st.caption("Distribusi intensitas luminansi (0–255)")
            st.line_chart(hist_df)

    with tab_compare:
        controls = st.columns(2)
        with controls[0]:
            split = st.selectbox(
                "Split",
                SPLITS,
                index=2,
                format_func=lambda value: SPLIT_LABELS[value],
                key="compare_split",
            )
        original_names = list_image_names("Original", split)
        with controls[1]:
            query = st.text_input("Cari nama file", "", key="compare_search")
        filtered_names = (
            [name for name in original_names if query.lower() in name.lower()]
            if query
            else list(original_names)
        )
        if not filtered_names:
            st.info("Tidak ada file yang cocok.")
        else:
            name = st.selectbox(
                f"Pilih gambar ({len(filtered_names)} dari {len(original_names)})",
                filtered_names,
                key="compare_file",
            )
            show_boxes = st.checkbox("Tampilkan bounding box anotasi walet", value=False)
            available = [
                dataset
                for dataset in DATASET_ORDER
                if image_path(dataset, split, name).exists()
            ]
            if not available:
                st.warning("Gambar tidak ditemukan untuk nama file ini.")
            else:
                images = {
                    dataset: Image.open(image_path(dataset, split, name)).convert("RGB")
                    for dataset in available
                }
                labels = (
                    read_yolo_labels(label_path("Original", split, name))
                    if "Original" in images
                    else []
                )
                image_columns = st.columns(len(available))
                for column, dataset in zip(image_columns, available):
                    display = (
                        draw_yolo_overlay(images[dataset], labels)
                        if show_boxes
                        else images[dataset]
                    )
                    with column:
                        st.image(
                            display,
                            caption=f"{dataset} — {name}",
                            use_container_width=True,
                        )
                metrics = {
                    dataset: luminance_stats_from_image(image)
                    for dataset, image in images.items()
                }
                original_metrics = metrics.get("Original")
                metric_rows = []
                for label, key in (
                    ("Rata-rata kecerahan", "mean"),
                    ("Kontras (std)", "contrast"),
                    ("Entropi", "entropy"),
                ):
                    row = {"Metrik": label}
                    for dataset in available:
                        row[dataset] = f"{metrics[dataset][key]:.2f}"
                    if original_metrics is not None:
                        for dataset in available:
                            if dataset == "Original":
                                continue
                            row[f"Δ {dataset}"] = (
                                f"{metrics[dataset][key] - original_metrics[key]:+.2f}"
                            )
                    metric_rows.append(row)
                label_row = {"Metrik": "Jumlah objek (label)"}
                for dataset in available:
                    label_row[dataset] = str(len(labels))
                metric_rows.append(label_row)
                resolution_row = {"Metrik": "Resolusi"}
                for dataset in available:
                    resolution_row[dataset] = (
                        f"{metrics[dataset]['width']}×{metrics[dataset]['height']}"
                    )
                metric_rows.append(resolution_row)
                st.dataframe(pd.DataFrame(metric_rows), hide_index=True, use_container_width=True)

    with tab_labels:
        st.caption("Format label YOLO: `class cx cy w h` (ternormalisasi 0–1), 1 kelas: `walet`.")
        split = st.selectbox(
            "Split",
            SPLITS,
            index=0,
            format_func=lambda value: SPLIT_LABELS[value],
            key="labels_split",
        )
        stats = dataset_split_stats("Original", split)
        distribution = pd.Series(stats["per_image"])
        counts = distribution.value_counts().sort_index()
        counts.index.name = "Objek per gambar"
        counts.name = "Jumlah gambar"
        st.markdown("**Distribusi jumlah objek walet per gambar**")
        st.bar_chart(counts.to_frame())
        info_columns = st.columns(4)
        info_columns[0].metric("Gambar", f"{stats['images']:,}")
        info_columns[1].metric("Objek walet", f"{stats['instances']:,}")
        info_columns[2].metric("Rata-rata objek/gambar", f"{stats['avg_objects']:.2f}")
        info_columns[3].metric("Maks objek/gambar", f"{stats['max_objects']:,}")
        identical_text = " · ".join(
            f"Original vs {dataset}: {pairing[split]['comparisons'][dataset]['labels_identical']}/"
            f"{pairing[split]['comparisons'][dataset]['labels_compared']}"
            for dataset in DATASET_ORDER[1:]
        )
        st.caption(
            f"Label identik di split {SPLIT_LABELS[split]} — {identical_text}."
        )


def page_inference():
    st.title("🎯 Deteksi Burung Walet")
    st.caption(
        "Jalankan inferensi YOLO12n pada gambar, video, atau kamera menggunakan weight terbaik dari salah satu model."
    )
    models = discover_models()
    if not models:
        st.warning("Belum ada model/weight yang ditemukan.")
        return
    labels = [model_label(model) for model in models]
    default_index = 0
    summary = build_summary(models)
    if not summary.empty and summary["mAP50-95 (test)"].notna().any():
        best_row = summary.loc[summary["mAP50-95 (test)"].idxmax()]
        best_label = f"{int(best_row['Epoch'])} Epoch • {best_row['Skenario']}"
        if best_label in labels:
            default_index = labels.index(best_label)
    selected_label = st.selectbox("Model", labels, index=default_index)
    model_info = models[labels.index(selected_label)]
    weights = Path(model_info["weights_best"])
    if not weights.exists():
        st.error(f"Weight tidak ditemukan: {weights}")
        return
    confidence = st.slider(
        "Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05
    )
    input_mode = st.radio("Sumber input", ["Gambar", "Video", "Kamera"], horizontal=True)
    model = load_model(str(weights))

    if input_mode == "Gambar":
        uploaded = st.file_uploader(
            "Unggah gambar", type=["jpg", "jpeg", "png", "bmp", "webp"]
        )
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Input", use_container_width=True)
            if st.button("Jalankan deteksi", type="primary", key="detect_image"):
                with st.spinner("Menjalankan inferensi..."):
                    annotated, detections = detect_image(model, image, confidence)
                show_detection_result(annotated, detections)
    elif input_mode == "Video":
        uploaded_video = st.file_uploader(
            "Unggah video", type=["mp4", "mov", "avi", "mkv"]
        )
        if uploaded_video is not None:
            st.video(uploaded_video)
            if st.button(
                "Jalankan deteksi pada video", type="primary", key="detect_video"
            ):
                process_video(model, uploaded_video, confidence)
    else:
        camera_photo = st.camera_input("Ambil gambar dengan kamera")
        if camera_photo is not None:
            image = Image.open(camera_photo).convert("RGB")
            st.image(image, caption="Input kamera", use_container_width=True)
            if st.button("Jalankan deteksi", type="primary", key="detect_camera"):
                with st.spinner("Menjalankan inferensi..."):
                    annotated, detections = detect_image(model, image, confidence)
                show_detection_result(annotated, detections)


def main():
    pages = [
        st.Page(page_overview, title="Ringkasan", icon="🏠", default=True),
        st.Page(page_comparison, title="Perbandingan Model", icon="📊"),
        st.Page(page_model_detail, title="Detail Model", icon="🔎"),
        st.Page(page_dataset, title="Inspeksi Dataset", icon="🖼️"),
        st.Page(page_inference, title="Deteksi Walet", icon="🎯"),
    ]
    navigation = st.navigation(pages)
    navigation.run()


if __name__ == "__main__":
    main()
