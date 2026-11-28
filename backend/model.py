
from pathlib import Path
import onnxruntime as ort
import numpy as np
from PIL import Image

# Locate the exported ONNX model
MODEL_PATH = Path(__file__).parent / "exp.onnx"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

# Load the ONNX model
session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

print("FaceTrack AI model loaded successfully!")


def preprocess_image(image: Image.Image):
    """Prepare an image for the ONNX model."""

    original_width, original_height = image.size
    image = image.convert("RGB")

    scale = min(640 / original_width, 640 / original_height)

    new_width = int(round(original_width * scale))
    new_height = int(round(original_height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    canvas = Image.new("RGB", (640, 640), (114, 114, 114))

    pad_x = (640 - new_width) // 2
    pad_y = (640 - new_height) // 2

    canvas.paste(image, (pad_x, pad_y))

    image_array = np.array(canvas, dtype=np.float32)
    image_array = image_array / 255.0
    image_array = np.transpose(image_array, (2, 0, 1))
    image_array = np.expand_dims(image_array, axis=0)

    return (
        image_array, scale, pad_x, pad_y,
        original_width, original_height
    )


def predict_image(image: Image.Image, confidence_threshold=0.25):
    """Run face detection using the ONNX model."""

    (
        input_tensor, scale, pad_x, pad_y,
        original_width, original_height
    ) = preprocess_image(image)

       outputs = session.run(None, {input_name: input_tensor})
    print("Model output shape:", outputs[0].shape)
    print("First prediction values:", outputs[0][0][:, :5])
    predictions = outputs[0][0]

    detections = []

    for prediction in predictions.T:
        x_center, y_center, width, height, confidence = prediction

        if confidence < confidence_threshold:
            continue

        x1 = (x_center - width / 2 - pad_x) / scale
        y1 = (y_center - height / 2 - pad_y) / scale
        x2 = (x_center + width / 2 - pad_x) / scale
        y2 = (y_center + height / 2 - pad_y) / scale

        x1 = max(0, min(original_width, x1))
        y1 = max(0, min(original_height, y1))
        x2 = max(0, min(original_width, x2))
        y2 = max(0, min(original_height, y2))

        detections.append({
            "label": "Pascal",
            "confidence": float(confidence),
            "box": [float(x1), float(y1), float(x2), float(y2)]
        })

    return apply_nms(detections)


def apply_nms(detections, iou_threshold=0.45):
    """Remove overlapping duplicate detections."""

    if not detections:
        return []

    boxes = np.array(
        [item["box"] for item in detections],
        dtype=np.float32
    )

    scores = np.array(
        [item["confidence"] for item in detections],
        dtype=np.float32
    )

    x1, y1, x2, y2 = boxes.T

    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        current = order[0]
        keep.append(current)

        remaining = order[1:]

        if remaining.size == 0:
            break

        xx1 = np.maximum(x1[current], x1[remaining])
        yy1 = np.maximum(y1[current], y1[remaining])
        xx2 = np.minimum(x2[current], x2[remaining])
        yy2 = np.minimum(y2[current], y2[remaining])

        intersection = (
            np.maximum(0, xx2 - xx1) *
            np.maximum(0, yy2 - yy1)
        )

        union = areas[current] + areas[remaining] - intersection

        iou = np.divide(
            intersection,
            union,
            out=np.zeros_like(intersection),
            where=union > 0
        )

        order = remaining[iou <= iou_threshold]

    return [detections[i] for i in keep]
