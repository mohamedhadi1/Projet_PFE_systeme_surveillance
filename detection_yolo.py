from pathlib import Path

import cv2
from ultralytics import YOLO
from core.database import normalize_forbidden_object_name


class YOLODetector:
    MODEL_CLASSES = {
        "calculator",
        "calculatrice",
        "earphones",
        "headphones",
        "earbuds",
        "ecouteur",
        "ecouteurs",
        "smartphone",
        "phone",
        "cell phone",
        "mobile",
    }
    FORBIDDEN_CLASSES = MODEL_CLASSES
    FORBIDDEN_COLOR = (0, 0, 255)
    ALLOWED_COLOR = (0, 180, 0)

    def __init__(self, model_path="models/best_objets_interdits_yolo11.pt", conf=0.35):
        self.project_root = Path(__file__).resolve().parent
        self.model_path = Path(model_path)
        if not self.model_path.is_absolute():
            self.model_path = self.project_root / self.model_path

        self.conf = conf
        self.model = None
        self._last_prediction_failed = False

        if not self.model_path.exists():
            message = f"YOLO model file not found: {self.model_path}"
            print(message)
            raise FileNotFoundError(message)

        try:
            # Forbidden-object YOLO11 model: calculator, earphones, smartphone.
            self.model = YOLO(str(self.model_path))
        except Exception as exc:
            message = f"Failed to load YOLO model: {self.model_path}"
            print(message)
            raise RuntimeError(message) from exc

    def detect_objects(self, frame):
        self._last_prediction_failed = False

        if frame is None or not hasattr(frame, "shape"):
            return []

        try:
            results = self.model.predict(source=frame, conf=self.conf, verbose=False)
        except Exception as exc:
            self._last_prediction_failed = True
            print(f"YOLO prediction failed: {exc}")
            return []

        if not results or results[0].boxes is None:
            return []

        detections = []
        result = results[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        for box, confidence, class_id in zip(boxes, confidences, class_ids):
            class_name = self._class_name(class_id)
            nom_objet = normalize_forbidden_object_name(class_name)
            if class_name not in self.MODEL_CLASSES or not nom_objet:
                continue

            x1, y1, x2, y2 = map(int, box)
            detections.append(
                {
                    "class_name": class_name,
                    "nom_objet": nom_objet,
                    "confidence": float(confidence),
                    "bbox": [x1, y1, x2, y2],
                }
            )

        return detections

    def draw_detections(self, frame, detections):
        annotated_frame = frame.copy()
        box_thickness = 3
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.9
        text_thickness = 2
        padding = 6

        for detection in detections:
            class_name = detection["class_name"]
            nom_objet = detection.get("nom_objet") or class_name
            confidence = detection["confidence"]
            x1, y1, x2, y2 = detection["bbox"]

            color = (
                self.FORBIDDEN_COLOR
                if class_name in self.FORBIDDEN_CLASSES
                else self.ALLOWED_COLOR
            )
            label = f"{nom_objet} {confidence:.2f}"

            # Draw a clear bounding box and confidence label on the video frame.
            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                color,
                box_thickness,
            )
            (text_width, text_height), baseline = cv2.getTextSize(
                label,
                font,
                font_scale,
                text_thickness,
            )
            label_y = max(y1 - padding, text_height + baseline + padding)
            cv2.rectangle(
                annotated_frame,
                (x1, label_y - text_height - baseline - padding),
                (x1 + text_width + padding * 2, label_y + padding),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                annotated_frame,
                label,
                (x1 + padding, label_y - 2),
                font,
                font_scale,
                (255, 255, 255),
                text_thickness,
                cv2.LINE_AA,
            )

        return annotated_frame

    def process_frame(self, frame):
        try:
            detections = self.detect_objects(frame)
            if self._last_prediction_failed:
                return frame, [], []

            annotated_frame = self.draw_detections(frame, detections)
            forbidden_detections = [
                detection
                for detection in detections
                if detection["class_name"] in self.FORBIDDEN_CLASSES
            ]
            return annotated_frame, detections, forbidden_detections
        except Exception as exc:
            print(f"YOLO frame processing failed: {exc}")
            return frame, [], []

    def _class_name(self, class_id):
        names = getattr(self.model, "names", {}) or {}
        try:
            class_name = names[int(class_id)]
        except (KeyError, IndexError, TypeError):
            return ""
        return str(class_name).strip().lower().replace("_", " ")
