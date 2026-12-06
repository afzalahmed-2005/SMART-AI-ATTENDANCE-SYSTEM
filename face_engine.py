import os
from datetime import datetime, time
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parent
KNOWN_FACES_DIR = ROOT / "known_faces"
MODEL_DIR = ROOT / "models" / "sface"
DETECTOR_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"
ATTENDANCE_PATH = ROOT / "full_attendance_logs.csv"
TODAY_PATH = ROOT / "today_attendance.csv"
SIMILARITY_THRESHOLD = 0.42
ATTENDANCE_LOCK = RLock()


def image_to_bgr(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    else:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def write_csv_atomically(frame, path):
    temp_path = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp_path, index=False)
    os.replace(temp_path, path)


class FaceEngine:
    def __init__(self, known_faces_dir=KNOWN_FACES_DIR):
        if not DETECTOR_PATH.is_file() or not RECOGNIZER_PATH.is_file():
            raise FileNotFoundError(
                "The local YuNet and SFace models are missing from models/sface."
            )
        self.known_faces_dir = Path(known_faces_dir)
        self.detector = cv2.FaceDetectorYN.create(
            str(DETECTOR_PATH), "", (320, 320), 0.6, 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_PATH), "")
        self.embeddings = {}
        self.invalid_photos = []
        self.lock = RLock()
        self.load_registered_students()

    def load_registered_students(self):
        with self.lock:
            self.embeddings.clear()
            self.invalid_photos = []
            for path in sorted(self.known_faces_dir.iterdir()):
                if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                try:
                    image = image_to_bgr(path)
                    faces = self.detect(image)
                except (OSError, ValueError, cv2.error):
                    self.invalid_photos.append(path.stem)
                    continue
                if faces is None or len(faces) != 1:
                    self.invalid_photos.append(path.stem)
                    continue
                try:
                    aligned = self.recognizer.alignCrop(image, faces[0])
                    self.embeddings[path.stem] = self.recognizer.feature(aligned)
                except cv2.error:
                    self.invalid_photos.append(path.stem)

    def detect(self, image):
        with self.lock:
            self.detector.setInputSize((image.shape[1], image.shape[0]))
            _, faces = self.detector.detect(image)
            return faces

    def recognize(self, image):
        with self.lock:
            faces = self.detect(image)
            matches = []
            if faces is None:
                return image, matches

            for face in faces:
                x, y, width, height = (int(value) for value in face[:4])
                aligned = self.recognizer.alignCrop(image, face)
                embedding = self.recognizer.feature(aligned)
                best_name = None
                best_score = -1.0
                for name, known_embedding in self.embeddings.items():
                    score = float(
                        self.recognizer.match(
                            embedding, known_embedding, cv2.FaceRecognizerSF_FR_COSINE
                        )
                    )
                    if score > best_score:
                        best_name, best_score = name, score

                if best_name is not None and best_score >= SIMILARITY_THRESHOLD:
                    label = f"{best_name}  {best_score:.0%}"
                    color = (54, 190, 125)
                    matches.append((best_name, best_score))
                else:
                    label = "Unrecognized"
                    color = (70, 130, 245)

                cv2.rectangle(image, (x, y), (x + width, y + height), color, 2)
                cv2.putText(
                    image, label, (x, max(y - 10, 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA
                )
            return image, matches


def mark_present(student_name, confidence, now=None):
    now = now or datetime.now()
    date_text = now.strftime("%Y-%m-%d")
    check_in = now.strftime("%H:%M:%S")
    class_start = time(9, 0)
    late_minutes = max(
        0,
        now.hour * 60 + now.minute - (class_start.hour * 60 + class_start.minute),
    )
    columns = ["Date", "Student_Name", "Status", "Late_Minutes", "Confidence_Score"]
    record = {
        "Date": date_text,
        "Student_Name": student_name,
        "Status": "Present",
        "Late_Minutes": late_minutes,
        "Confidence_Score": round(float(confidence), 3),
    }
    daily_columns = [
        "Date", "Student_Name", "Status", "Check_In_Time",
        "Late_Minutes", "Confidence_Score",
    ]

    with ATTENDANCE_LOCK:
        if ATTENDANCE_PATH.exists():
            logs = pd.read_csv(ATTENDANCE_PATH)
            for column in columns:
                if column not in logs.columns:
                    logs[column] = "" if column in {"Date", "Student_Name", "Status"} else 0
            logs = logs[columns]
            logs["Late_Minutes"] = pd.to_numeric(logs["Late_Minutes"], errors="coerce").fillna(0.0).astype(float)
            logs["Confidence_Score"] = pd.to_numeric(
                logs["Confidence_Score"], errors="coerce"
            ).fillna(0.0).astype(float)
        else:
            logs = pd.DataFrame(columns=columns)
        same_record = (logs["Date"] == date_text) & (logs["Student_Name"] == student_name)
        if same_record.any() and logs.loc[same_record, "Status"].iloc[-1] != "Present":
            logs.loc[same_record, columns] = [record[column] for column in columns]
        elif not same_record.any():
            logs = pd.concat([logs, pd.DataFrame([record])], ignore_index=True)
        write_csv_atomically(logs, ATTENDANCE_PATH)

        if TODAY_PATH.exists():
            today = pd.read_csv(TODAY_PATH)
            for column in daily_columns:
                if column not in today.columns:
                    today[column] = "-" if column == "Check_In_Time" else 0
            today = today[daily_columns]
            today["Late_Minutes"] = pd.to_numeric(
                today["Late_Minutes"], errors="coerce"
            ).fillna(0.0).astype(float)
            today["Confidence_Score"] = pd.to_numeric(
                today["Confidence_Score"], errors="coerce"
            ).fillna(0.0).astype(float)
        else:
            today = pd.DataFrame(columns=daily_columns)
        same_daily_record = (
            (today["Date"].astype(str) == date_text)
            & (today["Student_Name"] == student_name)
        )
        if same_daily_record.any() and today.loc[same_daily_record, "Status"].iloc[-1] != "Present":
            daily_record = {**record, "Check_In_Time": check_in}
            today.loc[same_daily_record, daily_columns] = [
                daily_record[column] for column in daily_columns
            ]
            write_csv_atomically(today, TODAY_PATH)
        elif not same_daily_record.any():
            daily_record = {**record, "Check_In_Time": check_in}
            today = pd.concat([today, pd.DataFrame([daily_record])], ignore_index=True)
            write_csv_atomically(today, TODAY_PATH)
        else:
            check_in = str(today.loc[same_daily_record, "Check_In_Time"].iloc[0])
    return check_in
