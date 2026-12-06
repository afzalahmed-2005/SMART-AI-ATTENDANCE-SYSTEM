import os
import io
from datetime import datetime

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

# AVIF support is optional; install pillow-avif-plugin to enable it.
try:
    import pillow_avif  # noqa: F401
    AVIF_AVAILABLE = True
except Exception:
    AVIF_AVAILABLE = False

# TensorFlow/DeepFace may be blocked by Windows Application Control.
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
    DEEPFACE_ERROR = None
except Exception as exc:
    DeepFace = None
    DEEPFACE_AVAILABLE = False
    DEEPFACE_ERROR = str(exc)

st.set_page_config(page_title="AI Smart Attendance & Data Mining System",
                   page_icon="🎓", layout="wide")

KNOWN_DIR = "known_faces"
MODELS_DIR = "saved_models"
TODAY_FILE = "today_attendance.csv"
LOG_FILE = "full_attendance_logs.csv"
os.makedirs(KNOWN_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def load_image(upload):
    """Read uploaded image bytes, including AVIF when plugin is installed."""
    try:
        image = Image.open(io.BytesIO(upload.getvalue()))
        image.load()
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            "Image decode nahi hui. Paint mein photo khol kar JPG/PNG mein Save As karein. "
            "AVIF ke liye pillow-avif-plugin install karein."
        ) from exc


def load_model(path, label):
    if not os.path.exists(path):
        return None
    try:
        return joblib.load(path)
    except Exception as exc:
        st.warning(f"{label} load nahi hua: {exc}")
        return None


def read_log():
    columns = ["Date", "Student_Name", "Status", "Check_In_Time",
               "Late_Minutes", "Confidence_Score"]
    if not os.path.exists(LOG_FILE):
        return pd.DataFrame(columns=columns)
    try:
        df = pd.read_csv(LOG_FILE)
    except Exception as exc:
        st.error(f"{LOG_FILE} read nahi ho saki: {exc}")
        return pd.DataFrame(columns=columns)

    defaults = {"Date": "", "Student_Name": "", "Status": "Absent",
                "Check_In_Time": "-", "Late_Minutes": 0,
                "Confidence_Score": 0.0}
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default
    df["Late_Minutes"] = pd.to_numeric(df["Late_Minutes"], errors="coerce").fillna(0)
    df["Confidence_Score"] = pd.to_numeric(
        df["Confidence_Score"], errors="coerce").fillna(0.0)
    return df


def save_daily_log(today_df):
    old = read_log()
    combined = pd.concat([old, today_df], ignore_index=True)
    combined = combined.drop_duplicates(["Date", "Student_Name"], keep="last")
    combined.to_csv(LOG_FILE, index=False)


def registered_students():
    return sorted(os.path.splitext(f)[0] for f in os.listdir(KNOWN_DIR)
                  if f.lower().endswith((".jpg", ".jpeg", ".png")))


# Load available trained models safely.
scaler = load_model(os.path.join(MODELS_DIR, "scaler.pkl"), "Scaler")
kmeans = load_model(os.path.join(MODELS_DIR, "kmeans_model.pkl"), "K-Means")
iso_model = load_model(os.path.join(MODELS_DIR, "isolation_forest_model.pkl"),
                       "Isolation Forest")
label_map = load_model(os.path.join(MODELS_DIR, "cluster_labels.pkl"),
                       "Cluster labels")

st.title("🎓 AI-Based Smart Attendance & Student Behavior Analytics System")
st.write("Face Recognition (Facenet512) + K-Means + Isolation Forest")

if not AVIF_AVAILABLE:
    st.info("AVIF plugin nahi mila. JPG/PNG uploads use karein, ya terminal mein "
            "`python -m pip install pillow-avif-plugin` chalayein.")
if not DEEPFACE_AVAILABLE:
    st.warning("DeepFace/TensorFlow load nahi hua. Face Recognition filhaal disabled hai; "
               "baqi app ke tabs available rahenge.")
    with st.expander("TensorFlow / DeepFace error details"):
        st.code(DEEPFACE_ERROR or "Unknown error")

tab1, tab2, tab3, tab4 = st.tabs([
    "📸 Mark Attendance", "📊 Attendance & K-Means",
    "🚨 Anomaly Detection", "➕ Register Student"
])

# TAB 1: FACE RECOGNITION
with tab1:
    st.subheader("Classroom / Student Photo se Attendance")
    students = registered_students()
    st.info(f"Registered Students ({len(students)}): " +
            (", ".join(students) if students else "Koi student register nahi"))

    if not DEEPFACE_AVAILABLE:
        st.error("Face recognition TensorFlow/DeepFace import error ki wajah se band hai. "
                 "Windows ne DLL block ki ho to app.py akela us policy ko bypass nahi kar sakta.")
    else:
        upload = st.file_uploader("Classroom photo upload karein",
                                  type=["jpg", "jpeg", "png", "avif"],
                                  key="attendance_upload")
        if upload is not None:
            try:
                rgb = load_image(upload)
                st.image(rgb, caption="Uploaded photo", use_container_width=True)
                if st.button("Recognize Faces & Mark Attendance", type="primary"):
                    if not students:
                        st.warning("Pehle Register Student tab mein photo add karein.")
                    else:
                        temp_path = "temp_capture.jpg"
                        rgb.save(temp_path, format="JPEG", quality=95)
                        image_bgr = cv2.imread(temp_path)
                        if image_bgr is None:
                            st.error("OpenCV photo read nahi kar saka.")
                        else:
                            now = datetime.now()
                            present = {}
                            with st.spinner("Faces detect aur match ho rahe hain..."):
                                try:
                                    results = DeepFace.find(
                                        img_path=temp_path, db_path=KNOWN_DIR,
                                        model_name="Facenet512",
                                        detector_backend="opencv",
                                        enforce_detection=True, silent=True)
                                    if not isinstance(results, list):
                                        results = [results]
                                    for match_df in results:
                                        if match_df is None or match_df.empty:
                                            continue
                                        best = match_df.iloc[0]
                                        identity = str(best.get("identity", ""))
                                        if not identity:
                                            continue
                                        name = os.path.splitext(os.path.basename(identity))[0]
                                        keys = ["source_x", "source_y", "source_w", "source_h"]
                                        if all(k in best.index for k in keys):
                                            x, y, w, h = [int(best[k]) for k in keys]
                                            cv2.rectangle(image_bgr, (x, y), (x+w, y+h),
                                                          (0, 255, 0), 2)
                                            cv2.putText(image_bgr, f"{name} (Present)",
                                                        (x, max(20, y-10)),
                                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                                        (0, 255, 0), 2)
                                        distance = best.get("distance", np.nan)
                                        # This is only a rough indicator, not a calibrated probability.
                                        score = max(0.0, 1.0-float(distance)) if pd.notna(distance) else 0.0
                                        present[name] = {
                                            "time": now.strftime("%H:%M:%S"),
                                            "score": score}
                                except Exception as exc:
                                    st.error(f"Face recognition error: {exc}")
                                    st.stop()

                            date_text = now.strftime("%Y-%m-%d")
                            rows = []
                            for name in students:
                                match = present.get(name)
                                rows.append({
                                    "Date": date_text,
                                    "Student_Name": name,
                                    "Status": "Present" if match else "Absent",
                                    "Check_In_Time": match["time"] if match else "-",
                                    "Late_Minutes": 0,
                                    "Confidence_Score": match["score"] if match else 0.0
                                })
                            today_df = pd.DataFrame(rows)
                            today_df.to_csv(TODAY_FILE, index=False)
                            save_daily_log(today_df)
                            left, right = st.columns([1.2, 1])
                            with left:
                                st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
                                         caption="Face recognition result",
                                         use_container_width=True)
                            with right:
                                st.markdown("### Today's Attendance")
                                st.dataframe(today_df, use_container_width=True)
                                st.download_button(
                                    "⬇️ Download Attendance CSV",
                                    today_df.to_csv(index=False).encode("utf-8"),
                                    file_name=f"attendance_{date_text}.csv",
                                    mime="text/csv")
                            st.success("Aaj ki attendance save ho gayi.")
            except ValueError as exc:
                st.error(str(exc))

# TAB 2: K-MEANS ANALYTICS
with tab2:
    st.subheader("Attendance Percentage & Student Segmentation")
    log_df = read_log()
    if log_df.empty:
        st.warning("Attendance log khaali hai. Pehle attendance records banayein.")
    else:
        log_df = log_df.drop_duplicates(["Date", "Student_Name"], keep="last")
        stats = log_df.groupby("Student_Name").agg(
            Total_Classes=("Date", "count"),
            Present_Days=("Status", lambda x: (x == "Present").sum()),
            Absent_Days=("Status", lambda x: (x == "Absent").sum()),
            Avg_Late_Minutes=("Late_Minutes", "mean"),
            Avg_Face_Confidence=("Confidence_Score", "mean")
        ).reset_index()
        stats["Avg_Late_Minutes"] = stats["Avg_Late_Minutes"].fillna(0).round(1)
        stats["Avg_Face_Confidence"] = stats["Avg_Face_Confidence"].fillna(0).round(3)
        stats["Attendance_Percentage"] = (
            stats["Present_Days"] / stats["Total_Classes"].replace(0, np.nan) * 100
        ).fillna(0).round(2)
        stats["Exam_Eligibility"] = np.where(
            stats["Attendance_Percentage"] >= 75, "Eligible", "Short Attendance")

        if scaler is not None and kmeans is not None:
            try:
                features = stats[["Attendance_Percentage", "Avg_Late_Minutes"]]
                stats["Cluster_ID"] = kmeans.predict(scaler.transform(features))
                if label_map is not None:
                    stats["Behavior_Category"] = stats["Cluster_ID"].map(label_map).fillna("Unlabelled")
                else:
                    stats["Behavior_Category"] = stats["Cluster_ID"].astype(str)
            except Exception as exc:
                st.warning(f"K-Means model aur input features match nahi kar rahe: {exc}")
        else:
            st.info("K-Means model files nahi mile; attendance percentage phir bhi calculate hogi.")

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Students", len(stats))
        c2.metric("Average Attendance", f"{stats['Attendance_Percentage'].mean():.1f}%")
        c3.metric("Exam Eligible (75%+)",
                  int((stats["Attendance_Percentage"] >= 75).sum()))
        st.dataframe(stats.sort_values("Attendance_Percentage", ascending=False),
                     use_container_width=True)
        st.bar_chart(stats.set_index("Student_Name")["Attendance_Percentage"])

# TAB 3: ISOLATION FOREST
with tab3:
    st.subheader("Suspicious / Anomalous Attendance")
    log_df = read_log()
    if iso_model is None:
        st.warning("saved_models/isolation_forest_model.pkl nahi mila.")
    elif log_df.empty:
        st.warning("Pehle attendance records generate karein.")
    else:
        present_df = log_df[log_df["Status"].astype(str).str.lower() == "present"].copy()
        if present_df.empty:
            st.info("Koi Present record nahi mila.")
        else:
            try:
                features = present_df[["Late_Minutes", "Confidence_Score"]]
                present_df["Anomaly"] = iso_model.predict(features)
                present_df["Record_Type"] = present_df["Anomaly"].map(
                    {1: "Normal", -1: "Suspicious / Anomaly"})
                suspicious = present_df[present_df["Anomaly"] == -1]
                st.metric("Suspicious Entries", len(suspicious))
                st.dataframe(suspicious, use_container_width=True)
                st.scatter_chart(present_df, x="Late_Minutes",
                                 y="Confidence_Score", color="Record_Type")
            except Exception as exc:
                st.error(f"Isolation Forest input/model mismatch: {exc}")

# TAB 4: REGISTER STUDENT
with tab4:
    st.subheader("Add New Student to Face Database")
    name_input = st.text_input("Student Name (e.g. Afzal_Ahmed)")
    photo = st.file_uploader("Clear face photo upload karein",
                             type=["jpg", "jpeg", "png", "avif"],
                             key="register_upload")
    if st.button("Save Student", type="primary"):
        if not name_input.strip():
            st.error("Student ka naam likhein.")
        elif photo is None:
            st.error("Student ki photo upload karein.")
        else:
            clean_name = "_".join(name_input.strip().split())
            clean_name = "".join(c for c in clean_name if c.isalnum() or c in "_-")
            if not clean_name:
                st.error("Valid naam enter karein.")
            else:
                destination = os.path.join(KNOWN_DIR, f"{clean_name}.jpg")
                try:
                    image = load_image(photo)
                    image.save(destination, format="JPEG", quality=95)
                    st.success(f"{clean_name} successfully register ho gaya.")
                except ValueError as exc:
                    st.error(str(exc))

with st.expander("Project files aur notes"):
    st.write("Student photos: `known_faces/`")
    st.write("Trained models: `saved_models/`")
    st.write(f"Daily attendance: `{TODAY_FILE}`")
    st.write(f"Attendance history: `{LOG_FILE}`")
    st.caption("Late_Minutes abhi 0 save hota hai. Actual late calculation ke liye class start time "
               "set karna hoga. Confidence_Score rough indicator hai, verified probability nahi.")
