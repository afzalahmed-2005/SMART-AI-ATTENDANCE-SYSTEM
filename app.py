from datetime import datetime
from pathlib import Path
import base64
from io import BytesIO
import re

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from face_engine import (
    ATTENDANCE_PATH,
    KNOWN_FACES_DIR,
    FaceEngine,
    image_to_bgr,
    mark_present,
)


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "saved_models"
KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)
TODAY = datetime.now().strftime("%Y-%m-%d")
st.set_page_config(
    page_title="Campus | Smart Attendance",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)
live_camera = st.components.v1.declare_component(
    "campus_live_camera", path=str(ROOT / "components" / "live_camera")
)

st.markdown(
"""
<style>
:root { --ink:#14243a; --muted:#718096; --blue:#2563eb; --mint:#10b981; }
html, body, [class*="css"] { font-family:'Aptos','Segoe UI',sans-serif; }
    .stApp { background:#f4f7fb; }
    [data-testid="stSidebar"] { background:#101d32; }
    [data-testid="stSidebar"] * { color:#e7edf7; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#adbbcf; }
    .brand { font:800 21px 'Segoe UI',sans-serif; color:white; padding:12px 0 2px; }
    .brand-sub { font-size:12px; color:#94a3b8; margin-bottom:28px; }
    .eyebrow { color:#2563eb; letter-spacing:.12em; font-size:11px; font-weight:700; text-transform:uppercase; }
    .hero-title { font:800 31px 'Segoe UI',sans-serif; color:#14243a; margin:4px 0 2px; }
    .hero-copy { color:#718096; font-size:14px; margin-bottom:22px; }
    .section-title { font:700 19px 'Segoe UI',sans-serif; color:#14243a; }
    .hint { color:#718096; font-size:13px; }
    div[data-testid="stMetric"] { background:#fff; border:1px solid #e6ebf2; border-radius:14px; padding:18px 20px; box-shadow:0 3px 12px #20334d08; }
    div[data-testid="stMetricLabel"] p { color:#718096; font-size:13px; }
    div[data-testid="stMetricValue"] { color:#14243a; font:700 26px 'Segoe UI',sans-serif; }
    div[data-testid="stAlert"] { border-radius:12px; }
    div[data-testid="stTabs"] button { font-weight:600; }
    div[data-testid="stForm"], div[data-testid="stVerticalBlockBorderWrapper"] { border-radius:14px; }
    .live-badge { display:inline-block; padding:5px 10px; background:#e9f8f2; color:#047857; border-radius:999px; font-size:12px; font-weight:700; }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

if st.session_state.get("attendance_session_day") != TODAY:
    st.session_state["attendance_session_day"] = TODAY
    st.session_state["live_match_votes"] = {}
    st.session_state["live_marked_students"] = set()
    st.session_state["last_camera_sequence"] = None


@st.cache_resource
def get_face_engine():
    return FaceEngine()


def load_logs(show_error=True):
    if not ATTENDANCE_PATH.is_file():
        return pd.DataFrame(
            columns=["Date", "Student_Name", "Status", "Late_Minutes", "Confidence_Score"]
        )
    try:
        logs = pd.read_csv(ATTENDANCE_PATH)
        required = {"Date", "Student_Name", "Status", "Late_Minutes", "Confidence_Score"}
        missing = required.difference(logs.columns)
        if missing:
            if show_error:
                st.error(f"Attendance log is missing columns: {', '.join(sorted(missing))}")
            return pd.DataFrame(columns=sorted(required))
        logs["Date"] = logs["Date"].astype(str)
        logs["Late_Minutes"] = pd.to_numeric(logs["Late_Minutes"], errors="coerce").fillna(0)
        logs["Confidence_Score"] = pd.to_numeric(
            logs["Confidence_Score"], errors="coerce"
        ).fillna(0)
        return logs
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        if show_error:
            st.error(f"Could not read the attendance log: {exc}")
        return pd.DataFrame(
            columns=["Date", "Student_Name", "Status", "Late_Minutes", "Confidence_Score"]
        )


def student_photos():
    return sorted(
        p for p in KNOWN_FACES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def current_day_logs():
    logs = load_logs(show_error=False)
    if logs.empty:
        return logs
    return logs[logs["Date"] == TODAY].copy()


def render_header(section, description):
    st.markdown(
        f'<div class="eyebrow">CAMPUS ATTENDANCE · {section.upper()}</div>'
        f'<div class="hero-title">{section}</div>'
        f'<div class="hero-copy">{description}</div>',
        unsafe_allow_html=True,
    )


def navigate_to(page_name):
    st.session_state["workspace_page"] = page_name


def render_today_table():
    today_logs = current_day_logs()
    if today_logs.empty:
        st.info("No one has been marked present today. Start the camera to begin attendance.")
        return
    today_logs = today_logs.sort_values("Date", ascending=False)
    display = today_logs.rename(
        columns={
            "Student_Name": "Student",
            "Late_Minutes": "Minutes late",
            "Confidence_Score": "Match confidence",
        }
    )
    st.dataframe(
        display[["Student", "Status", "Minutes late", "Match confidence"]],
        hide_index=True,
        width="stretch",
    )


@st.fragment(run_every="2s")
def live_attendance_panel():
    today_logs = current_day_logs()
    present_count = int((today_logs["Status"] == "Present").sum()) if not today_logs.empty else 0
    st.metric("Marked present today", present_count)
    render_today_table()


with st.sidebar:
    st.markdown('<div class="brand">◈ CAMPUS</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">SMART ATTENDANCE CONSOLE</div>', unsafe_allow_html=True)
    page = st.radio(
        "WORKSPACE",
        ["Overview", "Live attendance", "Students", "Attendance analytics", "Anomaly alerts"],
        label_visibility="visible",
        key="workspace_page",
    )
    st.divider()
    st.caption(f"Local system · {datetime.now().strftime('%A, %d %B %Y')}")
    st.caption("Camera data is processed on this computer.")

logs = load_logs()
photos = student_photos()
try:
    enrolled_count = len(get_face_engine().embeddings)
except (FileNotFoundError, cv2.error, RuntimeError) as exc:
    enrolled_count = 0
    st.error(f"Face recognition setup is unavailable: {exc}")
today_logs = logs[logs["Date"] == TODAY] if not logs.empty else logs
today_present = (
    int((today_logs["Status"] == "Present").sum()) if not today_logs.empty else 0
)

if page == "Overview":
    render_header("Good day", "A clear view of today's attendance and student engagement.")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Enrolled students", enrolled_count)
    col2.metric("Present today", today_present)
    attendance_rate = (
        f"{today_present / enrolled_count * 100:.0f}%" if enrolled_count else "—"
    )
    col3.metric("Today's attendance", attendance_rate)
    eligible_count = 0
    if not logs.empty:
        attendance_by_student = logs.groupby("Student_Name")["Status"].apply(
            lambda status: (status == "Present").sum() / len(status) * 100
        )
        eligible_count = int((attendance_by_student >= 75).sum())
    col4.metric("Exam eligible", eligible_count)
    st.markdown('<div class="section-title">Today at a glance</div>', unsafe_allow_html=True)
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("#### Attendance activity")
        if today_present:
            render_today_table()
        else:
            st.info("No attendance has been recorded yet. Start a live session to get going.")
        st.markdown("#### Quick actions")
        action1, action2 = st.columns(2)
        with action1:
            st.button(
                "Start live attendance",
                type="primary",
                width="stretch",
                on_click=navigate_to,
                args=("Live attendance",),
            )
        with action2:
            st.button(
                "Register a student",
                width="stretch",
                on_click=navigate_to,
                args=("Students",),
            )
    with right:
        st.markdown("#### Get started")
        if photos and enrolled_count < len(photos):
            st.warning("Some saved photos are not valid single-face portraits. Review the Students page.")
        st.markdown(
            """
            1. **Register students** with one clear, front-facing photo each.
            2. Open **Live attendance** and allow camera access.
            3. Keep the camera view well lit; recognized students are marked automatically.
            4. Review analytics and download records when needed.
            """
        )
        st.info("Recognition uses the locally stored YuNet and SFace models. Face images are not sent to a cloud service.")

elif page == "Live attendance":
    render_header("Live attendance", "Start your camera. Recognized students are added to today's register automatically.")
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        st.markdown('<span class="live-badge">● LIVE CAMERA</span>', unsafe_allow_html=True)
        st.markdown("")
        if not photos:
            st.warning("Register at least one student photo before starting a live session.")
        try:
            engine = get_face_engine()
            invalid_photos = [name for name in engine.invalid_photos]
            if invalid_photos:
                st.warning(
                    "These photos need replacing with a clear, single-face portrait: "
                    + ", ".join(invalid_photos)
                )
            if not engine.embeddings:
                st.warning("No usable student portraits are enrolled yet. Add clear, front-facing portraits in Students.")
            camera_result = live_camera(
                key="campus-live-camera",
                height=455,
            )
            if camera_result and isinstance(camera_result, dict):
                camera_status = camera_result.get("status", "idle")
                if camera_status == "error":
                    st.session_state["last_camera_sequence"] = None
                    st.error(camera_result.get("message", "The browser could not access the camera."))
                elif camera_status == "running":
                    st.success("Camera connected. Keep a recognized face visible for two scans to mark attendance.")
                    sequence = camera_result.get("sequence")
                    if sequence != st.session_state.get("last_camera_sequence"):
                        st.session_state["last_camera_sequence"] = sequence
                        frame_data = camera_result.get("frame")
                        if frame_data:
                            encoded = frame_data.split(",", 1)[-1]
                            frame_bytes = base64.b64decode(encoded)
                            with Image.open(BytesIO(frame_bytes)) as frame_image:
                                frame = image_to_bgr(frame_image)
                            annotated, matches = engine.recognize(frame)
                            current_names = {name for name, _ in matches}
                            votes = st.session_state.setdefault("live_match_votes", {})
                            for name in votes:
                                if name not in current_names:
                                    votes[name] = 0
                            marked = st.session_state.setdefault("live_marked_students", set())
                            for name, confidence in matches:
                                votes[name] = votes.get(name, 0) + 1
                                if votes[name] >= 2 and name not in marked:
                                    check_in = mark_present(name, confidence)
                                    marked.add(name)
                                    st.toast(f"{name.replace('_', ' ')} marked present at {check_in}")
                            st.image(
                                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                caption="Latest local face scan",
                                width="stretch",
                            )
                elif camera_status == "requesting":
                    st.info("Waiting for camera permission…")
                elif camera_status == "stopped":
                    st.session_state["last_camera_sequence"] = None
                    st.session_state["live_match_votes"] = {}
                    st.caption("Camera stopped. Attendance already recorded remains saved.")
            else:
                st.caption("Select **Start camera** and allow camera access when your browser asks.")
        except (FileNotFoundError, cv2.error, RuntimeError) as exc:
            st.error(f"Face recognition could not start: {exc}")
            st.info("Check that the files in models/sface are present and readable.")
    with right:
        st.markdown('<div class="section-title">Session guide</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **Camera access:** required by the browser for live video.
            - **Lighting:** face the camera in a bright, even light.
            - **Distance:** keep faces centered and unobstructed.
            - **Attendance:** a match must be confirmed across consecutive frames.
            - **Privacy:** frames are processed locally; only attendance data is saved.
            """
        )
        st.divider()
        live_attendance_panel()

elif page == "Students":
    render_header("Students", "Manage the roster and face photos used for local recognition.")
    add_col, roster_col = st.columns([1, 1.2], gap="large")
    with add_col:
        st.markdown('<div class="section-title">Add a student</div>', unsafe_allow_html=True)
        with st.form("student-registration", clear_on_submit=True):
            name_input = st.text_input("Student name", placeholder="e.g. Afzal Ahmed")
            photo = st.file_uploader("Face photo", type=["jpg", "jpeg", "png"])
            st.caption("Use one clear, front-facing photo with just one person.")
            submit = st.form_submit_button("Save student", type="primary", width="stretch")
        if submit:
            clean_name = re.sub(r"[^A-Za-z0-9_-]+", "_", name_input.strip()).strip("_")
            if not clean_name:
                st.error("Enter a name using letters, numbers, spaces, underscores, or hyphens.")
            elif photo is None:
                st.error("Choose a face photo before saving.")
            else:
                try:
                    image = image_to_bgr(Image.open(photo))
                    engine = get_face_engine()
                    faces = engine.detect(image)
                    if faces is None or len(faces) != 1:
                        st.error("This photo must contain exactly one clearly visible face.")
                    else:
                        destination = KNOWN_FACES_DIR / f"{clean_name}.jpg"
                        for suffix in (".jpeg", ".png"):
                            (KNOWN_FACES_DIR / f"{clean_name}{suffix}").unlink(missing_ok=True)
                        Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(
                            destination, format="JPEG", quality=95
                        )
                        engine.load_registered_students()
                        st.success(f"{clean_name.replace('_', ' ')} is enrolled.")
                        st.rerun()
                except (OSError, ValueError, cv2.error, FileNotFoundError) as exc:
                    st.error(f"Could not enroll this photo: {exc}")
    with roster_col:
        st.markdown('<div class="section-title">Student roster</div>', unsafe_allow_html=True)
        if not photos:
            st.info("The roster is empty. Add a student to enable face recognition.")
        else:
            roster = pd.DataFrame(
                [
                    {
                        "Student": path.stem.replace("_", " "),
                        "Photo": path.name,
                        "Status": "Enrolled" if path.stem in get_face_engine().embeddings else "Needs a clear single-face photo",
                    }
                    for path in photos
                ]
            )
            st.dataframe(roster, hide_index=True, width="stretch")
            selected = st.selectbox("Remove a student", [path.stem for path in photos])
            if st.button("Remove selected student"):
                (KNOWN_FACES_DIR / f"{selected}.jpg").unlink(missing_ok=True)
                for suffix in (".jpeg", ".png"):
                    (KNOWN_FACES_DIR / f"{selected}{suffix}").unlink(missing_ok=True)
                get_face_engine().load_registered_students()
                st.success("Student removed from the recognition roster.")
                st.rerun()

elif page == "Attendance analytics":
    render_header("Attendance analytics", "Understand attendance rates and students who may need support.")
    if logs.empty:
        st.info("Attendance analytics will appear after the first live session.")
    else:
        stats = logs.groupby("Student_Name").agg(
            Total_Classes=("Date", "nunique"),
            Present_Days=("Status", lambda values: (values == "Present").sum()),
            Avg_Late_Minutes=("Late_Minutes", "mean"),
        ).reset_index()
        stats["Attendance_Percentage"] = (
            stats["Present_Days"] / stats["Total_Classes"] * 100
        ).round(1)
        stats["Exam_Eligibility"] = np.where(
            stats["Attendance_Percentage"] >= 75, "Eligible", "Below 75%"
        )
        scaler_path = MODEL_PATH / "scaler.pkl"
        kmeans_path = MODEL_PATH / "kmeans_model.pkl"
        labels_path = MODEL_PATH / "cluster_labels.pkl"
        if all(path.exists() for path in (scaler_path, kmeans_path, labels_path)):
            try:
                scaler = joblib.load(scaler_path)
                kmeans = joblib.load(kmeans_path)
                labels = joblib.load(labels_path)
                stats["Cluster_ID"] = kmeans.predict(
                    scaler.transform(
                        stats[["Attendance_Percentage", "Avg_Late_Minutes"]]
                    )
                )
                stats["Engagement"] = stats["Cluster_ID"].map(labels)
            except (ValueError, AttributeError, OSError) as exc:
                st.warning(f"Behavior segmentation is unavailable: {exc}")
        a, b, c = st.columns(3)
        a.metric("Students in report", len(stats))
        b.metric("Average attendance", f"{stats['Attendance_Percentage'].mean():.1f}%")
        c.metric("Eligible for exams", int((stats["Attendance_Percentage"] >= 75).sum()))
        st.bar_chart(stats.set_index("Student_Name")["Attendance_Percentage"])
        st.dataframe(stats.sort_values("Attendance_Percentage", ascending=False), hide_index=True, width="stretch")
        st.download_button(
            "Download attendance report",
            logs.to_csv(index=False),
            file_name=f"attendance_report_{TODAY}.csv",
            mime="text/csv",
        )

elif page == "Anomaly alerts":
    render_header("Anomaly alerts", "Review unusual lateness and recognition-confidence records.")
    if logs.empty:
        st.info("No attendance records are available for analysis yet.")
    else:
        present = logs[logs["Status"] == "Present"].copy()
        model_path = MODEL_PATH / "isolation_forest_model.pkl"
        if present.empty:
            st.info("No present records to analyze.")
        elif not model_path.exists():
            st.warning("The anomaly model is missing from saved_models.")
        else:
            try:
                anomaly_model = joblib.load(model_path)
                features = present[["Late_Minutes", "Confidence_Score"]].fillna(0)
                present["Alert"] = np.where(
                    anomaly_model.predict(features) == -1, "Review", "Normal"
                )
                flagged = present[present["Alert"] == "Review"]
                st.metric("Records flagged for review", len(flagged))
                if flagged.empty:
                    st.success("No unusual records were flagged.")
                else:
                    st.dataframe(flagged, hide_index=True, width="stretch")
            except (ValueError, AttributeError, OSError) as exc:
                st.error(f"Could not run the anomaly model: {exc}")
