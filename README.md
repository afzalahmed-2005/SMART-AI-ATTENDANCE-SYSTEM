# Campus Smart Attendance

Local Streamlit application for webcam-based face attendance, student registration,
attendance analytics, and anomaly review.

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. On the **Live attendance** page, select
**START** and allow camera access in the browser. Camera access is only needed for
live attendance. The application uses local YuNet face detection and SFace face
embeddings; it does not upload camera frames or registration photos.

## Enroll students

In **Students**, add one clear, front-facing photo containing exactly one face per
student. Group photos and images without a detectable face are rejected. The
application stores registration photos in `known_faces/`.

## Attendance data and models

- `full_attendance_logs.csv` stores one present record per student and date.
- `today_attendance.csv` stores check-in times for the current date.
- `saved_models/` contains the K-Means and Isolation Forest analytics models.
- `models/sface/` contains the local OpenCV Zoo YuNet and SFace ONNX models.

Face recognition is probabilistic. Review matches and maintain a manual correction
process before using attendance results for high-stakes decisions.

## Research paper

See [Smart_Attendance_System_Research_Paper.pdf](Smart_Attendance_System_Research_Paper.pdf)
for the system architecture, algorithms, data model, evaluation status, privacy
considerations, and local setup guidance.
