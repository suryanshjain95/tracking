import math
import time
import av
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from streamlit_webrtc import WebRtcMode, RTCConfiguration, webrtc_streamer

st.set_page_config(page_title="HUD // Bio-Metric, Gesture & Object Feed", layout="wide")

st.markdown(
    """
    <style>
        .stApp { background-color: #050a07; color: #39ff14; }
        h1, h2, h3, label, .stMarkdown { color: #39ff14 !important; font-family: monospace; }
    </style>
    """,
    unsafe_allow_html=True,
)

#st.title("◈ BIO-METRIC, GESTURE & OBJECT HUD // LIVE FEED")
#st.caption("GREEN VECTOR MESH • 21-PT HAND TELEMETRY • EMOTION CUES • YOLO OBJECT SCAN")

# Sidebar HUD Controls
st.sidebar.header("HUD Controls")
show_face_mesh = st.sidebar.checkbox("Face Wireframe Mesh", value=True)
show_face_dots = st.sidebar.checkbox("Face Green Dots", value=True)
show_emotion = st.sidebar.checkbox("Facial Emotion Readout", value=True)
show_hud_reticle = st.sidebar.checkbox("Target Reticle & Top HUD", value=True)
show_hands = st.sidebar.checkbox("Hand Skeleton & Dots", value=True)
show_objects = st.sidebar.checkbox("Object Detection (YOLO)", value=True)
obj_stride = st.sidebar.slider("Object Scan Every N Frames", min_value=1, max_value=8, value=3)
obj_conf = st.sidebar.slider("Object Confidence", min_value=0.25, max_value=0.85, value=0.45, step=0.05)

# Neon green palette (BGR for OpenCV)
NEON_GREEN = (57, 255, 20)
BRIGHT_GREEN = (140, 255, 120)
DARK_GREEN = (20, 120, 10)
MID_GREEN = (40, 190, 25)

mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils


def _dist(p1, p2, w, h):
    return math.hypot((p1.x - p2.x) * w, (p1.y - p2.y) * h)


def estimate_emotion_from_mesh(face_landmarks, w, h):
    """Lightweight geometric expression classifier using Face Mesh landmarks."""
    lm = face_landmarks.landmark

    # Key facial reference points
    left_cheek = lm[234]
    right_cheek = lm[454]
    face_width = max(_dist(left_cheek, right_cheek, w, h), 1.0)

    mouth_left = lm[61]
    mouth_right = lm[291]
    upper_lip = lm[13]
    lower_lip = lm[14]

    mouth_width = _dist(mouth_left, mouth_right, w, h)
    mouth_open = _dist(upper_lip, lower_lip, w, h)

    # Mouth corners relative to average lip vertical center
    lip_center_y = ((upper_lip.y + lower_lip.y) * 0.5) * h
    corner_y = ((mouth_left.y + mouth_right.y) * 0.5) * h
    # Positive means corners sit higher (smaller y) than lip center -> smile
    corner_lift = (lip_center_y - corner_y) / face_width

    mouth_width_ratio = mouth_width / face_width
    mouth_open_ratio = mouth_open / face_width

    # Eye openness (left & right vertical aperture normalized by face width)
    left_eye_open = _dist(lm[159], lm[145], w, h) / face_width
    right_eye_open = _dist(lm[386], lm[374], w, h) / face_width
    eye_open_avg = (left_eye_open + right_eye_open) * 0.5

    if mouth_open_ratio > 0.085 and eye_open_avg > 0.032:
        return "SURPRISED"
    if corner_lift > 0.015 or (mouth_width_ratio > 0.41 and corner_lift > 0.004):
        return "HAPPY / SMILE"
    if corner_lift < -0.014 and mouth_open_ratio < 0.04:
        return "FROWN / TENSE"
    if mouth_open_ratio > 0.065:
        return "SPEAKING / FOCUSED"
    return "NEUTRAL"


def classify_gesture(hand_landmarks, handedness_label):
    lm = hand_landmarks.landmark
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    fingers_open = [lm[tip].y < lm[pip].y for tip, pip in zip(finger_tips, finger_pips)]

    if handedness_label == "Right":
        thumb_open = lm[4].x < lm[3].x
    else:
        thumb_open = lm[4].x > lm[3].x

    total_open = sum(fingers_open)

    if total_open == 4 and thumb_open:
        return "OPEN_PALM"
    if total_open == 0 and not thumb_open:
        return "CLOSED_FIST"
    if fingers_open == [True, True, False, False]:
        return "DUAL_VECTOR"
    if fingers_open == [True, False, False, False]:
        return "TARGET_LOCK"
    if total_open == 0 and thumb_open and lm[4].y < lm[2].y:
        return "SIGNAL_OK"
    return f"ACTIVE_NODES:{total_open + int(thumb_open)}"


def draw_corner_brackets(img, x1, y1, x2, y2, color=NEON_GREEN, length=22, thickness=2):
    length = max(8, min(length, (x2 - x1) // 3, (y2 - y1) // 3))
    cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness)

    cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness)

    cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness)

    cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness)


@st.cache_resource
def load_vision_models():
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    yolo_model = None
    yolo_error = None
    try:
        from ultralytics import YOLO

        yolo_model = YOLO("yolo26n.pt")
    except Exception as exc:
        yolo_error = str(exc)

    return hands, face_mesh, yolo_model, yolo_error


hands_model, face_model, yolo_model, yolo_err = load_vision_models()

if yolo_err:
    st.sidebar.warning(f"Object detector fallback notice: {yolo_err}")


class SciFiHudProcessor:
    def __init__(self):
        self.prev_time = time.time()
        self.frame_count = 0
        self.cached_objects = []  # list of (x1, y1, x2, y2, label, conf)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w, _ = img.shape

        now = time.time()
        dt = max(now - self.prev_time, 1e-6)
        fps = 1.0 / dt
        self.prev_time = now
        self.frame_count += 1

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face_detected = False
        detected_emotion = "N/A"
        active_gestures = []

        # 1. Object Detection (cached across frames for smoother cloud FPS)
        if show_objects and yolo_model is not None:
            if self.frame_count % obj_stride == 1 or not self.cached_objects:
                results = yolo_model.predict(
                    source=rgb, imgsz=416, conf=obj_conf, verbose=False
                )
                boxes_out = []
                if results and results[0].boxes is not None:
                    names = results[0].names
                    for box in results[0].boxes:
                        cls_id = int(box.cls[0].item())
                        conf = float(box.conf[0].item())
                        bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                        label = str(names.get(cls_id, cls_id)).upper()
                        boxes_out.append((bx1, by1, bx2, by2, label, conf))
                self.cached_objects = boxes_out

            for bx1, by1, bx2, by2, label, conf in self.cached_objects:
                x1 = max(2, min(w - 2, bx1))
                y1 = max(38, min(h - 2, by1))
                x2 = max(2, min(w - 2, bx2))
                y2 = max(38, min(h - 2, by2))
                if x2 > x1 and y2 > y1:
                    draw_corner_brackets(img, x1, y1, x2, y2, MID_GREEN, length=16, thickness=1)
                    cv2.putText(
                        img,
                        f"OBJ:{label} {conf:.2f}",
                        (x1, max(48, y1 - 6)),
                        cv2.FONT_HERSHEY_PLAIN,
                        0.95,
                        MID_GREEN,
                        1,
                    )

        # 2. Face Mesh, Green Dots & Emotion Readout
        if show_face_mesh or show_face_dots or show_emotion or show_hud_reticle:
            face_results = face_model.process(rgb)
            if face_results.multi_face_landmarks:
                face_detected = True
                for face_landmarks in face_results.multi_face_landmarks:
                    if show_emotion:
                        detected_emotion = estimate_emotion_from_mesh(face_landmarks, w, h)

                    if show_face_mesh:
                        mesh_spec = mp_drawing.DrawingSpec(
                            color=DARK_GREEN, thickness=1, circle_radius=1
                        )
                        mp_drawing.draw_landmarks(
                            image=img,
                            landmark_list=face_landmarks,
                            connections=mp_face_mesh.FACEMESH_TESSELATION,
                            landmark_drawing_spec=None,
                            connection_drawing_spec=mesh_spec,
                        )
                        contour_spec = mp_drawing.DrawingSpec(
                            color=NEON_GREEN, thickness=1, circle_radius=1
                        )
                        mp_drawing.draw_landmarks(
                            image=img,
                            landmark_list=face_landmarks,
                            connections=mp_face_mesh.FACEMESH_CONTOURS,
                            landmark_drawing_spec=None,
                            connection_drawing_spec=contour_spec,
                        )

                    xs, ys = [], []
                    for lm in face_landmarks.landmark:
                        px = min(max(int(lm.x * w), 0), w - 1)
                        py = min(max(int(lm.y * h), 0), h - 1)
                        xs.append(px)
                        ys.append(py)
                        if show_face_dots:
                            cv2.circle(img, (px, py), 1, BRIGHT_GREEN, -1)

                    if xs and ys:
                        x1, y1 = max(10, min(xs) - 14), max(42, min(ys) - 20)
                        x2, y2 = min(w - 10, max(xs) + 14), min(h - 10, max(ys) + 14)
                        if show_hud_reticle:
                            draw_corner_brackets(img, x1, y1, x2, y2, NEON_GREEN, length=24, thickness=2)
                            cv2.putText(
                                img,
                                "FACE_LOCK [478 PTS]",
                                (x1, max(52, y1 - 8)),
                                cv2.FONT_HERSHEY_PLAIN,
                                1.0,
                                BRIGHT_GREEN,
                                1,
                            )
                        if show_emotion:
                            cv2.putText(
                                img,
                                f"MOOD // {detected_emotion}",
                                (x1, min(h - 14, y2 + 18)),
                                cv2.FONT_HERSHEY_PLAIN,
                                1.05,
                                NEON_GREEN,
                                1,
                            )

        # 3. Hand Skeleton, Green Dots & Gesture Readout
        if show_hands:
            hand_results = hands_model.process(rgb)
            if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
                for hand_landmarks, handedness in zip(
                    hand_results.multi_hand_landmarks, hand_results.multi_handedness
                ):
                    label = handedness.classification[0].label.upper()
                    gesture = classify_gesture(hand_landmarks, handedness.classification[0].label)
                    active_gestures.append(f"{label}:{gesture}")

                    conn_spec = mp_drawing.DrawingSpec(
                        color=NEON_GREEN, thickness=2, circle_radius=2
                    )
                    pt_spec = mp_drawing.DrawingSpec(
                        color=BRIGHT_GREEN, thickness=2, circle_radius=3
                    )
                    mp_drawing.draw_landmarks(
                        img,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=pt_spec,
                        connection_drawing_spec=conn_spec,
                    )

                    wrist = hand_landmarks.landmark[0]
                    cx, cy = int(wrist.x * w), int(wrist.y * h)
                    cv2.circle(img, (cx, cy), 7, NEON_GREEN, 1)
                    cv2.putText(
                        img,
                        f"{label} // {gesture}",
                        (max(10, cx - 60), min(h - 15, cy + 24)),
                        cv2.FONT_HERSHEY_PLAIN,
                        1.1,
                        BRIGHT_GREEN,
                        1,
                    )

        # 4. Top HUD Telemetry Bar
        if show_hud_reticle:
            overlay = img.copy()
            cv2.rectangle(overlay, (0, 0), (w, 34), (5, 15, 8), -1)
            cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

            status_txt = "LOCKED" if face_detected else "SCANNING"
            gesture_txt = " | ".join(active_gestures) if active_gestures else "NO_HAND"
            obj_count = len(self.cached_objects) if show_objects else 0
            hud_line = (
                f"FPS:{fps:4.1f}  FACE:{status_txt}  "
                f"MOOD:{detected_emotion}  OBJ:{obj_count}  GESTURE:{gesture_txt}"
            )
            cv2.putText(
                img,
                hud_line,
                (10, 22),
                cv2.FONT_HERSHEY_PLAIN,
                0.95,
                NEON_GREEN,
                1,
            )

        return av.VideoFrame.from_ndarray(img, format="bgr24")


rtc_config = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

webrtc_streamer(
    key="scifi-hud-stream",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=rtc_config,
    video_processor_factory=SciFiHudProcessor,
    media_stream_constraints={
        "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
        "audio": False,
    },
    async_processing=True,
)
