import time
import av
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from streamlit_webrtc import WebRtcMode, RTCConfiguration, webrtc_streamer

st.set_page_config(page_title="HUD // Face & Hand Telemetry", layout="wide")

# Sci-fi dark styling
st.markdown(
    """
    <style>
        .stApp { background-color: #050a07; color: #39ff14; }
        h1, h2, h3, label, .stMarkdown { color: #39ff14 !important; font-family: monospace; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("◈ BIO-METRIC & GESTURE HUD // LIVE FEED")
st.caption("GREEN VECTOR MESH • 21-PT HAND TELEMETRY • REAL-TIME OVERLAY")

# Sidebar controls
st.sidebar.header("HUD Controls")
show_face_mesh = st.sidebar.checkbox("Face Wireframe Mesh", value=True)
show_face_dots = st.sidebar.checkbox("Face Green Dots", value=True)
show_hud_reticle = st.sidebar.checkbox("Target Reticle & HUD", value=True)
show_hands = st.sidebar.checkbox("Hand Skeleton & Dots", value=True)

# Neon green palette (BGR for OpenCV)
NEON_GREEN = (57, 255, 20)
BRIGHT_GREEN = (140, 255, 120)
DARK_GREEN = (20, 120, 10)

mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils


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
    # Top-left
    cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness)


@st.cache_resource
def load_models():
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
    return hands, face_mesh


hands_model, face_model = load_models()


class SciFiHudProcessor:
    def __init__(self):
        self.prev_time = time.time()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w, _ = img.shape

        now = time.time()
        dt = max(now - self.prev_time, 1e-6)
        fps = 1.0 / dt
        self.prev_time = now

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face_detected = False
        active_gestures = []

        # Face Mesh & Green Dots
        if show_face_mesh or show_face_dots or show_hud_reticle:
            face_results = face_model.process(rgb)
            if face_results.multi_face_landmarks:
                face_detected = True
                for face_landmarks in face_results.multi_face_landmarks:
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

                    if show_hud_reticle and xs and ys:
                        x1, y1 = max(10, min(xs) - 14), max(20, min(ys) - 18)
                        x2, y2 = min(w - 10, max(xs) + 14), min(h - 10, max(ys) + 14)
                        draw_corner_brackets(img, x1, y1, x2, y2, NEON_GREEN, length=24, thickness=2)
                        cv2.putText(
                            img,
                            "FACE_LOCK [478 PTS]",
                            (x1, max(16, y1 - 8)),
                            cv2.FONT_HERSHEY_PLAIN,
                            1.0,
                            BRIGHT_GREEN,
                            1,
                        )

        # Hand Skeleton, Green Dots & Gesture Readout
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

        # Top HUD Telemetry Bar
        if show_hud_reticle:
            overlay = img.copy()
            cv2.rectangle(overlay, (0, 0), (w, 34), (5, 15, 8), -1)
            cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

            status_txt = "LOCKED" if face_detected else "SCANNING"
            gesture_txt = " | ".join(active_gestures) if active_gestures else "NO_HAND"
            hud_line = f"FPS:{fps:4.1f}  FACE:{status_txt}  GESTURE:{gesture_txt}"
            cv2.putText(
                img,
                hud_line,
                (12, 22),
                cv2.FONT_HERSHEY_PLAIN,
                1.05,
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
