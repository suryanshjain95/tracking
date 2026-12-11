import av
import cv2
import mediapipe as mp
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

st.set_page_config(page_title="Live Face & Hand Gesture Recognition", layout="centered")
st.title("Live Face & Hand Gesture Recognition")
st.write("Allow browser camera access and click **START** to run live detection in the cloud.")

# Sidebar toggles
enable_face = st.sidebar.checkbox("Enable Face Mesh", value=True)
enable_hands = st.sidebar.checkbox("Enable Hand Gesture Recognition", value=True)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def classify_gesture(hand_landmarks, handedness_label):
    """Simple rule-based gesture classifier using 21 hand landmarks."""
    lm = hand_landmarks.landmark

    # Tip and PIP landmark indices for index, middle, ring, pinky
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    fingers_open = []
    for tip, pip in zip(finger_tips, finger_pips):
        # In image coordinates, smaller y means higher up on screen
        fingers_open.append(lm[tip].y < lm[pip].y)

    # Thumb check (horizontal comparison adjusted for left/right hand)
    if handedness_label == "Right":
        thumb_open = lm[4].x < lm[3].x
    else:
        thumb_open = lm[4].x > lm[3].x

    total_open = sum(fingers_open)

    if total_open == 4 and thumb_open:
        return "Open Palm"
    elif total_open == 0 and not thumb_open:
        return "Fist"
    elif fingers_open == [True, True, False, False]:
        return "Peace / Victory"
    elif fingers_open == [True, False, False, False]:
        return "Pointing"
    elif total_open == 0 and thumb_open and lm[4].y < lm[2].y:
        return "Thumbs Up"
    else:
        return f"Fingers Open: {total_open + int(thumb_open)}"


# Initialize models once per session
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


def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
    img = frame.to_ndarray(format="bgr24")
    # Flip horizontally for natural selfie view
    img = cv2.flip(img, 1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 1. Face Detection / Mesh
    if enable_face:
        face_results = face_model.process(rgb)
        if face_results.multi_face_landmarks:
            for face_landmarks in face_results.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    image=img,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style(),
                )

    # 2. Hand & Gesture Detection
    if enable_hands:
        hand_results = hands_model.process(rgb)
        if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
            for hand_landmarks, handedness in zip(
                hand_results.multi_hand_landmarks, hand_results.multi_handedness
            ):
                label = handedness.classification[0].label
                gesture = classify_gesture(hand_landmarks, label)

                mp_drawing.draw_landmarks(
                    img,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

                # Position text near wrist
                h, w, _ = img.shape
                wrist = hand_landmarks.landmark[0]
                cx, cy = int(wrist.x * w), int(wrist.y * h)
                cv2.putText(
                    img,
                    f"{label}: {gesture}",
                    (max(10, cx - 50), max(30, cy - 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

    return av.VideoFrame.from_ndarray(img, format="bgr24")


# STUN server configuration helps WebRTC connect across cloud networks
rtc_config = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

webrtc_streamer(
    key="face-hand-gesture",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=rtc_config,
    video_frame_callback=video_frame_callback,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)
