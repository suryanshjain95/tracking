import math
import time
import av
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from streamlit_webrtc import WebRtcMode, RTCConfiguration, webrtc_streamer

st.set_page_config(page_title="HUD // 3D Spatial & Bio-Metric Feed", layout="wide")

st.markdown(
    """
    <style>
        .stApp { background-color: #050a07; color: #39ff14; }
        h1, h2, h3, label, .stMarkdown { color: #39ff14 !important; font-family: monospace; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("◈ 3D SPATIAL COGNITION & BIO-METRIC HUD // LIVE FEED")
st.caption("MONOCULAR DEPTH • 3D SCENE GRAPH • HEAD POSE • 21-PT HANDS • OBJECT TELEMETRY")

# Sidebar 3D & HUD Controls
st.sidebar.header("3D Spatial Controls")
show_depth_map = st.sidebar.checkbox("Depth Map Tint / Heatmap", value=False)
show_3d_radar = st.sidebar.checkbox("Top-Down 3D Spatial Radar", value=True)
show_spatial_links = st.sidebar.checkbox("3D Spatial Relation Lines", value=True)
depth_stride = st.sidebar.slider("Depth Inference Every N Frames", min_value=2, max_value=12, value=6)

st.sidebar.header("Entity Overlays")
show_face_mesh = st.sidebar.checkbox("Face Wireframe Mesh", value=True)
show_face_dots = st.sidebar.checkbox("Face Green Dots", value=True)
show_emotion = st.sidebar.checkbox("Facial Emotion Readout", value=True)
show_hands = st.sidebar.checkbox("Hand Skeleton & Dots", value=True)
show_objects = st.sidebar.checkbox("Object Detection (YOLO)", value=True)
obj_stride = st.sidebar.slider("Object Scan Every N Frames", min_value=1, max_value=8, value=3)
obj_conf = st.sidebar.slider("Object Confidence", min_value=0.25, max_value=0.85, value=0.45, step=0.05)

# Neon green palette (BGR)
NEON_GREEN = (57, 255, 20)
BRIGHT_GREEN = (140, 255, 120)
DARK_GREEN = (20, 120, 10)
MID_GREEN = (40, 190, 25)
CYAN_GREEN = (180, 255, 90)

mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils


def _dist2d(p1, p2, w, h):
    return math.hypot((p1.x - p2.x) * w, (p1.y - p2.y) * h)


def estimate_emotion_from_mesh(face_landmarks, w, h):
    lm = face_landmarks.landmark
    face_width = max(_dist2d(lm[234], lm[454], w, h), 1.0)

    mouth_width = _dist2d(lm[61], lm[291], w, h)
    mouth_open = _dist2d(lm[13], lm[14], w, h)

    lip_center_y = ((lm[13].y + lm[14].y) * 0.5) * h
    corner_y = ((lm[61].y + lm[291].y) * 0.5) * h
    corner_lift = (lip_center_y - corner_y) / face_width

    mouth_width_ratio = mouth_width / face_width
    mouth_open_ratio = mouth_open / face_width

    eye_open_avg = 0.5 * (
        _dist2d(lm[159], lm[145], w, h) / face_width
        + _dist2d(lm[386], lm[374], w, h) / face_width
    )

    if mouth_open_ratio > 0.085 and eye_open_avg > 0.032:
        return "SURPRISED"
    if corner_lift > 0.015 or (mouth_width_ratio > 0.41 and corner_lift > 0.004):
        return "HAPPY / SMILE"
    if corner_lift < -0.014 and mouth_open_ratio < 0.04:
        return "FROWN / TENSE"
    if mouth_open_ratio > 0.065:
        return "SPEAKING / FOCUSED"
    return "NEUTRAL"


def estimate_head_pose_deg(face_landmarks):
    """Approximate yaw (left/right) and pitch (up/down) in degrees from facial landmarks."""
    lm = face_landmarks.landmark
    nose = lm[1]
    left_cheek = lm[234]
    right_cheek = lm[454]
    forehead = lm[10]
    chin = lm[152]

    # Horizontal asymmetry
    d_left = abs(nose.x - left_cheek.x)
    d_right = abs(right_cheek.x - nose.x)
    denom_x = max(d_left + d_right, 1e-5)
    yaw_ratio = (d_right - d_left) / denom_x
    yaw_deg = yaw_ratio * 65.0

    # Vertical asymmetry
    d_top = abs(nose.y - forehead.y)
    d_bot = abs(chin.y - nose.y)
    denom_y = max(d_top + d_bot, 1e-5)
    pitch_ratio = (d_bot - d_top) / denom_y - 0.15
    pitch_deg = pitch_ratio * 55.0

    return yaw_deg, pitch_deg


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


def describe_3d_relation(a, b):
    """
    Entities a and b have normalized coordinates:
      x_norm in [0, 1] (left -> right)
      y_norm in [0, 1] (top -> bottom)
      z_rel  in [0, 1] (0 = closer to camera, 1 = farther from camera)
    """
    dx = b["x_norm"] - a["x_norm"]
    dy = b["y_norm"] - a["y_norm"]
    dz = b["z_rel"] - a["z_rel"]  # positive => b is farther than a

    euclid_3d = math.sqrt(dx * dx + dy * dy + (dz * 1.2) * (dz * 1.2))

    horiz = "RIGHT" if dx > 0.10 else ("LEFT" if dx < -0.10 else "ALIGNED_X")
    depth_rel = "BEHIND/FARTHER" if dz > 0.12 else ("AHEAD/CLOSER" if dz < -0.12 else "SAME_DEPTH")
    vert = "BELOW" if dy > 0.12 else ("ABOVE" if dy < -0.12 else "LEVEL_Y")

    return {
        "dist_3d": euclid_3d,
        "horiz": horiz,
        "depth_rel": depth_rel,
        "vert": vert,
    }


def draw_3d_radar(img, entities, relations, origin_x, origin_y, size=150):
    """Draws a top-down (X vs Z) 3D spatial map in the bottom-right corner."""
    panel = np.zeros((size, size, 3), dtype=np.uint8)
    panel[:] = (6, 18, 10)

    # Range rings & center camera cone
    cv2.rectangle(panel, (0, 0), (size - 1, size - 1), NEON_GREEN, 1)
    cam_px, cam_py = size // 2, size - 14
    cv2.circle(panel, (cam_px, cam_py), 4, BRIGHT_GREEN, -1)
    cv2.line(panel, (cam_px, cam_py), (16, 16), DARK_GREEN, 1)
    cv2.line(panel, (cam_px, cam_py), (size - 16, 16), DARK_GREEN, 1)
    cv2.putText(panel, "3D RADAR (X/Z)", (8, 14), cv2.FONT_HERSHEY_PLAIN, 0.8, NEON_GREEN, 1)
    cv2.putText(panel, "FAR", (size - 32, 28), cv2.FONT_HERSHEY_PLAIN, 0.75, MID_GREEN, 1)
    cv2.putText(panel, "NEAR", (size - 36, size - 6), cv2.FONT_HERSHEY_PLAIN, 0.75, MID_GREEN, 1)

    pts_map = {}
    for idx, ent in enumerate(entities):
        px = int(16 + ent["x_norm"] * (size - 32))
        # z_rel: 0 (near) -> bottom of radar, 1 (far) -> top of radar
        py = int((size - 22) - ent["z_rel"] * (size - 48))
        px = max(8, min(size - 8, px))
        py = max(24, min(size - 8, py))
        pts_map[idx] = (px, py)

        color = BRIGHT_GREEN if ent["kind"] == "FACE" else (NEON_GREEN if ent["kind"] == "HAND" else MID_GREEN)
        cv2.circle(panel, (px, py), 4, color, -1)
        cv2.putText(panel, ent["short"], (px + 5, py + 3), cv2.FONT_HERSHEY_PLAIN, 0.7, color, 1)

    for rel in relations:
        if rel["dist_3d"] < 0.35 and rel["i"] in pts_map and rel["j"] in pts_map:
            cv2.line(panel, pts_map[rel["i"]], pts_map[rel["j"]], DARK_GREEN, 1)

    # Blend onto main frame
    x1 = max(0, origin_x)
    y1 = max(0, origin_y)
    x2 = min(img.shape[1], x1 + size)
    y2 = min(img.shape[0], y1 + size)
    pw, ph = x2 - x1, y2 - y1
    if pw > 10 and ph > 10:
        roi = img[y1:y2, x1:x2]
        blended = cv2.addWeighted(panel[:ph, :pw], 0.82, roi, 0.18, 0)
        img[y1:y2, x1:x2] = blended


@st.cache_resource
def load_all_models():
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

    depth_pipe = None
    depth_error = None
    try:
        from transformers import pipeline

        depth_pipe = pipeline(
            task="depth-estimation",
            model="depth-anything/Depth-Anything-V2-Small-hf",
            device=-1,
        )
    except Exception as exc:
        depth_error = str(exc)

    return hands, face_mesh, yolo_model, yolo_error, depth_pipe, depth_error


hands_model, face_model, yolo_model, yolo_err, depth_pipe, depth_err = load_all_models()

if yolo_err:
    st.sidebar.warning(f"YOLO notice: {yolo_err}")
if depth_err:
    st.sidebar.warning(f"Depth model fallback (using landmark/box heuristic): {depth_err}")


class Spatial3DHudProcessor:
    def __init__(self):
        self.prev_time = time.time()
        self.frame_count = 0
        self.cached_objects = []
        self.cached_depth_norm = None  # float32 array in [0, 1], 0=near, 1=far

    def _compute_depth_map(self, rgb_img):
        h, w, _ = rgb_img.shape
        if depth_pipe is not None:
            from PIL import Image

            small_rgb = cv2.resize(rgb_img, (256, 192), interpolation=cv2.INTER_AREA)
            out = depth_pipe(Image.fromarray(small_rgb))
            d_arr = np.asarray(out["depth"], dtype=np.float32)
            # Normalize: closer objects get smaller z_rel (0.0) and farther get larger (1.0)
            d_min, d_max = float(np.min(d_arr)), float(np.max(d_arr))
            if d_max > d_min + 1e-6:
                norm_inv = (d_arr - d_min) / (d_max - d_min)
                # Depth Anything outputs higher values for closer objects; invert so 0=near, 1=far
                z_rel_small = 1.0 - norm_inv
            else:
                z_rel_small = np.full_like(d_arr, 0.5)
            return cv2.resize(z_rel_small, (w, h), interpolation=cv2.INTER_LINEAR)

        # Fallback pseudo-depth gradient from top (farther) to bottom (closer)
        y_grad = np.linspace(0.85, 0.25, h, dtype=np.float32)[:, None]
        return np.repeat(y_grad, w, axis=1)

    def _sample_depth(self, x1, y1, x2, y2, fallback_z=0.5):
        if self.cached_depth_norm is None:
            return fallback_z
        h, w = self.cached_depth_norm.shape
        sx1 = max(0, min(w - 1, int(x1)))
        sy1 = max(0, min(h - 1, int(y1)))
        sx2 = max(sx1 + 1, min(w, int(x2)))
        sy2 = max(sy1 + 1, min(h, int(y2)))
        patch = self.cached_depth_norm[sy1:sy2, sx1:sx2]
        if patch.size == 0:
            return fallback_z
        return float(np.median(patch))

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

        # 1. Update Monocular 3D Depth Map
        if self.frame_count % depth_stride == 1 or self.cached_depth_norm is None:
            self.cached_depth_norm = self._compute_depth_map(rgb)

        if show_depth_map and self.cached_depth_norm is not None:
            # Map 0=near -> bright green, 1=far -> dark green
            near_intensity = ((1.0 - self.cached_depth_norm) * 255.0).astype(np.uint8)
            depth_bgr = np.zeros_like(img)
            depth_bgr[:, :, 1] = near_intensity
            depth_bgr[:, :, 0] = (near_intensity * 0.25).astype(np.uint8)
            img = cv2.addWeighted(img, 0.72, depth_bgr, 0.28, 0)

        entities = []  # 3D scene nodes for spatial arrangement analysis
        face_detected = False
        detected_emotion = "N/A"
        head_pose_str = "N/A"
        active_gestures = []

        # 2. Object Detection + 3D Position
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
                    z_obj = self._sample_depth(x1, y1, x2, y2, fallback_z=0.55)
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    entities.append(
                        {
                            "kind": "OBJ",
                            "name": label,
                            "short": label[:4],
                            "px": cx,
                            "py": cy,
                            "x_norm": cx / max(w, 1),
                            "y_norm": cy / max(h, 1),
                            "z_rel": z_obj,
                        }
                    )
                    draw_corner_brackets(img, x1, y1, x2, y2, MID_GREEN, length=16, thickness=1)
                    cv2.putText(
                        img,
                        f"3D {label} z={z_obj:.2f} ({conf:.2f})",
                        (x1, max(48, y1 - 6)),
                        cv2.FONT_HERSHEY_PLAIN,
                        0.9,
                        MID_GREEN,
                        1,
                    )

        # 3. Face Mesh + Green Dots + 3D Head Pose + Emotion
        if show_face_mesh or show_face_dots or show_emotion or show_3d_radar or show_spatial_links:
            face_results = face_model.process(rgb)
            if face_results.multi_face_landmarks:
                face_detected = True
                for face_landmarks in face_results.multi_face_landmarks:
                    if show_emotion:
                        detected_emotion = estimate_emotion_from_mesh(face_landmarks, w, h)
                    yaw_deg, pitch_deg = estimate_head_pose_deg(face_landmarks)
                    head_pose_str = f"Y:{yaw_deg:+.0f} P:{pitch_deg:+.0f}"

                    if show_face_mesh:
                        mp_drawing.draw_landmarks(
                            image=img,
                            landmark_list=face_landmarks,
                            connections=mp_face_mesh.FACEMESH_TESSELATION,
                            landmark_drawing_spec=None,
                            connection_drawing_spec=mp_drawing.DrawingSpec(
                                color=DARK_GREEN, thickness=1, circle_radius=1
                            ),
                        )
                        mp_drawing.draw_landmarks(
                            image=img,
                            landmark_list=face_landmarks,
                            connections=mp_face_mesh.FACEMESH_CONTOURS,
                            landmark_drawing_spec=None,
                            connection_drawing_spec=mp_drawing.DrawingSpec(
                                color=NEON_GREEN, thickness=1, circle_radius=1
                            ),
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
                        fx1, fy1 = max(10, min(xs) - 14), max(42, min(ys) - 20)
                        fx2, fy2 = min(w - 10, max(xs) + 14), min(h - 10, max(ys) + 14)
                        fcx, fcy = (fx1 + fx2) // 2, (fy1 + fy2) // 2
                        z_face = self._sample_depth(fx1, fy1, fx2, fy2, fallback_z=0.35)

                        entities.append(
                            {
                                "kind": "FACE",
                                "name": "FACE",
                                "short": "FACE",
                                "px": fcx,
                                "py": fcy,
                                "x_norm": fcx / max(w, 1),
                                "y_norm": fcy / max(h, 1),
                                "z_rel": z_face,
                            }
                        )

                        draw_corner_brackets(img, fx1, fy1, fx2, fy2, NEON_GREEN, length=24, thickness=2)
                        cv2.putText(
                            img,
                            f"FACE z={z_face:.2f} | {head_pose_str}",
                            (fx1, max(52, fy1 - 8)),
                            cv2.FONT_HERSHEY_PLAIN,
                            0.95,
                            BRIGHT_GREEN,
                            1,
                        )
                        if show_emotion:
                            cv2.putText(
                                img,
                                f"MOOD // {detected_emotion}",
                                (fx1, min(h - 14, fy2 + 18)),
                                cv2.FONT_HERSHEY_PLAIN,
                                1.0,
                                NEON_GREEN,
                                1,
                            )

        # 4. Hand Skeleton + Green Dots + 3D Position
        if show_hands:
            hand_results = hands_model.process(rgb)
            if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
                for hand_landmarks, handedness in zip(
                    hand_results.multi_hand_landmarks, hand_results.multi_handedness
                ):
                    label = handedness.classification[0].label.upper()
                    gesture = classify_gesture(hand_landmarks, handedness.classification[0].label)
                    active_gestures.append(f"{label}:{gesture}")

                    mp_drawing.draw_landmarks(
                        img,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=mp_drawing.DrawingSpec(
                            color=BRIGHT_GREEN, thickness=2, circle_radius=3
                        ),
                        connection_drawing_spec=mp_drawing.DrawingSpec(
                            color=NEON_GREEN, thickness=2, circle_radius=2
                        ),
                    )

                    hxs = [int(lm.x * w) for lm in hand_landmarks.landmark]
                    hys = [int(lm.y * h) for lm in hand_landmarks.landmark]
                    hx1, hy1 = max(4, min(hxs) - 10), max(38, min(hys) - 10)
                    hx2, hy2 = min(w - 4, max(hxs) + 10), min(h - 4, max(hys) + 10)
                    z_hand = self._sample_depth(hx1, hy1, hx2, hy2, fallback_z=0.30)

                    wrist = hand_landmarks.landmark[0]
                    cx, cy = int(wrist.x * w), int(wrist.y * h)
                    entities.append(
                        {
                            "kind": "HAND",
                            "name": f"{label}_HAND",
                            "short": label[:1] + "HND",
                            "px": cx,
                            "py": cy,
                            "x_norm": cx / max(w, 1),
                            "y_norm": cy / max(h, 1),
                            "z_rel": z_hand,
                        }
                    )

                    cv2.circle(img, (cx, cy), 8, NEON_GREEN, 1)
                    cv2.putText(
                        img,
                        f"{label} // {gesture} z={z_hand:.2f}",
                        (max(10, cx - 75), min(h - 15, cy + 24)),
                        cv2.FONT_HERSHEY_PLAIN,
                        1.0,
                        BRIGHT_GREEN,
                        1,
                    )

        # 5. Spatial Arrangement Graph (Pairwise 3D Relations)
        relations = []
        spatial_summary = "SCENE_3D_READY"
        if len(entities) >= 2:
            for i in range(len(entities)):
                for j in range(i + 1, len(entities)):
                    a, b = entities[i], entities[j]
                    rel = describe_3d_relation(a, b)
                    rel["i"] = i
                    rel["j"] = j
                    relations.append(rel)

                    if show_spatial_links and rel["dist_3d"] < 0.45:
                        cv2.line(img, (a["px"], a["py"]), (b["px"], b["py"]), CYAN_GREEN, 1)
                        mx, my = (a["px"] + b["px"]) // 2, (a["py"] + b["py"]) // 2
                        cv2.putText(
                            img,
                            f"{rel['depth_rel']} | d3={rel['dist_3d']:.2f}",
                            (mx + 4, my - 4),
                            cv2.FONT_HERSHEY_PLAIN,
                            0.8,
                            CYAN_GREEN,
                            1,
                        )

            closest = min(relations, key=lambda r: r["dist_3d"])
            ea, eb = entities[closest["i"]], entities[closest["j"]]
            spatial_summary = (
                f"{ea['name']}->{eb['name']}: {closest['depth_rel']} ({closest['horiz']}, d3={closest['dist_3d']:.2f})"
            )

        # 6. Top-Down 3D Radar Overlay
        if show_3d_radar:
            radar_size = 152
            draw_3d_radar(
                img,
                entities,
                relations,
                origin_x=w - radar_size - 10,
                origin_y=h - radar_size - 10,
                size=radar_size,
            )

        # 7. Top Telemetry Bar
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 34), (5, 15, 8), -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

        status_txt = "LOCKED" if face_detected else "SCANNING"
        gesture_txt = " | ".join(active_gestures) if active_gestures else "NO_HAND"
        hud_line = (
            f"FPS:{fps:4.1f}  FACE:{status_txt}({head_pose_str})  "
            f"MOOD:{detected_emotion}  HAND:{gesture_txt}  3D:{spatial_summary[:48]}"
        )
        cv2.putText(img, hud_line, (10, 22), cv2.FONT_HERSHEY_PLAIN, 0.9, NEON_GREEN, 1)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


rtc_config = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

webrtc_streamer(
    key="scifi-3d-spatial-hud",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=rtc_config,
    video_processor_factory=Spatial3DHudProcessor,
    media_stream_constraints={
        "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
        "audio": False,
    },
    async_processing=True,
)
