import cv2
import time
import math
import subprocess
import os
import csv
from collections import deque

import mediapipe as mp
from ultralytics import YOLO

# =========================
# 1. Dynamic Target Selection
# =========================
CLASS_MAP = {
    'bottle': 39,
    'cup': 41,
    'cell phone': 67
}

print("=====================================")
print(" Vision-Assisted Grasping System V2.5")
print("=====================================")

while True:
    user_input = input("Please enter the target object (bottle/cup/cell phone): ").strip().lower()
    if user_input in CLASS_MAP:
        TARGET_CLASS_ID = CLASS_MAP[user_input]
        print(f"Looking for: {user_input} (Class ID: {TARGET_CLASS_ID})...")
        break
    else:
        print("Invalid input! Please type 'bottle', 'cup', or 'cell phone'.")

# =========================
# State Constants
# =========================
STATE_SEARCH = "SEARCH"
STATE_REACH = "REACH"
STATE_OPENED = "OPENED"
STATE_DONE = "DONE"

# =========================
# Parameters
# =========================
MODEL_PATH = "yolov8s.pt"   # 如果太慢可改 yolov8n.pt
YOLO_IMGSZ = 640

# ---- search-stage relaxed ----
CONF_TH = 0.25
DEADZONE_PX = 45
STOP_DIST_PX = 135

OPEN_RATIO_TH = 1.10
CLOSE_RATIO_TH = 1.00   # fallback only
STABLE_FRAMES = 2

MAX_LOST_FRAMES = 30
HAND_BOX_MARGIN = 70
NEAR_TARGET_FRAMES_TH = 3

READY_FRAMES_TH = 8
TRIAL_TIMEOUT = 20

CHANGE_INTERVAL = 0.35
REPEAT_INTERVAL = 1.8

SHOW_DEBUG = True

# ---- adaptive close detection ----
RATIO_SMOOTH_WIN = 5
CLOSE_FACTOR = 0.92       # close if ratio falls below 88% of open peak
CLOSE_MIN_DROP = 0.15     # or at least 0.22 lower than open peak
CLOSE_FLOOR = 1.20        # prevent threshold from being unrealistically low

# =========================
# CSV logging
# =========================
CSV_FILE = "experiment_results.csv"
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Trial", "Success", "Time_to_grasp_sec", "Object", "Note"])

if os.path.exists(CSV_FILE):
    try:
        with open(CSV_FILE, "r", newline="") as f:
            rows = list(csv.reader(f))
            if len(rows) > 1:
                last_trial = rows[-1][0]
                trial_count = int(last_trial) + 1
            else:
                trial_count = 1
    except Exception:
        trial_count = 1
else:
    trial_count = 1

def record_trial(success, elapsed_time, obj_name, note=""):
    global trial_count
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            trial_count,
            int(success),
            round(elapsed_time, 2) if elapsed_time is not None else "",
            obj_name,
            note
        ])
    time_str = f"{elapsed_time:.2f}" if elapsed_time is not None else "NA"
    print(f"[CSV] Trial {trial_count} | success={int(success)} | time={time_str}s | object={obj_name} | note={note}")
    trial_count += 1

# =========================
# Init: YOLO & MediaPipe
# =========================
model = YOLO(MODEL_PATH)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# =========================
# Utility Functions
# =========================
speech_proc = None

def stop_speech():
    global speech_proc
    try:
        if speech_proc is not None and speech_proc.poll() is None:
            speech_proc.terminate()
    except Exception:
        pass
    speech_proc = None

def speak_en(text: str):
    global speech_proc
    try:
        if speech_proc is not None and speech_proc.poll() is None:
            speech_proc.terminate()
        speech_proc = subprocess.Popen(["say", text])
    except Exception:
        pass

def center_of_box(x1, y1, x2, y2):
    return int((x1 + x2) / 2), int((y1 + y2) / 2)

def l2(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

def lm_xy(lm, w, h):
    return int(lm.x * w), int(lm.y * h)

def hand_open_ratio(hand_landmarks, w, h):
    wrist = lm_xy(hand_landmarks.landmark[0], w, h)
    tips = [4, 8, 12, 16, 20]

    tip_dists = []
    for tid in tips:
        tip = lm_xy(hand_landmarks.landmark[tid], w, h)
        tip_dists.append(l2(tip, wrist))

    avg_tip = sum(tip_dists) / len(tip_dists)

    p5 = lm_xy(hand_landmarks.landmark[5], w, h)
    p17 = lm_xy(hand_landmarks.landmark[17], w, h)
    palm_w = max(l2(p5, p17), 1.0)

    return avg_tip / palm_w

def palm_center_from_landmarks(hand_landmarks, w, h):
    ids = [0, 5, 9, 13, 17]  # wrist + MCPs
    pts = [lm_xy(hand_landmarks.landmark[i], w, h) for i in ids]
    x = int(sum(p[0] for p in pts) / len(pts))
    y = int(sum(p[1] for p in pts) / len(pts))
    return x, y

def pinch_center_from_landmarks(hand_landmarks, w, h):
    thumb_tip = lm_xy(hand_landmarks.landmark[4], w, h)
    index_tip = lm_xy(hand_landmarks.landmark[8], w, h)
    x = (thumb_tip[0] + index_tip[0]) // 2
    y = (thumb_tip[1] + index_tip[1]) // 2
    return x, y

def get_hand_reference_point(hand_landmarks, w, h, state):
    if state == STATE_SEARCH:
        return palm_center_from_landmarks(hand_landmarks, w, h), "PALM"
    else:
        return pinch_center_from_landmarks(hand_landmarks, w, h), "PINCH"

def object_grasp_point(box, obj_name):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) // 2
    bh = y2 - y1

    if obj_name == "bottle":
        cy = int(y1 + 0.42 * bh)
    elif obj_name == "cup":
        cy = int(y1 + 0.50 * bh)
    elif obj_name == "cell phone":
        cy = int(y1 + 0.50 * bh)
    else:
        cy = (y1 + y2) // 2

    return cx, cy

def point_in_box(pt, box, margin=0):
    x, y = pt
    x1, y1, x2, y2 = box
    return (x1 - margin <= x <= x2 + margin) and (y1 - margin <= y <= y2 + margin)

def iou(boxA, boxB):
    ax1, ay1, ax2, ay2 = boxA
    bx1, by1, bx2, by2 = boxB

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    areaA = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    areaB = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = areaA + areaB - inter_area + 1e-6

    return inter_area / union

def select_target_box(yolo_boxes, prev_box=None):
    candidates = []

    if yolo_boxes is None or len(yolo_boxes) == 0:
        return None, 0.0

    for b in yolo_boxes:
        conf = float(b.conf[0])
        if conf < CONF_TH:
            continue
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        candidates.append(((x1, y1, x2, y2), conf))

    if not candidates:
        return None, 0.0

    if prev_box is not None:
        candidates.sort(key=lambda item: (iou(item[0], prev_box), item[1]), reverse=True)
        best_box, best_conf = candidates[0]
        if iou(best_box, prev_box) < 0.05:
            best_box, best_conf = max(candidates, key=lambda item: item[1])
        return best_box, best_conf

    return max(candidates, key=lambda item: item[1])

# =========================
# Failure Note Classifier
# =========================
def classify_timeout_note(hand_xy, best_box, state, hand_near_target):
    if hand_xy is None:
        return "timeout_no_hand"

    if best_box is None:
        return "timeout_search_no_target"

    if state == STATE_SEARCH:
        if not hand_near_target:
            return "timeout_search_not_near"
        return "timeout_search_transition"

    if state == STATE_REACH:
        return "timeout_reach_open_failed"

    if state == STATE_OPENED:
        return "timeout_opened_close_failed"

    return f"timeout_{state.lower()}"

def classify_abort_note(prefix, state):
    return f"{prefix}_{state.lower()}"

# =========================
# State Machine Variables
# =========================
state = STATE_SEARCH
open_stable = 0
close_stable = 0
near_target_frames = 0
trial_start_time = None

locked_box = None
lost_frames = 0

ready_frames = 0
system_ready = False

last_tip_time = 0.0
last_tip_text = ""
last_spoken_text = ""

ratio_buf = deque(maxlen=RATIO_SMOOTH_WIN)
smooth_hand_ratio = None

open_peak_ratio = None
dynamic_close_th = None

def update_tip(tip: str, allow_repeat=True, silent=False):
    global last_tip_text, last_spoken_text, last_tip_time
    now = time.time()

    changed = (tip != last_tip_text)
    last_tip_text = tip

    if silent:
        return

    should_speak = False

    if changed and (now - last_tip_time > CHANGE_INTERVAL):
        should_speak = True
    elif (not changed) and allow_repeat and (now - last_tip_time > REPEAT_INTERVAL):
        should_speak = True

    if should_speak:
        last_tip_time = now
        speak_en(tip)
        last_spoken_text = tip

def reset_trial_state():
    global state, open_stable, close_stable, near_target_frames
    global trial_start_time, locked_box, lost_frames
    global ready_frames, system_ready
    global last_tip_time, last_tip_text, last_spoken_text
    global ratio_buf, smooth_hand_ratio, open_peak_ratio, dynamic_close_th

    state = STATE_SEARCH
    open_stable = 0
    close_stable = 0
    near_target_frames = 0
    trial_start_time = None

    locked_box = None
    lost_frames = 0

    ready_frames = 0
    system_ready = False

    last_tip_time = 0.0
    last_tip_text = ""
    last_spoken_text = ""

    ratio_buf.clear()
    smooth_hand_ratio = None
    open_peak_ratio = None
    dynamic_close_th = None

    stop_speech()

# =========================
# Camera
# =========================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("\nStarting camera... Press 'ESC' to exit, 'R' to restart trial.")
print(f"Current thresholds: OPEN={OPEN_RATIO_TH}, CLOSE_FALLBACK={CLOSE_RATIO_TH}")
speak_en(f"Hello. I will help you pick up the {user_input}")

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # ---------- Hand Detection ----------
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hand_results = hands.process(frame_rgb)

    hand_xy = None
    hand_ratio = None
    smooth_hand_ratio = None
    hand_ref_name = "NA"

    if hand_results.multi_hand_landmarks:
        handLms = hand_results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

        hand_xy, hand_ref_name = get_hand_reference_point(handLms, w, h, state)
        hand_ratio = hand_open_ratio(handLms, w, h)

        ratio_buf.append(hand_ratio)
        s = sorted(ratio_buf)
        n = len(s)
        if n % 2 == 1:
            smooth_hand_ratio = s[n // 2]
        else:
            smooth_hand_ratio = 0.5 * (s[n // 2 - 1] + s[n // 2])

        cv2.circle(frame, hand_xy, 8, (255, 0, 0), -1)
        cv2.putText(frame, hand_ref_name, (hand_xy[0] + 10, hand_xy[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    else:
        ratio_buf.clear()

    # ---------- Object Detection ----------
    yolo_res = model(frame, classes=[TARGET_CLASS_ID], imgsz=YOLO_IMGSZ, verbose=False)[0]
    detected_box, detected_conf = select_target_box(yolo_res.boxes, prev_box=locked_box)

    using_locked_target = False
    best_box = None
    best_conf = 0.0
    target_source = "NONE"

    if detected_box is not None:
        locked_box = detected_box
        lost_frames = 0
        best_box = detected_box
        best_conf = detected_conf
        target_source = "DETECT"
    else:
        if locked_box is not None and lost_frames < MAX_LOST_FRAMES:
            best_box = locked_box
            best_conf = 0.0
            lost_frames += 1
            using_locked_target = True
            target_source = "LOCK"
        else:
            best_box = None
            locked_box = None
            lost_frames = 0
            target_source = "NONE"

    # ---------- Object grasp point ----------
    obj_xy = None
    if best_box is not None:
        x1, y1, x2, y2 = best_box
        obj_xy = object_grasp_point(best_box, user_input)

        box_color = (0, 165, 255) if using_locked_target else (255, 0, 0)
        label = "LOCKED TARGET" if using_locked_target else f"TARGET {best_conf:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        cv2.circle(frame, obj_xy, 8, (0, 255, 255), -1)
        cv2.putText(frame, label, (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)
        cv2.putText(frame, "GRASP PT", (obj_xy[0] + 10, obj_xy[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

    # ---------- Relationship Estimation ----------
    hand_near_target = False
    dist = None
    dx, dy = None, None

    if hand_xy is not None and obj_xy is not None and best_box is not None:
        dx = obj_xy[0] - hand_xy[0]
        dy = obj_xy[1] - hand_xy[1]
        dist = math.sqrt(dx * dx + dy * dy)

        hand_near_target = point_in_box(hand_xy, best_box, margin=HAND_BOX_MARGIN) or (dist < STOP_DIST_PX)

        cv2.arrowedLine(frame, hand_xy, obj_xy, (0, 255, 255), 3, tipLength=0.2)
        cv2.putText(frame, f"dx={int(dx)} dy={int(dy)} dist={int(dist)}",
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # ---------- Near-zone visualization ----------
    if best_box is not None:
        x1, y1, x2, y2 = best_box
        zx1 = max(0, x1 - HAND_BOX_MARGIN)
        zy1 = max(0, y1 - HAND_BOX_MARGIN)
        zx2 = min(w - 1, x2 + HAND_BOX_MARGIN)
        zy2 = min(h - 1, y2 + HAND_BOX_MARGIN)

        zone_color = (0, 255, 0) if hand_near_target else (120, 120, 120)
        cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), zone_color, 1)
        cv2.putText(frame, "NEAR ZONE", (zx1, max(20, zy1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, zone_color, 2)

    # ---------- Ready logic ----------
    if hand_xy is not None and best_box is not None:
        ready_frames += 1
    else:
        ready_frames = 0

    if ready_frames >= READY_FRAMES_TH:
        system_ready = True

    if system_ready and trial_start_time is None:
        trial_start_time = time.time()

    # ---------- Timeout ----------
    if trial_start_time is not None and state != STATE_DONE:
        elapsed_now = time.time() - trial_start_time
        if elapsed_now > TRIAL_TIMEOUT:
            note = classify_timeout_note(hand_xy, best_box, state, hand_near_target)
            record_trial(0, elapsed_now, user_input, note)
            reset_trial_state()
            speak_en("Trial timed out. Resetting")
            continue

    # ---------- State Machine ----------
    tip_text = "..."

    if not system_ready:
        tip_text = "Initializing... show hand and target"
        update_tip(tip_text, silent=True)

    else:
        if state == STATE_DONE:
            elapsed = time.time() - trial_start_time if trial_start_time is not None else 0.0
            cv2.putText(frame, f"Time-to-grasp: {elapsed:.2f}s",
                        (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 3)
            cv2.putText(frame, "DONE! Press R to restart", (20, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            update_tip("Good, you caught it", allow_repeat=False)

        elif hand_xy is None:
            tip_text = "Show your hand"
            near_target_frames = 0
            open_stable = 0
            close_stable = 0
            open_peak_ratio = None
            dynamic_close_th = None
            state = STATE_SEARCH
            update_tip(tip_text)

        elif best_box is None:
            tip_text = "Target not detected"
            near_target_frames = 0
            open_stable = 0
            close_stable = 0
            open_peak_ratio = None
            dynamic_close_th = None
            state = STATE_SEARCH
            update_tip(tip_text)

        elif state == STATE_SEARCH:
            open_peak_ratio = None
            dynamic_close_th = None

            if hand_near_target:
                near_target_frames += 1
            else:
                near_target_frames = 0

            if near_target_frames >= NEAR_TARGET_FRAMES_TH:
                state = STATE_REACH
                open_stable = 0
                close_stable = 0
                open_peak_ratio = None
                dynamic_close_th = None
                tip_text = "Stop. Open Hand"
            else:
                if abs(dx) >= abs(dy):
                    if dx > DEADZONE_PX:
                        tip_text = "Move Right"
                    elif dx < -DEADZONE_PX:
                        tip_text = "Move Left"
                    else:
                        if dy > DEADZONE_PX:
                            tip_text = "Move Down"
                        elif dy < -DEADZONE_PX:
                            tip_text = "Move Up"
                        else:
                            tip_text = "Stop"
                else:
                    if dy > DEADZONE_PX:
                        tip_text = "Move Down"
                    elif dy < -DEADZONE_PX:
                        tip_text = "Move Up"
                    else:
                        if dx > DEADZONE_PX:
                            tip_text = "Move Right"
                        elif dx < -DEADZONE_PX:
                            tip_text = "Move Left"
                        else:
                            tip_text = "Stop"

            update_tip(tip_text)

        elif state == STATE_REACH:
            if not hand_near_target:
                state = STATE_SEARCH
                near_target_frames = 0
                open_stable = 0
                open_peak_ratio = None
                dynamic_close_th = None
                tip_text = "Move back to target"
                update_tip(tip_text)
            else:
                tip_text = "Open Hand"

                if smooth_hand_ratio is not None:
                    if open_peak_ratio is None:
                        open_peak_ratio = smooth_hand_ratio
                    else:
                        open_peak_ratio = max(open_peak_ratio, smooth_hand_ratio)

                if smooth_hand_ratio is not None and smooth_hand_ratio > OPEN_RATIO_TH:
                    open_stable += 1
                else:
                    open_stable = max(0, open_stable - 1)

                if open_stable >= STABLE_FRAMES:
                    state = STATE_OPENED
                    close_stable = 0

                    if open_peak_ratio is None:
                        open_peak_ratio = smooth_hand_ratio if smooth_hand_ratio is not None else OPEN_RATIO_TH

                    dynamic_close_th = max(
                        CLOSE_FLOOR,
                        min(open_peak_ratio * CLOSE_FACTOR, open_peak_ratio - CLOSE_MIN_DROP)
                    )

                    tip_text = "Close Hand"

                update_tip(tip_text)

        elif state == STATE_OPENED:
            if not hand_near_target:
                state = STATE_SEARCH
                near_target_frames = 0
                close_stable = 0
                open_peak_ratio = None
                dynamic_close_th = None
                tip_text = "Move back to target"
                update_tip(tip_text)
            else:
                tip_text = "Close Hand"

                current_close_th = dynamic_close_th if dynamic_close_th is not None else CLOSE_RATIO_TH

                if smooth_hand_ratio is not None and smooth_hand_ratio <= current_close_th:
                    close_stable += 1
                else:
                    close_stable = max(0, close_stable - 1)

                if close_stable >= STABLE_FRAMES:
                    state = STATE_DONE
                    tip_text = "Good, you caught it"
                    elapsed_time = time.time() - trial_start_time if trial_start_time is not None else 0.0
                    record_trial(1, elapsed_time, user_input, "success")

                update_tip(tip_text)

    # ---------- UI ----------
    cv2.putText(frame, f"STATE: {state}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
    cv2.putText(frame, f"TIP: {last_tip_text}", (20, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
    cv2.putText(frame, "Mode: Single-object tabletop | V1.5 adaptive-close", (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

    # ---------- Debug Info ----------
    if SHOW_DEBUG:
        trial_active = (trial_start_time is not None)
        raw_ratio_str = f"{hand_ratio:.2f}" if hand_ratio is not None else "NA"
        smooth_ratio_str = f"{smooth_hand_ratio:.2f}" if smooth_hand_ratio is not None else "NA"
        open_peak_str = f"{open_peak_ratio:.2f}" if open_peak_ratio is not None else "NA"
        dyn_close_str = f"{dynamic_close_th:.2f}" if dynamic_close_th is not None else "NA"
        dist_str = f"{dist:.1f}" if dist is not None else "NA"
        conf_str = f"{best_conf:.2f}" if best_box is not None and not using_locked_target else ("LOCK" if using_locked_target else "NA")

        debug_lines = [
            f"Trial: {trial_count}",
            f"TrialActive: {trial_active}",
            f"Ready: {system_ready} ({ready_frames}/{READY_FRAMES_TH})",
            f"HandRef: {hand_ref_name}",
            f"TargetSource: {target_source}",
            f"NearTarget: {hand_near_target}",
            f"NearFrames: {near_target_frames}",
            f"OpenStable: {open_stable}",
            f"CloseStable: {close_stable}",
            f"OpenTH: {OPEN_RATIO_TH:.2f}",
            f"CloseTH(fallback): {CLOSE_RATIO_TH:.2f}",
            f"OpenPeak: {open_peak_str}",
            f"DynCloseTH: {dyn_close_str}",
            f"HandRatioRaw: {raw_ratio_str}",
            f"HandRatioSmooth: {smooth_ratio_str}",
            f"LostFrames: {lost_frames}",
            f"TargetConf: {conf_str}",
            f"Dist: {dist_str}",
            f"LastSpoken: {last_spoken_text if last_spoken_text else 'NA'}"
        ]

        y0 = 250
        for i, line in enumerate(debug_lines):
            cv2.putText(frame, line, (20, y0 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 0), 2)

    cv2.imshow("Final Grasp System V1.5", frame)

    # ---------- Keyboard ----------
    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC
        if trial_start_time is not None and state != STATE_DONE:
            elapsed_time = time.time() - trial_start_time
            note = classify_abort_note("exit_before_success", state)
            record_trial(0, elapsed_time, user_input, note)
        break

    elif key in (ord('r'), ord('R')):
        if trial_start_time is not None and state != STATE_DONE:
            elapsed_time = time.time() - trial_start_time
            note = classify_abort_note("manual_restart", state)
            record_trial(0, elapsed_time, user_input, note)
        reset_trial_state()
        speak_en("Trial reset")

stop_speech()
cap.release()
cv2.destroyAllWindows()