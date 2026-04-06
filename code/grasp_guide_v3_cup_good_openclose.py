import cv2
import time
import math
import subprocess
import os
import csv
import mediapipe as mp
from ultralytics import YOLO

# =========================
# 1. 动态目标选择 (Terminal Input)
# =========================
CLASS_MAP = {
    'bottle': 39,
    'cup': 41,
    'cell phone': 67
}

print("=====================================")
print("  Vision-Assisted Grasping System")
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
# Parameters
# =========================
TARGET_WIDTH_THRESHOLD = 150 
DEADZONE_PX = 40          
STOP_DIST_PX = 90         
TIP_INTERVAL = 0.9        

OPEN_RATIO_TH = 1.25      
CLOSE_RATIO_TH = 0.95     
STABLE_FRAMES = 4         

# CSV 文件设置
CSV_FILE = "experiment_results.csv"
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Trial", "Success", "Time_to_grasp_sec", "Object"])

# =========================
# Init: YOLO & MediaPipe
# =========================
model = YOLO("yolov8n.pt")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

def speak_en(text: str):
    try:
        subprocess.Popen(["say", text])
    except Exception:
        pass

def center_of_box(x1, y1, x2, y2):
    return int((x1 + x2) / 2), int((y1 + y2) / 2)

def l2(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

def lm_xy(lm, w, h):
    return int(lm.x * w), int(lm.y * h)

def hand_center_from_landmarks(hand_landmarks, w, h):
    p0 = hand_landmarks.landmark[0]
    p9 = hand_landmarks.landmark[9]
    x = int(((p0.x + p9.x) / 2) * w)
    y = int(((p0.y + p9.y) / 2) * h)
    return x, y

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

# =========================
# State Machine
# =========================
STATE_SEARCH = "SEARCH"
STATE_REACH = "REACH"
STATE_OPENED = "OPENED"
STATE_DONE = "DONE"

state = STATE_SEARCH
open_stable = 0
close_stable = 0
trial_start_time = None
trial_count = 1  

# ✨ 核心改动：目标记忆变量
last_known_obj_xy = None
last_known_obj_width = 0

cap = cv2.VideoCapture(0)

last_tip_time = 0.0
last_tip_text = ""
last_spoken_text = ""

def update_tip(tip: str):
    global last_tip_text, last_spoken_text, last_tip_time
    now = time.time()
    last_tip_text = tip

    if now - last_tip_time > TIP_INTERVAL:
        last_tip_time = now
        if last_tip_text != last_spoken_text:
            speak_en(last_tip_text)
            last_spoken_text = last_tip_text

print("\nStarting camera... Press 'ESC' to exit, 'R' to restart trial.")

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
    if hand_results.multi_hand_landmarks:
        handLms = hand_results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
        hand_xy = hand_center_from_landmarks(handLms, w, h)
        hand_ratio = hand_open_ratio(handLms, w, h)
        cv2.circle(frame, hand_xy, 8, (0, 255, 0), -1)

    # ---------- Object Detection ----------
    yolo_res = model(frame, classes=[TARGET_CLASS_ID], verbose=False)[0]

    current_best_box = None
    best_conf = 0.0

    if yolo_res.boxes is not None and len(yolo_res.boxes) > 0:
        for b in yolo_res.boxes:
            conf = float(b.conf[0])
            if conf < 0.50:
                continue
                
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            hx, hy = hand_xy if hand_xy else (-1000, -1000)
            
            # 防误判逻辑
            margin = 40 
            is_hand_mistake = False
            if state == STATE_SEARCH and (x1 - margin < hx < x2 + margin) and (y1 - margin < hy < y2 + margin):
                is_hand_mistake = True
            
            if conf > best_conf and not is_hand_mistake:
                best_conf = conf
                current_best_box = (int(x1), int(y1), int(x2), int(y2))

    # ✨ 核心改动：如果YOLO看到了物体，就“刷新记忆”
    if current_best_box is not None:
        x1, y1, x2, y2 = current_best_box
        last_known_obj_xy = center_of_box(x1, y1, x2, y2)
        last_known_obj_width = x2 - x1 

        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, f"TARGET {best_conf:.2f}", (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    # 在画面上画出“记忆中的目标”（用虚线或紫色表示）
    if last_known_obj_xy is not None:
        cv2.circle(frame, last_known_obj_xy, 8, (255, 0, 255), -1)
        cv2.putText(frame, "LOCKED", (last_known_obj_xy[0]+10, last_known_obj_xy[1]-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

    # ---------- State Machine Logic ----------
    tip_text = "..."
    
    if hand_xy is None:
        tip_text = "Hand not detected"
        update_tip(tip_text)
    else:
        if state == STATE_REACH:
            tip_text = "Open Hand"
            update_tip(tip_text)
            if hand_ratio is not None and hand_ratio > OPEN_RATIO_TH:
                open_stable += 1
            else:
                open_stable = max(0, open_stable - 1)
            if open_stable >= STABLE_FRAMES:
                state = STATE_OPENED
                close_stable = 0

        elif state == STATE_OPENED:
            tip_text = "Close Hand"
            update_tip(tip_text)
            if hand_ratio is not None and hand_ratio < CLOSE_RATIO_TH:
                close_stable += 1
            else:
                close_stable = max(0, close_stable - 1)
            if close_stable >= STABLE_FRAMES:
                state = STATE_DONE
                tip_text = "Good, you caught it!"
                update_tip(tip_text)
                
                # 记录数据
                elapsed_time = time.time() - trial_start_time
                with open(CSV_FILE, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([trial_count, 1, round(elapsed_time, 2), user_input])
                print(f"Trial {trial_count} recorded: {elapsed_time:.2f}s")
                trial_count += 1

        elif state == STATE_DONE:
            if trial_start_time is not None:
                elapsed = time.time() - trial_start_time
                cv2.putText(frame, f"Time-to-grasp: {elapsed:.2f}s",
                            (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 3)
            cv2.putText(frame, "DONE! Press R to restart", (20, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            update_tip("Good, you caught it!")

        # ✨ 核心改动：寻找阶段，不再依赖当前有没有看到，而是依赖“记忆里有没有”
        elif state == STATE_SEARCH:
            if last_known_obj_xy is None:
                tip_text = "Target not detected"
                update_tip(tip_text)
            else:
                dx = last_known_obj_xy[0] - hand_xy[0]
                dy = last_known_obj_xy[1] - hand_xy[1]
                dist = math.sqrt(dx*dx + dy*dy)

                cv2.arrowedLine(frame, hand_xy, last_known_obj_xy, (0, 255, 255), 3, tipLength=0.2)
                cv2.putText(frame, f"dx={int(dx)} dy={int(dy)} dist={int(dist)}",
                            (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"Obj Width: {last_known_obj_width}",
                            (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                if trial_start_time is None:
                    trial_start_time = time.time()

                if dist < STOP_DIST_PX:
                    if last_known_obj_width > TARGET_WIDTH_THRESHOLD:
                        state = STATE_REACH
                        open_stable = 0
                        close_stable = 0
                        tip_text = "Stop"
                    else:
                        tip_text = "Move Forward" 
                else:
                    if abs(dx) >= abs(dy):
                        if dx > DEADZONE_PX: tip_text = "Move Right"
                        elif dx < -DEADZONE_PX: tip_text = "Move Left"
                        else:
                            if dy > DEADZONE_PX: tip_text = "Move Down"
                            elif dy < -DEADZONE_PX: tip_text = "Move Up"
                            else: tip_text = "Move Closer"
                    else:
                        if dy > DEADZONE_PX: tip_text = "Move Down"
                        elif dy < -DEADZONE_PX: tip_text = "Move Up"
                        else:
                            if dx > DEADZONE_PX: tip_text = "Move Right"
                            elif dx < -DEADZONE_PX: tip_text = "Move Left"
                            else: tip_text = "Move Closer"

                update_tip(tip_text)

    cv2.putText(frame, f"STATE: {state}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
    cv2.putText(frame, f"TIP: {last_tip_text}", (20, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

    cv2.imshow("Final Grasp System (Memory Hack)", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  
        break
    elif key in (ord('r'), ord('R')):
        state = STATE_SEARCH
        open_stable = 0
        close_stable = 0
        trial_start_time = None
        last_tip_text = ""
        last_spoken_text = ""
        last_tip_time = 0.0
        # 清除记忆，准备下一次抓取
        last_known_obj_xy = None
        last_known_obj_width = 0

cap.release()
cv2.destroyAllWindows()