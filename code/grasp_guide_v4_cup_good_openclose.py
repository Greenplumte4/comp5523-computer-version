import cv2
import time
import math
import subprocess
import os
import csv
import mediapipe as mp
from ultralytics import YOLO
import speech_recognition as sr  

# =========================
# Parameters (参数区)
# =========================
TARGET_WIDTH_THRESHOLD = 30 
DEADZONE_PX = 40          
STOP_DIST_PX = 160         
TIP_INTERVAL = 0.9        

# ✨ 新增核心判定参数
# 当指尖与目标记忆点的距离小于此像素值时，判定为“碰到/遮挡”，即抓取成功。
# 你可以根据实际测试调整这个数字（比如30-50）
TIP_TOUCH_DIST_PX = 120  

# 目标字典
CLASS_MAP = {
    'bottle': 39,
    'cup': 41,
    'cell phone': 67,
    'phone': 67
}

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

# =========================
# Voice Functions (嘴巴和耳朵)
# =========================
def speak_en(text: str):
    try:
        subprocess.Popen(["say", text])
    except Exception:
        pass

def speak_blocking(text: str):
    print(f"🤖 APP: {text}")
    try:
        subprocess.run(["say", text])
    except Exception:
        pass

def listen_for_command():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("🎤 麦克风已开启，请说话...")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
            text = recognizer.recognize_google(audio, language="en-US").lower()
            print(f"👤 USER: {text}")
            return text
        except sr.WaitTimeoutError:
            print("👤 USER: [沉默]")
            return ""
        except sr.UnknownValueError:
            print("👤 USER: [无法识别的语音]")
            return ""
        except Exception as e:
            print(f"录音出错: {e}")
            return ""

# =========================
# Utility Functions
# =========================
def center_of_box(x1, y1, x2, y2):
    return int((x1 + x2) / 2), int((y1 + y2) / 2)

def l2(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

def lm_xy(lm, w, h):
    return int(lm.x * w), int(lm.y * h)

def hand_center_from_landmarks(hand_landmarks, w, h):
    p0 = hand_landmarks.landmark[0]
    p9 = hand_landmarks.landmark[9]
    return int(((p0.x + p9.x) / 2) * w), int(((p0.y + p9.y) / 2) * h)

# 👈 新增核心功能：获取指尖位置
def get_finger_tips(hand_landmarks, w, h):
    # 指尖 Landmark IDs: Index=8, Middle=12, Ring=16, Pinky=20
    tip_ids = [8, 12, 16, 20]
    tips = []
    for tid in tip_ids:
        tips.append(lm_xy(hand_landmarks.landmark[tid], w, h))
    return tips

# =========================
# State Machine Variables
# =========================
STATE_IDLE = "IDLE"       
STATE_SEARCH = "SEARCH"
STATE_REACH = "REACH"
STATE_OPENED = "OPENED"
STATE_DONE = "DONE"

state = STATE_IDLE
TARGET_CLASS_ID = -1      
current_target_name = ""
open_stable = 0
close_stable = 0

trial_start_time = None
trial_count = 1  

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

print("\nStarting camera... Press 'ESC' to exit.")

while cap.isOpened():
    ok, frame = cap.read()
    if not ok: break

    frame = cv2.flip(frame, 1) 
    h, w, _ = frame.shape

    # ==========================================
    # 🗣️ 语音交互拦截器 & 场景扫描 (只在 IDLE 状态触发)
    # ==========================================
    if state == STATE_IDLE:
        cv2.putText(frame, "Press 'C' to Chat with Assistant", (20, h // 2), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
        cv2.imshow("Interactive Grasping System", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == 27: break
        
        # 按下 'C' 键触发语音聊天
        if key in (ord('c'), ord('C')):
            speak_blocking("How can I help you?")
            user_text = listen_for_command()
            
            # ✨ 强力同义词字典
            SYNONYMS = {
                'bottle': ['bottle', 'water', 'milk', 'coke', 'drink', 'liquid', 'balto'],
                'cup':    ['cup', 'glass', 'mug', 'tea'],
                'phone':  ['phone', 'cell phone', 'mobile', 'photo'] 
            }
            
            found_target = False
            target_to_set = ""
            
            for official_name, keywords in SYNONYMS.items():
                for word in keywords:
                    if word in user_text:
                        target_to_set = official_name
                        found_target = True
                        break
                if found_target: break
            
            if found_target:
                TARGET_CLASS_ID = CLASS_MAP[target_to_set]
                current_target_name = target_to_set
                speak_blocking(f"Okay, looking for the {target_to_set}.")
                
                # 🌟 全新功能：全局场景扫描与从左到右播报
                yolo_scan = model(frame, verbose=False)[0]
                detected_items = []
                
                if yolo_scan.boxes is not None:
                    for b in yolo_scan.boxes:
                        if float(b.conf[0]) > 0.4:  
                            x1, y1, x2, y2 = b.xyxy[0].tolist()
                            cls_id = int(b.cls[0])
                            if cls_id in CLASS_MAP.values(): 
                                cls_name = model.names[cls_id]
                                detected_items.append((x1, cls_name)) 
                
                if len(detected_items) > 0:
                    detected_items.sort(key=lambda item: item[0])
                    item_names = [item[1] for item in detected_items]
                    
                    if len(item_names) == 1:
                        desc = f"I see a {item_names[0]} in front of you."
                    else:
                        desc = "From left to right, I see: " + ", then ".join(item_names) + "."
                    
                    speak_blocking(desc)
                    speak_blocking("Please move your hand into the camera.")
                else:
                    speak_blocking("I don't see anything clearly yet, but please move your hand.")
                
                # 扫描播报完毕，正式进入寻找和引导状态
                state = STATE_SEARCH
                trial_start_time = time.time()
                
            elif user_text != "":
                speak_blocking("Sorry, I don't know that object. You can ask for a bottle, cup, or phone.")
                
        continue 

    # ---------- Hand Detection ----------
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hand_results = hands.process(frame_rgb)
    hand_xy = None
    finger_tips = [] # 👈 用于记录指尖
    if hand_results.multi_hand_landmarks:
        handLms = hand_results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
        hand_xy = hand_center_from_landmarks(handLms, w, h)
        
        # ✨ 获取核心指尖位置
        finger_tips = get_finger_tips(handLms, w, h)
        for tip in finger_tips:
            cv2.circle(frame, tip, 8, (0, 0, 255), -1) # 画出红色的指尖

        cv2.circle(frame, hand_xy, 8, (0, 255, 0), -1)

    # ---------- Object Detection ----------
    yolo_res = model(frame, classes=[TARGET_CLASS_ID], verbose=False)[0]
    current_best_box = None
    best_conf = 0.0

    if yolo_res.boxes is not None and len(yolo_res.boxes) > 0:
        for b in yolo_res.boxes:
            conf = float(b.conf[0])
            if conf < 0.50: continue
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            hx, hy = hand_xy if hand_xy else (-1000, -1000)
            
            margin = 40 
            is_hand_mistake = False
            if state == STATE_SEARCH and (x1 - margin < hx < x2 + margin) and (y1 - margin < hy < y2 + margin):
                is_hand_mistake = True
            
            if conf > best_conf and not is_hand_mistake:
                best_conf = conf
                current_best_box = (int(x1), int(y1), int(x2), int(y2))

    if current_best_box is not None:
        x1, y1, x2, y2 = current_best_box
        last_known_obj_xy = center_of_box(x1, y1, x2, y2)
        last_known_obj_width = x2 - x1 
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, f"{current_target_name} {best_conf:.2f}", (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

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
        # ===== SEARCH =====
        if state == STATE_SEARCH:
            if last_known_obj_xy is None:
                tip_text = f"Searching for {current_target_name}"
                update_tip(tip_text)
            else:
                dx = last_known_obj_xy[0] - hand_xy[0]
                dy = last_known_obj_xy[1] - hand_xy[1]
                dist = math.sqrt(dx*dx + dy*dy)
                cv2.arrowedLine(frame, hand_xy, last_known_obj_xy, (0, 255, 255), 3, tipLength=0.2)

                if dist < STOP_DIST_PX:
                    if last_known_obj_width > TARGET_WIDTH_THRESHOLD:
                        state = STATE_REACH
                        open_stable = 0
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

        # ===== REACH =====
        elif state == STATE_REACH:
            tip_text = "Please reach for it" # 修改更温和的提示
            update_tip(tip_text)
            
            if len(finger_tips) > 0 and last_known_obj_xy is not None:
                is_touching = False
                # ✨ 核心改动：检查任何一个指尖是否贴近目标点
                for tip_xy in finger_tips:
                    dist_to_obj = math.sqrt((tip_xy[0] - last_known_obj_xy[0])**2 + (tip_xy[1] - last_known_obj_xy[1])**2)
                    if dist_to_obj < TIP_TOUCH_DIST_PX:
                        is_touching = True
                        break
                
                # 如果指尖碰到或挡住记忆点
                if is_touching:
                    state = STATE_DONE # 短暂进入 DONE
                    speak_blocking("Good, you caught it!") 
                    
                    elapsed_time = time.time() - trial_start_time
                    with open(CSV_FILE, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([trial_count, 1, round(elapsed_time, 2), current_target_name])
                    print(f"Trial {trial_count} recorded: {elapsed_time:.2f}s")
                    trial_count += 1
                    
                    state = STATE_IDLE
                    last_known_obj_xy = None
                    last_known_obj_width = 0

    cv2.putText(frame, f"STATE: {state}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
    cv2.putText(frame, f"TIP: {last_tip_text}", (20, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
    cv2.imshow("Interactive Grasping System", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27: break

cap.release()
cv2.destroyAllWindows()