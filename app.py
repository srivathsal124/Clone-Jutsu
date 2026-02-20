import cv2
import mediapipe as mp
import numpy as np
import random
import time

# ----------------------------
# MediaPipe Setup
# ----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# ----------------------------
# Smoke Particle System
# ----------------------------
particles = []

def spawn_particles(x, y):
    for _ in range(15):
        particles.append([
            x, y,
            random.uniform(-2, 2),
            random.uniform(-3, -1),
            random.randint(8, 15)
        ])

def update_particles(frame):
    for p in particles[:]:
        p[0] += p[2]
        p[1] += p[3]
        p[4] -= 1

        cv2.circle(frame, (int(p[0]), int(p[1])), 6, (200, 200, 200), -1)

        if p[4] <= 0:
            particles.remove(p)

# ----------------------------
# Gesture Detection
# ----------------------------
def check_diagonal_pose(results):
    if not results.multi_hand_landmarks or len(results.multi_hand_landmarks) < 2:
        return False

    h1 = results.multi_hand_landmarks[0]
    h2 = results.multi_hand_landmarks[1]

    tip1 = h1.landmark[8]
    tip2 = h2.landmark[8]

    dist = ((tip1.x - tip2.x)**2 + (tip1.y - tip2.y)**2)**0.5
    return dist < 0.12

# ----------------------------
# Clone Effect with Pop Animation
# ----------------------------
pop_timer = 0

def clone_effect(frame):
    global pop_timer

    h, w, _ = frame.shape
    output = np.zeros_like(frame)

    clones = 5
    spacing = 35

    for i in range(clones, 0, -1):
        shift = i * spacing

        M = np.float32([[1, 0, -shift], [0, 1, 0]])
        shifted = cv2.warpAffine(frame, M, (w, h))

        alpha = 0.2 + (i * 0.12)

        if pop_timer > 0:
            alpha *= 1.5

        output = cv2.addWeighted(output, 1.0, shifted, alpha, 0)

    output = cv2.addWeighted(output, 1.0, frame, 1.0, 0)

    if pop_timer > 0:
        pop_timer -= 1

    return output

# ----------------------------
# Gesture Guide Overlay
# ----------------------------
def draw_gesture_guide(frame):
    h, w, _ = frame.shape

    cv2.line(frame, (w//2 - 100, h//2 + 50),
             (w//2 + 100, h//2 - 50),
             (0, 255, 255), 2)

    cv2.putText(frame, "Align hands diagonally",
                (w//2 - 160, h//2 + 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 255), 2)

# ----------------------------
# Webcam + Recording
# ----------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = None
recording = False

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    trigger = False

    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        if check_diagonal_pose(results):
            trigger = True

    draw_gesture_guide(frame)

    if trigger:
        pop_timer = 10
        h, w, _ = frame.shape
        spawn_particles(w//2, h//2)
        frame = clone_effect(frame)

    update_particles(frame)

    # Recording
    if recording and out is not None:
        out.write(frame)

    status = "REC" if recording else "LIVE"
    color = (0, 0, 255) if recording else (0, 255, 0)

    cv2.putText(frame, status, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    cv2.imshow("Clone Jutsu", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('r'):
        recording = not recording

        if recording:
            out = cv2.VideoWriter(
                f"clone_{int(time.time())}.avi",
                fourcc, 20.0,
                (frame.shape[1], frame.shape[0])
            )
        else:
            if out:
                out.release()

    if key == ord('q'):
        break

cap.release()
if out:
    out.release()
cv2.destroyAllWindows()