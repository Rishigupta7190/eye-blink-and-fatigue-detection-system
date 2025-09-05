import cv2
import dlib
import time
from imutils import face_utils
from scipy.spatial import distance as dist
from collections import deque

# ===== Parameters =====
TEST_DURATION = 30        
CALIBRATION_TIME = 3      
tt_frame = 3              

# ===== Dlib Setup =====
detector = dlib.get_frontal_face_detector()
lm_model = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
(L_start, L_end) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(R_start, R_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

def EAR_cal(eye):
    v1 = dist.euclidean(eye[1], eye[5])
    v2 = dist.euclidean(eye[2], eye[4])
    h1 = dist.euclidean(eye[0], eye[3])
    return (v1 + v2) / (2.0 * h1)

# ===== Blink & Fatigue Tracking =====
blink_count = 0
blink_durations = []
eye_closed_frames = deque()
frame_counter = 0
blink_start_time = None
calibration_ears = []

# ===== Start Camera =====
cam = cv2.VideoCapture(0)
cam.set(3, 640)
cam.set(4, 480)

print("=== Fatigue Test Starting ===")
print(f"Calibration for {CALIBRATION_TIME}s... keep your eyes open normally.")

start_time = time.time()
ptime = 0
blink_thresh = None

while True:
    ret, frame = cam.read()
    if not ret:
        break

    img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(img_gray)
    eyes_closed = False

    for face in faces:
        shapes = lm_model(img_gray, face)
        shape = face_utils.shape_to_np(shapes)

        lefteye = shape[L_start:L_end]
        righteye = shape[R_start:R_end]

        left_EAR = EAR_cal(lefteye)
        right_EAR = EAR_cal(righteye)
        avg_EAR = (left_EAR + right_EAR) / 2

        # Calibration phase
        if time.time() - start_time <= CALIBRATION_TIME:
            calibration_ears.append(avg_EAR)
        else:
            if blink_thresh is None:
                blink_thresh = sum(calibration_ears) / len(calibration_ears) * 0.75
                print(f"[INFO] EAR blink threshold set to: {blink_thresh:.3f}")

        # Blink detection
        if blink_thresh is not None:
            if avg_EAR < blink_thresh:
                frame_counter += 1
                eyes_closed = True
                if blink_start_time is None:
                    blink_start_time = time.time()
            else:
                if frame_counter >= tt_frame:
                    blink_count += 1
                    blink_duration = time.time() - blink_start_time if blink_start_time else 0
                    blink_durations.append(blink_duration)
                frame_counter = 0
                blink_start_time = None

    # Store closed/open state
    eye_closed_frames.append((time.time(), 1 if eyes_closed else 0))

    # Exit after TEST_DURATION
    if time.time() - start_time >= TEST_DURATION:
        break

    # Optional: live display
    cv2.putText(frame, f'Time: {int(TEST_DURATION - (time.time() - start_time))}s',
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow("Fatigue Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()

# ===== Final Calculations =====
if blink_durations:
    avg_blink_duration = sum(blink_durations) / len(blink_durations)
else:
    avg_blink_duration = 0

perclos = (sum(v for _, v in eye_closed_frames) / len(eye_closed_frames)) * 100 if eye_closed_frames else 0
blinks_per_min = blink_count * (60 / TEST_DURATION)

# ===== Fatigue Classification =====
if blinks_per_min > 12 and perclos < 10 and avg_blink_duration < 0.25:
    fatigue_level = "ACTIVE"
elif (8 <= blinks_per_min <= 12) or (10 <= perclos < 20):
    fatigue_level = "MILD FATIGUE"
elif (5 <= blinks_per_min < 8) or (20 <= perclos < 30) or (avg_blink_duration >= 0.25):
    fatigue_level = "FATIGUE"
else:
    fatigue_level = "SEVERE FATIGUE"

# ===== Results =====
print("\n=== TEST RESULTS ===")
print(f"Test Duration: {TEST_DURATION}s")
print(f"Blink Count: {blink_count}")
print(f"Blink Rate (per min): {blinks_per_min:.1f}")
print(f"Avg Blink Duration: {avg_blink_duration:.2f}s")
print(f"PERCLOS: {perclos:.1f}%")
print(f"Fatigue Level: {fatigue_level}")
