import cv2
import mediapipe as mp
import numpy as np
from math import hypot
from pycaw.pycaw import AudioUtilities

# ---------------- AUDIO SETUP ---------------- #

devices = AudioUtilities.GetSpeakers()
volume = devices.EndpointVolume

volMin, volMax = volume.GetVolumeRange()[:2]

# ---------------- MEDIAPIPE SETUP ---------------- #

mpHands = mp.solutions.hands
hands = mpHands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mpDraw = mp.solutions.drawing_utils

# ---------------- WEBCAM ---------------- #

cap = cv2.VideoCapture(0)

while True:

    success, img = cap.read()

    if not success:
        break

    img = cv2.flip(img, 1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    lmList = []

    # ---------------- HAND DETECTION ---------------- #

    if results.multi_hand_landmarks:

        for handlandmark in results.multi_hand_landmarks:

            for id, lm in enumerate(handlandmark.landmark):

                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)

                lmList.append((id, cx, cy))

            mpDraw.draw_landmarks(
                img,
                handlandmark,
                mpHands.HAND_CONNECTIONS
            )

    # ---------------- VOLUME CONTROL ---------------- #

    if lmList:

        x1, y1 = lmList[4][1], lmList[4][2]
        x2, y2 = lmList[8][1], lmList[8][2]

        cv2.circle(img, (x1, y1), 12, (255, 0, 255), -1)
        cv2.circle(img, (x2, y2), 12, (255, 0, 255), -1)

        cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

        length = hypot(x2 - x1, y2 - y1)

        # Volume Mapping
        vol = np.interp(length, [30, 200], [volMin, volMax])

        volume.SetMasterVolumeLevel(vol, None)

        # Volume Bar
        volBar = np.interp(length, [30, 200], [400, 150])

        # Volume Percentage
        volPer = np.interp(length, [30, 200], [0, 100])

        cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3)

        cv2.rectangle(
            img,
            (50, int(volBar)),
            (85, 400),
            (0, 255, 0),
            -1
        )

        cv2.putText(
            img,
            f'{int(volPer)} %',
            (35, 450),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            3
        )

    # ---------------- TITLE ---------------- #

    cv2.putText(
        img,
        "Gesture Volume Control",
        (180, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.imshow("Gesture Volume Control", img)

    # PRESS Q TO EXIT

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ---------------- CLEANUP ---------------- #

cap.release()
cv2.destroyAllWindows()