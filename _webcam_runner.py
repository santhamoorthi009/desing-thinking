import os, cv2, numpy as np
import mediapipe as mp
from tensorflow import keras

LANDMARK_PATH = r"D:\Expo Project\landmark_data"
MODEL_PATH    = r"D:\Expo Project\sign_model.h5"

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

model  = keras.models.load_model(MODEL_PATH)
labels = {i: lbl for i, lbl in enumerate(sorted(os.listdir(LANDMARK_PATH)))}
hands  = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)
cap    = cv2.VideoCapture(0)
FONT   = cv2.FONT_HERSHEY_SIMPLEX

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]
    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    ov = frame.copy()
    cv2.rectangle(ov,(0,h-90),(w,h),(10,15,30),-1)
    frame = cv2.addWeighted(ov,0.80,frame,0.20,0)
    ov2 = frame.copy()
    cv2.rectangle(ov2,(0,0),(w,44),(10,15,30),-1)
    frame = cv2.addWeighted(ov2,0.75,frame,0.25,0)
    cv2.putText(frame,"Inclusive Communication Platform  |  Q to quit",(12,28),FONT,0.52,(148,163,184),1)

    if result.multi_hand_landmarks:
        all_kp = []
        for hl in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame,hl,mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(96,165,250),thickness=2,circle_radius=4),
                mp_drawing.DrawingSpec(color=(45,212,191),thickness=2))
            kp = np.array([[lm.x,lm.y,lm.z] for lm in hl.landmark]).flatten()
            all_kp.extend(kp)
        if len(result.multi_hand_landmarks)==1:
            all_kp.extend([0]*(21*3))
        pred    = model.predict(np.array(all_kp).reshape(1,-1),verbose=0)
        idx     = np.argmax(pred)
        conf    = float(np.max(pred))
        gesture = labels[idx]
        cv2.putText(frame,gesture,(20,h-28),FONT,2.2,(96,165,250),3)
        bx1,by1,bx2,by2=220,h-58,w-20,h-40
        cv2.rectangle(frame,(bx1,by1),(bx2,by2),(30,40,60),-1)
        fill=int((bx2-bx1)*conf)
        col=(45,212,191) if conf>.75 else (96,165,250) if conf>.5 else (167,139,250)
        cv2.rectangle(frame,(bx1,by1),(bx1+fill,by2),col,-1)
        cv2.putText(frame,f"{conf*100:.0f}%",(bx2+4,by2),FONT,0.55,(240,249,255),1)
    else:
        cv2.putText(frame,"No hand detected",(20,h-28),FONT,1.1,(167,139,250),2)

    cv2.imshow("Sign Language Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
