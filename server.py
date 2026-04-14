import os, cv2, threading, asyncio, time
import mediapipe as mp
import numpy as np

try:
    import tensorflow as tf
    from tensorflow import keras
    TF_OK = True
except ImportError:
    TF_OK = False

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List
import uvicorn

# ── Paths (relative — works on any machine) ────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_PATH     = os.path.join(BASE_DIR, "dataset")
LANDMARK_PATH = os.path.join(BASE_DIR, "landmark_data")
MODEL_PATH    = os.path.join(BASE_DIR, "sign_model.h5")

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ── Model cache (loaded once at startup) ───────────────────────────────────────
_model  = None
_labels = None

def get_model():
    global _model, _labels
    if _model is None and TF_OK and os.path.exists(MODEL_PATH) and os.path.isdir(LANDMARK_PATH):
        try:
            _model  = keras.models.load_model(MODEL_PATH)
            _labels = {i: lbl for i, lbl in enumerate(sorted(os.listdir(LANDMARK_PATH)))}
        except Exception as e:
            print(f"[WARN] Could not load model: {e}")
    return _model, _labels


# ── /predict endpoint (called by browser JS) ───────────────────────────────────
class LandmarkPayload(BaseModel):
    landmarks: List[float]

@app.post("/predict")
def predict(payload: LandmarkPayload):
    model, labels = get_model()
    if model is None:
        return {"gesture": "No Model", "confidence": 0}
    if len(payload.landmarks) != 126:
        return {"gesture": "Bad input", "confidence": 0}
    try:
        arr  = np.array(payload.landmarks, dtype=np.float32).reshape(1, -1)
        pred = model.predict(arr, verbose=0)
        idx  = int(np.argmax(pred))
        conf = float(np.max(pred))
        return {"gesture": labels.get(idx, "?"), "confidence": round(conf, 3)}
    except Exception as e:
        return {"gesture": "Error", "confidence": 0, "detail": str(e)}


# ── Serve index.html ───────────────────────────────────────────────────────────
@app.get("/")
def serve_index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


# ── Helpers ────────────────────────────────────────────────────────────────────
def count_classes(path):
    if os.path.isdir(path):
        classes = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
        return f"{len(classes)} classes"
    return None


# ── /info ──────────────────────────────────────────────────────────────────────
@app.get("/info")
def info():
    return {
        "dataset":   count_classes(DATA_PATH)    or "Not found",
        "landmarks": count_classes(LANDMARK_PATH) or "Not found",
        "model":     "Ready ✓" if os.path.exists(MODEL_PATH) else "Not trained",
    }


# ── SSE wrapper ────────────────────────────────────────────────────────────────
async def sse_stream(gen_fn):
    async def event_gen():
        loop  = asyncio.get_event_loop()
        queue = asyncio.Queue()

        def run():
            try:
                for msg in gen_fn():
                    loop.call_soon_threadsafe(queue.put_nowait, msg)
            except Exception as e:
                loop.call_soon_threadsafe(queue.put_nowait, f"❌ Error: {e}")
            loop.call_soon_threadsafe(queue.put_nowait, "__DONE__")

        threading.Thread(target=run, daemon=True).start()

        while True:
            msg = await queue.get()
            yield f"data: {msg}\n\n"
            if msg == "__DONE__":
                break

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Extract landmarks ──────────────────────────────────────────────────────────
def extract_gen():
    if not os.path.isdir(DATA_PATH):
        yield f"❌ Dataset folder not found: {DATA_PATH}"
        return

    os.makedirs(LANDMARK_PATH, exist_ok=True)
    hands  = mp_hands.Hands(static_image_mode=True, max_num_hands=2,
                             min_detection_confidence=0.5)
    labels = sorted([d for d in os.listdir(DATA_PATH)
                     if os.path.isdir(os.path.join(DATA_PATH, d))])

    if not labels:
        yield "❌ No class folders found inside dataset/"
        hands.close()
        return

    total = sum(
        len(os.listdir(os.path.join(DATA_PATH, l))) for l in labels
    )
    done = 0

    for label in labels:
        class_folder = os.path.join(DATA_PATH, label)
        save_folder  = os.path.join(LANDMARK_PATH, label)
        os.makedirs(save_folder, exist_ok=True)

        for idx, img_file in enumerate(os.listdir(class_folder)):
            img_path = os.path.join(class_folder, img_file)
            image    = cv2.imread(img_path)
            if image is None:
                done += 1
                continue

            result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

            if result.multi_hand_landmarks:
                all_kp = []
                for hl in result.multi_hand_landmarks:
                    kp = np.array([[lm.x, lm.y, lm.z]
                                   for lm in hl.landmark]).flatten()
                    all_kp.extend(kp)
                if len(result.multi_hand_landmarks) == 1:
                    all_kp.extend([0] * 63)
                keypoints = np.array(all_kp[:126])
            else:
                keypoints = np.zeros(126)

            np.save(os.path.join(save_folder, f"{idx}.npy"), keypoints)
            done += 1
            yield f"Extracting... {done}/{total}  [{label}]"

    hands.close()
    yield "✅ Landmark extraction complete!"


# ── Train model ────────────────────────────────────────────────────────────────
def train_gen():
    if not TF_OK:
        yield "❌ TensorFlow not installed. Run: pip install tensorflow"
        return

    if not os.path.isdir(LANDMARK_PATH):
        yield "❌ Landmark folder not found. Run extraction first."
        return

    labels = sorted([d for d in os.listdir(LANDMARK_PATH)
                     if os.path.isdir(os.path.join(LANDMARK_PATH, d))])
    if not labels:
        yield "❌ No landmark classes found. Run extraction first."
        return

    X, y = [], []
    for idx, label in enumerate(labels):
        folder = os.path.join(LANDMARK_PATH, label)
        for file in os.listdir(folder):
            if file.endswith(".npy"):
                data = np.load(os.path.join(folder, file))
                if data.shape[0] == 126:
                    X.append(data)
                    y.append(idx)

    if not X:
        yield "❌ No valid .npy files found. Re-run extraction."
        return

    X = np.array(X)
    y = np.array(y)
    yield f"📦 Loaded {len(X)} samples across {len(labels)} classes."

    model = keras.Sequential([
        keras.layers.Input(shape=(126,)),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(64,  activation="relu"),
        keras.layers.Dense(len(labels), activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    log_queue = []
    done_flag = [False]

    class LogCB(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            acc  = (logs.get("accuracy",     0) or 0) * 100
            vacc = (logs.get("val_accuracy", 0) or 0) * 100
            log_queue.append(
                f"Epoch {epoch+1:02d}/30  —  acc: {acc:.1f}%  val: {vacc:.1f}%"
            )

    def fit():
        model.fit(X, y, epochs=30, batch_size=32,
                  validation_split=0.2, callbacks=[LogCB()], verbose=0)
        model.save(MODEL_PATH)
        done_flag[0] = True

    threading.Thread(target=fit, daemon=True).start()

    while not done_flag[0]:
        while log_queue:
            yield log_queue.pop(0)
        time.sleep(0.3)

    while log_queue:
        yield log_queue.pop(0)

    yield "✅ Model trained and saved!"


# ── Live webcam (runs in same process, own thread) ─────────────────────────────
_webcam_thread = None
_webcam_stop   = threading.Event()


def _webcam_worker():
    if not TF_OK or not os.path.exists(MODEL_PATH):
        print("[WEBCAM] Model not found.")
        return

    model  = keras.models.load_model(MODEL_PATH)
    labels = {i: lbl for i, lbl in enumerate(sorted(os.listdir(LANDMARK_PATH)))}
    hands  = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                             min_detection_confidence=0.5)
    cap    = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[WEBCAM] Cannot open camera.")
        hands.close()
        return

    FONT = cv2.FONT_HERSHEY_SIMPLEX
    _webcam_stop.clear()

    while cap.isOpened() and not _webcam_stop.is_set():
        ret, frame = cap.read()
        if not ret:
            break

        frame  = cv2.flip(frame, 1)
        h, w   = frame.shape[:2]
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # Bottom bar
        ov = frame.copy()
        cv2.rectangle(ov, (0, h - 90), (w, h), (10, 15, 30), -1)
        frame = cv2.addWeighted(ov, 0.80, frame, 0.20, 0)

        # Top bar
        ov2 = frame.copy()
        cv2.rectangle(ov2, (0, 0), (w, 44), (10, 15, 30), -1)
        frame = cv2.addWeighted(ov2, 0.75, frame, 0.25, 0)
        cv2.putText(frame, "Inclusive Communication Platform  |  Q to quit",
                    (12, 28), FONT, 0.52, (148, 163, 184), 1)

        if result.multi_hand_landmarks:
            all_kp = []
            for hl in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hl, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(96, 165, 250),
                                           thickness=2, circle_radius=4),
                    mp_drawing.DrawingSpec(color=(45, 212, 191), thickness=2),
                )
                kp = np.array([[lm.x, lm.y, lm.z]
                               for lm in hl.landmark]).flatten()
                all_kp.extend(kp)

            if len(result.multi_hand_landmarks) == 1:
                all_kp.extend([0] * 63)

            arr     = np.array(all_kp[:126], dtype=np.float32).reshape(1, -1)
            pred    = model.predict(arr, verbose=0)
            idx     = int(np.argmax(pred))
            conf    = float(np.max(pred))
            gesture = labels.get(idx, "?")

            cv2.putText(frame, gesture, (20, h - 28), FONT, 2.2,
                        (96, 165, 250), 3)

            bx1, by1, bx2, by2 = 220, h - 58, w - 20, h - 40
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (30, 40, 60), -1)
            fill = int((bx2 - bx1) * conf)
            col  = ((45, 212, 191) if conf > 0.75
                    else (96, 165, 250) if conf > 0.5
                    else (167, 139, 250))
            cv2.rectangle(frame, (bx1, by1), (bx1 + fill, by2), col, -1)
            cv2.putText(frame, f"{conf * 100:.0f}%",
                        (bx2 + 4, by2), FONT, 0.55, (240, 249, 255), 1)
        else:
            cv2.putText(frame, "No hand detected", (20, h - 28),
                        FONT, 1.1, (167, 139, 250), 2)

        cv2.imshow("Sign Language Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


def launch_webcam():
    global _webcam_thread
    if not os.path.exists(MODEL_PATH):
        return "❌ Model not found. Train first."
    if not TF_OK:
        return "❌ TensorFlow not installed."
    if _webcam_thread and _webcam_thread.is_alive():
        return "⚠️ Webcam already running. Press Q in the window to stop."

    _webcam_thread = threading.Thread(target=_webcam_worker, daemon=True)
    _webcam_thread.start()
    return "✅ Webcam window launched! Press Q inside it to stop."


# ── /run/{action} ──────────────────────────────────────────────────────────────
@app.get("/run/{action}")
async def run_action(action: str):
    if action == "extract":
        return await sse_stream(extract_gen)

    elif action == "train":
        return await sse_stream(train_gen)

    elif action == "live":
        msg = launch_webcam()

        async def quick():
            yield f"data: {msg}\n\n"
            yield "data: __DONE__\n\n"

        return StreamingResponse(
            quick(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    return {"error": "unknown action"}


# ── Entry ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import webbrowser
    threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
