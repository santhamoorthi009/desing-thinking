import os, cv2, threading, time, json, sys
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow import keras
import webview

# ── Paths ──────────────────────────────────────────────────────
DATA_PATH     = r"D:\Expo Project\dataset"
LANDMARK_PATH = r"D:\Expo Project\landmark_data"
MODEL_PATH    = r"D:\Expo Project\sign_model.h5"

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


# ══════════════════════════════════════════════════════════════
# API — called from JavaScript via window.pywebview.api.*
# ══════════════════════════════════════════════════════════════
class API:

    def get_info(self):
        def count(p):
            if os.path.exists(p):
                c = [d for d in os.listdir(p) if os.path.isdir(os.path.join(p,d))]
                return f"{len(c)} classes"
            return "Not found"
        return json.dumps({
            "dataset":   count(DATA_PATH),
            "landmarks": count(LANDMARK_PATH),
            "model":     "Ready ✓" if os.path.exists(MODEL_PATH) else "Not trained"
        })

    def extract_landmarks(self):
        threading.Thread(target=self._extract, daemon=True).start()
        return "started"

    def _extract(self):
        os.makedirs(LANDMARK_PATH, exist_ok=True)
        hands  = mp_hands.Hands(static_image_mode=True, max_num_hands=2,
                                 min_detection_confidence=0.5)
        labels = sorted(os.listdir(DATA_PATH))
        total  = sum(len(os.listdir(os.path.join(DATA_PATH,l))) for l in labels)
        done   = 0

        for label in labels:
            cf = os.path.join(DATA_PATH, label)
            sf = os.path.join(LANDMARK_PATH, label)
            os.makedirs(sf, exist_ok=True)
            for idx, img_file in enumerate(os.listdir(cf)):
                img = cv2.imread(os.path.join(cf, img_file))
                if img is None: continue
                result = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if result.multi_hand_landmarks:
                    all_kp = []
                    for hl in result.multi_hand_landmarks:
                        all_kp.extend(np.array([[lm.x,lm.y,lm.z]
                                       for lm in hl.landmark]).flatten())
                    if len(result.multi_hand_landmarks)==1:
                        all_kp.extend([0]*(21*3))
                    kp = np.array(all_kp)
                else:
                    kp = np.zeros(126)
                np.save(os.path.join(sf, f"{idx}.npy"), kp)
                done += 1
                self._log(f"Extracting... {done}/{total}  [{label}]")
        hands.close()
        self._log("✅  Extraction complete!")
        self._eval("onDone('extract')")

    def train_model(self):
        threading.Thread(target=self._train, daemon=True).start()
        return "started"

    def _train(self):
        labels = sorted(os.listdir(LANDMARK_PATH))
        X, y = [], []
        for idx, label in enumerate(labels):
            folder = os.path.join(LANDMARK_PATH, label)
            for f in os.listdir(folder):
                X.append(np.load(os.path.join(folder, f)))
                y.append(idx)
        X, y = np.array(X), np.array(y)
        self._log(f"Loaded {len(X)} samples  •  {len(labels)} classes.")

        model = keras.Sequential([
            keras.layers.Input(shape=(126,)),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(64,  activation="relu"),
            keras.layers.Dense(len(labels), activation="softmax")
        ])
        model.compile(optimizer="adam",
                      loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])

        class CB(keras.callbacks.Callback):
            def on_epoch_end(cb_self, epoch, logs=None):
                a  = logs.get("accuracy",0)*100
                va = logs.get("val_accuracy",0)*100
                self._log(f"Epoch {epoch+1:02d}/30 — acc:{a:.1f}%  val:{va:.1f}%")

        model.fit(X, y, epochs=30, batch_size=32,
                  validation_split=0.2, callbacks=[CB()], verbose=0)
        model.save(MODEL_PATH)
        self._log("✅  Model saved!")
        self._eval("onDone('train')")

    def live_recognition(self):
        # Run webcam on main-compatible thread
        threading.Thread(target=self._webcam, daemon=True).start()
        return "started"

    def _webcam(self):
        if not os.path.exists(MODEL_PATH):
            self._log("❌  Model not found. Train first!")
            return

        model  = keras.models.load_model(MODEL_PATH)
        labels = {i:l for i,l in enumerate(sorted(os.listdir(LANDMARK_PATH)))}
        hands  = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                                 min_detection_confidence=0.5)
        cap    = cv2.VideoCapture(0)
        FONT   = cv2.FONT_HERSHEY_SIMPLEX

        self._log("Webcam opened. Press Q to stop.")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            frame  = cv2.flip(frame,1)
            h, w   = frame.shape[:2]
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            ov = frame.copy()
            cv2.rectangle(ov,(0,h-90),(w,h),(10,15,30),-1)
            frame = cv2.addWeighted(ov,0.80,frame,0.20,0)
            ov2 = frame.copy()
            cv2.rectangle(ov2,(0,0),(w,44),(10,15,30),-1)
            frame = cv2.addWeighted(ov2,0.75,frame,0.25,0)
            cv2.putText(frame,"Inclusive Communication Platform  |  Q to quit",
                        (12,28),FONT,0.52,(148,163,184),1)

            if result.multi_hand_landmarks:
                all_kp=[]
                for hl in result.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame,hl,mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(96,165,250),thickness=2,circle_radius=4),
                        mp_drawing.DrawingSpec(color=(45,212,191),thickness=2))
                    all_kp.extend(np.array([[lm.x,lm.y,lm.z]
                                   for lm in hl.landmark]).flatten())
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
        self._log("Webcam closed.")
        self._eval("onDone('live')")

    # ── Helpers ────────────────────────────────────────────────
    def _log(self, msg):
        safe = msg.replace("'", "\\'").replace("\n","")
        self._eval(f"appendLog('{safe}')")

    def _eval(self, js):
        try:
            webview.windows[0].evaluate_js(js)
        except:
            pass


# ══════════════════════════════════════════════════════════════
# HTML UI
# ══════════════════════════════════════════════════════════════
HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8"/>
<title>Inclusive Communication Platform</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --glass:rgba(255,255,255,0.18);
  --border:rgba(255,255,255,0.35);
  --blue:#60a5fa;--teal:#2dd4bf;--purple:#c084fc;
  --text:#1e1b4b;--sub:rgba(30,27,75,0.55);
}
body{
  font-family:'Inter',sans-serif;
  min-height:100vh;display:flex;
  align-items:center;justify-content:center;
  overflow:hidden;background:#c7b8f5;
}
.bg{position:fixed;inset:0;z-index:0;
  background:linear-gradient(135deg,#a78bfa 0%,#818cf8 25%,#c084fc 50%,#f9a8d4 75%,#60a5fa 100%)}
.blob{position:fixed;border-radius:50%;z-index:1;animation:float 8s ease-in-out infinite}
.b1{width:420px;height:420px;background:radial-gradient(circle,rgba(147,197,253,.85),rgba(165,180,252,.6));top:-80px;left:-80px}
.b2{width:380px;height:380px;background:radial-gradient(circle,rgba(249,168,212,.8),rgba(196,132,252,.55));bottom:-60px;right:-60px;animation-delay:-3s}
.b3{width:280px;height:280px;background:radial-gradient(circle,rgba(110,231,183,.7),rgba(96,165,250,.5));top:50%;left:60%;animation-delay:-5s}
@keyframes float{0%,100%{transform:translateY(0) scale(1)}50%{transform:translateY(-24px) scale(1.04)}}
.wrap{position:relative;z-index:10;width:660px;padding:32px;
  background:var(--glass);backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);
  border:1.5px solid var(--border);border-radius:28px;
  box-shadow:0 8px 32px rgba(120,100,255,.15),inset 0 1px 0 rgba(255,255,255,.6)}
.hdr{display:flex;align-items:center;gap:14px;margin-bottom:24px}
.badge{width:56px;height:56px;border-radius:16px;background:rgba(255,255,255,.45);
  border:1.5px solid rgba(255,255,255,.6);display:flex;align-items:center;
  justify-content:center;font-size:26px;
  box-shadow:0 4px 16px rgba(120,100,255,.2),inset 0 1px 0 rgba(255,255,255,.8);flex-shrink:0}
.hdr h1{font-size:19px;font-weight:700;color:var(--text);letter-spacing:-.3px}
.hdr p{font-size:11px;color:var(--sub);margin-top:2px}
.pill{margin-left:auto;display:flex;align-items:center;gap:6px;padding:6px 14px;
  background:rgba(255,255,255,.35);border:1px solid rgba(255,255,255,.5);
  border-radius:50px;font-size:12px;font-weight:600;color:var(--text);backdrop-filter:blur(8px)}
.dot{width:8px;height:8px;border-radius:50%;background:#34d399;
  box-shadow:0 0 6px #34d399;animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.6;transform:scale(.85)}}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:20px}
.card{background:rgba(255,255,255,.25);border:1px solid rgba(255,255,255,.45);
  border-radius:16px;padding:14px;text-align:center;backdrop-filter:blur(10px);
  box-shadow:0 2px 12px rgba(120,100,255,.08),inset 0 1px 0 rgba(255,255,255,.7);
  transition:transform .2s,box-shadow .2s}
.card:hover{transform:translateY(-3px);box-shadow:0 8px 24px rgba(120,100,255,.15),inset 0 1px 0 rgba(255,255,255,.7)}
.card .ic{font-size:20px;margin-bottom:5px}
.card .val{font-size:14px;font-weight:700;color:var(--text)}
.card .lbl{font-size:10px;font-weight:500;color:var(--sub);text-transform:uppercase;letter-spacing:.5px;margin-top:2px}
.blue{color:#2563eb!important}.teal{color:#0d9488!important}.purple{color:#7c3aed!important}
.slbl{font-size:10px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;color:var(--sub);margin-bottom:8px}
.steps{display:flex;flex-direction:column;gap:8px;margin-bottom:18px}
.step{display:flex;align-items:center;background:rgba(255,255,255,.22);
  border:1px solid rgba(255,255,255,.40);border-radius:14px;padding:12px 16px;
  backdrop-filter:blur(10px);box-shadow:0 2px 12px rgba(120,100,255,.06),inset 0 1px 0 rgba(255,255,255,.65);
  transition:transform .2s,box-shadow .2s}
.step:hover{transform:translateY(-2px);box-shadow:0 6px 20px rgba(120,100,255,.12),inset 0 1px 0 rgba(255,255,255,.65)}
.snum{font-size:24px;font-weight:800;width:46px;flex-shrink:0;letter-spacing:-1px}
.sdiv{width:1px;height:36px;background:rgba(255,255,255,.5);margin:0 14px;flex-shrink:0}
.stxt{flex:1}
.stxt h3{font-size:13px;font-weight:600;color:var(--text)}
.stxt p{font-size:11px;color:var(--sub);margin-top:1px}
.pbwrap{display:none;height:3px;background:rgba(255,255,255,.3);border-radius:3px;overflow:hidden;margin-top:6px}
.pbwrap.on{display:block}
.pb{height:100%;width:0%;background:linear-gradient(90deg,#60a5fa,#c084fc);border-radius:3px;
  transition:width .4s;animation:shimmer 1.5s infinite}
@keyframes shimmer{0%,100%{filter:brightness(1)}50%{filter:brightness(1.3)}}
.rbtn{padding:8px 18px;border-radius:50px;border:1.5px solid;background:rgba(255,255,255,.3);
  font-size:12px;font-weight:700;cursor:pointer;backdrop-filter:blur(8px);
  transition:all .2s;box-shadow:inset 0 1px 0 rgba(255,255,255,.7)}
.rbtn:hover{background:rgba(255,255,255,.55);transform:scale(1.04)}
.rbtn:active{transform:scale(.97)}
.rbtn.b{color:#2563eb;border-color:#93c5fd}
.rbtn.t{color:#0f766e;border-color:#5eead4}
.rbtn.p{color:#7c3aed;border-color:#c4b5fd}
.rbtn:disabled{opacity:.45;cursor:not-allowed;transform:none}
.cwrap{background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.35);
  border-radius:14px;overflow:hidden;backdrop-filter:blur(10px);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.55);margin-bottom:18px}
.chdr{display:flex;align-items:center;justify-content:space-between;
  padding:8px 14px;border-bottom:1px solid rgba(255,255,255,.3)}
.chdr span{font-size:10px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;color:var(--sub)}
.clr{font-size:11px;color:var(--sub);background:rgba(255,255,255,.3);
  border:1px solid rgba(255,255,255,.4);border-radius:5px;
  padding:2px 8px;cursor:pointer;transition:background .2s}
.clr:hover{background:rgba(255,255,255,.5)}
#con{height:120px;overflow-y:auto;padding:10px 14px;
  font-family:'Courier New',monospace;font-size:11px;
  color:#312e81;line-height:1.7;background:transparent}
#con::-webkit-scrollbar{width:3px}
#con::-webkit-scrollbar-thumb{background:rgba(120,100,255,.3);border-radius:3px}
.ts{color:rgba(120,100,255,.45);margin-right:5px}
.ok{color:#059669;font-weight:600}
.er{color:#dc2626;font-weight:600}
.foot{text-align:center;font-size:10px;color:var(--sub)}
</style>
</head>
<body>
<div class="bg"></div>
<div class="blob b1"></div>
<div class="blob b2"></div>
<div class="blob b3"></div>
<div class="wrap">
  <div class="hdr">
    <div class="badge">🤟</div>
    <div>
      <h1>Inclusive Communication</h1>
      <p>Sign Language Recognition Platform</p>
    </div>
    <div class="pill">
      <div class="dot" id="dot"></div>
      <span id="stxt">Ready</span>
    </div>
  </div>

  <div class="cards">
    <div class="card"><div class="ic">📁</div><div class="val blue" id="ds">—</div><div class="lbl">Dataset</div></div>
    <div class="card"><div class="ic">🗂</div><div class="val teal" id="lm">—</div><div class="lbl">Landmarks</div></div>
    <div class="card"><div class="ic">🧠</div><div class="val purple" id="md">—</div><div class="lbl">Model</div></div>
  </div>

  <div class="slbl">Pipeline</div>
  <div class="steps">
    <div class="step">
      <div class="snum" style="color:#2563eb">01</div>
      <div class="sdiv"></div>
      <div class="stxt">
        <h3>Extract Landmarks</h3>
        <p>Process dataset images → save hand keypoints</p>
        <div class="pbwrap" id="pb1"><div class="pb" id="b1"></div></div>
      </div>
      <button class="rbtn b" id="btn1" onclick="doExtract()">Run →</button>
    </div>
    <div class="step">
      <div class="snum" style="color:#0d9488">02</div>
      <div class="sdiv"></div>
      <div class="stxt">
        <h3>Train Model</h3>
        <p>Train neural network on extracted landmark data</p>
        <div class="pbwrap" id="pb2"><div class="pb" id="b2"></div></div>
      </div>
      <button class="rbtn t" id="btn2" onclick="doTrain()">Run →</button>
    </div>
    <div class="step">
      <div class="snum" style="color:#7c3aed">03</div>
      <div class="sdiv"></div>
      <div class="stxt">
        <h3>Live Recognition</h3>
        <p>Real-time webcam gesture detection</p>
      </div>
      <button class="rbtn p" id="btn3" onclick="doLive()">Run →</button>
    </div>
  </div>

  <div class="cwrap">
    <div class="chdr">
      <span>Console</span>
      <button class="clr" onclick="document.getElementById('con').innerHTML=''">Clear</button>
    </div>
    <div id="con"></div>
  </div>

  <div class="foot">Sathyabama Institute of Science and Technology &nbsp;•&nbsp; CSE &nbsp;•&nbsp; 2026</div>
</div>

<script>
function ts(){return new Date().toLocaleTimeString()}

function appendLog(msg){
  const c=document.getElementById('con');
  const cls=msg.includes('✅')?'ok':msg.includes('❌')?'er':'';
  c.innerHTML+=`<div><span class='ts'>[${ts()}]</span><span class='${cls}'>${msg}</span></div>`;
  c.scrollTop=c.scrollHeight;
}

function setStatus(t,color){
  document.getElementById('stxt').textContent=t;
  document.getElementById('dot').style.background=color;
  document.getElementById('dot').style.boxShadow=`0 0 6px ${color}`;
}

function animBar(id){
  const b=document.getElementById(id); let w=0;
  const iv=setInterval(()=>{
    if(w>=88){clearInterval(iv);return}
    w+=Math.random()*4; b.style.width=Math.min(w,88)+'%';
  },400);
  return iv;
}

function onDone(action){
  document.getElementById('btn1').disabled=false;
  document.getElementById('btn2').disabled=false;
  document.getElementById('btn3').disabled=false;
  document.getElementById('pb1').classList.remove('on');
  document.getElementById('pb2').classList.remove('on');
  setStatus('Ready','#34d399');
  loadInfo();
}

async function loadInfo(){
  try{
    const r=await pywebview.api.get_info();
    const d=JSON.parse(r);
    document.getElementById('ds').textContent=d.dataset;
    document.getElementById('lm').textContent=d.landmarks;
    document.getElementById('md').textContent=d.model;
  }catch(e){}
}

async function doExtract(){
  document.getElementById('btn1').disabled=true;
  document.getElementById('pb1').classList.add('on');
  setStatus('Extracting…','#60a5fa');
  appendLog('Starting landmark extraction…');
  animBar('b1');
  await pywebview.api.extract_landmarks();
}

async function doTrain(){
  document.getElementById('btn2').disabled=true;
  document.getElementById('pb2').classList.add('on');
  setStatus('Training…','#2dd4bf');
  appendLog('Starting model training…');
  animBar('b2');
  await pywebview.api.train_model();
}

async function doLive(){
  document.getElementById('btn3').disabled=true;
  setStatus('Live Mode','#c084fc');
  appendLog('Launching webcam…');
  await pywebview.api.live_recognition();
}

// Load info on start
window.addEventListener('pywebviewready', ()=>{
  appendLog('System ready 🚀');
  loadInfo();
});
</script>
</body>
</html>
"""


# ══════════════════════════════════════════════════════════════
# ENTRY
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    api = API()
    webview.create_window(
        "Inclusive Communication Platform",
        html=HTML,
        js_api=api,
        width=720,
        height=820,
        resizable=False
    )
    webview.start(gui="edgechromium")   # Uses Edge on Windows — real blur/glass support
