"""
ANN Predictor - Flask app for Render
------------------------------------
Loads a Keras Sequential model saved inside `ann.pkl` (10 inputs -> 8 -> 15 -> 20 -> 1)
and serves a single-page, animated UI plus a JSON API.

The weights are read straight out of the pickle (without executing it) and the
forward pass is done with NumPy, so TensorFlow is NOT needed on the server.

Render settings:
    Build command : pip install -r requirements.txt
    Start command : gunicorn app:app
"""
import io
import json
import os
import pickletools
import zipfile

import h5py
import numpy as np
from flask import Flask, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "ann.pkl")

# ---------------------------------------------------------------------------
# Input columns (same order as training: X = df[[...]]).
# "select" fields are categorical columns; each option maps a readable label to
# the numeric code the model was trained on. EDIT the codes if your encoding
# differs (e.g. if you used a manual map instead of LabelEncoder).
# ---------------------------------------------------------------------------
FEATURES = [
    {"name": "Income", "type": "number", "default": 45.0, "min": 0, "step": "any", "hint": "in $1000s"},
    {"name": "Limit", "type": "number", "default": 4700, "min": 0, "step": "any", "hint": "credit limit"},
    {"name": "Rating", "type": "number", "default": 350, "min": 0, "step": "any", "hint": "credit rating"},
    {"name": "Cards", "type": "number", "default": 3, "min": 0, "step": 1, "hint": "number of cards"},
    {"name": "Age", "type": "number", "default": 55, "min": 0, "step": 1, "hint": "years"},
    {"name": "Education", "type": "number", "default": 13, "min": 0, "step": 1, "hint": "years of education"},
    {"name": "Gender", "type": "select", "default": 1,
     "options": [{"label": "Male", "value": 0}, {"label": "Female", "value": 1}]},
    {"name": "Student", "type": "select", "default": 0,
     "options": [{"label": "No", "value": 0}, {"label": "Yes", "value": 1}]},
    {"name": "Married", "type": "select", "default": 1,
     "options": [{"label": "No", "value": 0}, {"label": "Yes", "value": 1}]},
    {"name": "Ethnicity", "type": "select", "default": 2,
     "options": [{"label": "African American", "value": 0},
                 {"label": "Asian", "value": 1},
                 {"label": "Caucasian", "value": 2}]},
]
OUTPUT_LABEL = "Predicted Balance"

# If you trained with a scaler (e.g. StandardScaler), set these so inputs are
# scaled the same way as in training. Leave as None if you did not scale.
SCALER_MEAN = None   # e.g. [0.1, 2.3, ...] (10 values)
SCALER_SCALE = None  # e.g. [1.0, 0.5, ...] (10 values)


# ---------------------------------------------------------------------------
# Model loading (NumPy forward pass)
# ---------------------------------------------------------------------------
class NumpyANN:
    def __init__(self, layers):
        self.layers = layers  # list of (W, b, activation)
        self.n_inputs = layers[0][0].shape[0]

    @staticmethod
    def _act(name, x):
        if name == "relu":
            return np.maximum(x, 0)
        if name == "sigmoid":
            return 1.0 / (1.0 + np.exp(-x))
        if name == "tanh":
            return np.tanh(x)
        return x  # linear

    def predict(self, x):
        a = np.asarray(x, dtype=np.float32).reshape(1, -1)
        for W, b, act in self.layers:
            a = self._act(act, a @ W + b)
        return a


def _extract_keras_archive(pkl_path):
    """Pull the embedded .keras zip bytes out of the pickle without unpickling."""
    with open(pkl_path, "rb") as f:
        data = f.read()
    best = None
    for _op, arg, _pos in pickletools.genops(data):
        if isinstance(arg, (bytes, bytearray)) and bytes(arg[:2]) == b"PK":
            if best is None or len(arg) > len(best):
                best = bytes(arg)
    if best is None:
        raise RuntimeError("No embedded Keras archive found in ann.pkl")
    return best


def load_model(pkl_path=MODEL_PATH):
    archive = zipfile.ZipFile(io.BytesIO(_extract_keras_archive(pkl_path)))
    config = json.loads(archive.read("config.json"))
    dense_cfgs = [
        l["config"] for l in config["config"]["layers"] if l["class_name"] == "Dense"
    ]
    h5 = h5py.File(io.BytesIO(archive.read("model.weights.h5")), "r")
    layers = []
    for cfg in dense_cfgs:
        grp = h5["layers"][cfg["name"]]["vars"]
        W = np.array(grp["0"], dtype=np.float32)
        b = np.array(grp["1"], dtype=np.float32) if cfg.get("use_bias", True) else 0.0
        layers.append((W, b, cfg.get("activation", "linear")))
    return NumpyANN(layers)


MODEL = load_model()
if len(FEATURES) != MODEL.n_inputs:
    raise RuntimeError(
        f"FEATURES has {len(FEATURES)} items but the model expects {MODEL.n_inputs}"
    )
ARCH = [MODEL.n_inputs] + [w.shape[1] for w, _, _ in MODEL.layers]

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    values = payload.get("values")
    if not isinstance(values, list) or len(values) != MODEL.n_inputs:
        return jsonify(error=f"Please provide exactly {MODEL.n_inputs} numeric values."), 400
    try:
        x = np.array([float(v) for v in values], dtype=np.float32)
    except (TypeError, ValueError):
        return jsonify(error="All inputs must be valid numbers."), 400
    if not np.all(np.isfinite(x)):
        return jsonify(error="Inputs must be finite numbers."), 400

    if SCALER_MEAN is not None and SCALER_SCALE is not None:
        x = (x - np.array(SCALER_MEAN, dtype=np.float32)) / np.array(SCALER_SCALE, dtype=np.float32)

    y = MODEL.predict(x)
    return jsonify(prediction=float(y[0][0]))


# ---------------------------------------------------------------------------
# Front-end (single page, all inline)
# ---------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Credit Balance Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#0b1020; --bg2:#121a33; --card:rgba(255,255,255,.06); --border:rgba(255,255,255,.12);
  --text:#e8ecf8; --muted:#9aa6c7; --primary:#6366f1; --accent:#22d3ee; --good:#34d399; --bad:#f87171;
}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{
  font-family:'Inter',system-ui,sans-serif;color:var(--text);min-height:100vh;
  background:linear-gradient(-45deg,#0b1020,#14193a,#0f2347,#0b1020);
  background-size:400% 400%;animation:bgShift 18s ease infinite;overflow-x:hidden;
}
@keyframes bgShift{0%{background-position:0 50%}50%{background-position:100% 50%}100%{background-position:0 50%}}
.orb{position:fixed;border-radius:50%;filter:blur(80px);opacity:.35;z-index:0;animation:float 14s ease-in-out infinite}
.orb.o1{width:380px;height:380px;background:var(--primary);top:-100px;left:-100px}
.orb.o2{width:320px;height:320px;background:var(--accent);bottom:-80px;right:-60px;animation-delay:-5s}
.orb.o3{width:220px;height:220px;background:#a855f7;top:45%;left:60%;animation-delay:-9s;opacity:.22}
@keyframes float{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(40px,-50px) scale(1.12)}}
.wrap{position:relative;z-index:1;max-width:1100px;margin:0 auto;padding:48px 20px 60px}
header{text-align:center;margin-bottom:36px;animation:fadeDown .9s ease both}
.badge{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border:1px solid var(--border);
  border-radius:999px;background:var(--card);font-size:.8rem;color:var(--muted);backdrop-filter:blur(8px)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--good);box-shadow:0 0 0 0 rgba(52,211,153,.7);animation:ping 1.8s infinite}
@keyframes ping{70%{box-shadow:0 0 0 10px rgba(52,211,153,0)}100%{box-shadow:0 0 0 0 rgba(52,211,153,0)}}
h1{font-family:'Space Grotesk',sans-serif;font-size:clamp(2rem,5vw,3.4rem);margin:18px 0 10px;line-height:1.1;
  background:linear-gradient(90deg,#fff,var(--accent),var(--primary),#fff);background-size:250% auto;
  -webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 6s linear infinite}
@keyframes shine{to{background-position:250% center}}
header p{color:var(--muted);max-width:560px;margin:0 auto;line-height:1.6}
.grid{display:grid;grid-template-columns:1.35fr 1fr;gap:24px}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--border);border-radius:20px;padding:26px;
  backdrop-filter:blur(14px);box-shadow:0 20px 50px rgba(0,0,0,.35);animation:fadeUp .8s ease both;transition:transform .3s,border-color .3s}
.card:hover{border-color:rgba(99,102,241,.5)}
.card.right{animation-delay:.15s}
@keyframes fadeUp{from{opacity:0;transform:translateY(28px)}to{opacity:1;transform:none}}
@keyframes fadeDown{from{opacity:0;transform:translateY(-24px)}to{opacity:1;transform:none}}
.card h2{font-family:'Space Grotesk',sans-serif;font-size:1.15rem;margin-bottom:18px;display:flex;align-items:center;gap:10px}
.card h2 i{width:6px;height:20px;border-radius:4px;background:linear-gradient(var(--accent),var(--primary))}
.fields{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}
@media(max-width:520px){.fields{grid-template-columns:1fr}}
.field{opacity:0;animation:fadeUp .6s ease forwards}
.field label{display:block;font-size:.78rem;font-weight:500;color:var(--muted);margin-bottom:6px;letter-spacing:.3px}
.field input{width:100%;padding:12px 14px;border-radius:12px;border:1px solid var(--border);background:rgba(8,12,28,.6);
  color:var(--text);font-size:.95rem;outline:none;transition:border-color .25s,box-shadow .25s,transform .25s}
.field input:focus{border-color:var(--accent);box-shadow:0 0 0 4px rgba(34,211,238,.15);transform:translateY(-1px)}
.field select{width:100%;padding:12px 14px;border-radius:12px;border:1px solid var(--border);background:rgba(8,12,28,.6);color:var(--text);font-size:.95rem;outline:none;transition:border-color .25s,box-shadow .25s;appearance:none;cursor:pointer;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8' fill='none' stroke='%239aa6c7' stroke-width='2'%3E%3Cpath d='M1 1l5 5 5-5'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 14px center}
.field select:focus{border-color:var(--accent);box-shadow:0 0 0 4px rgba(34,211,238,.15)}
.field select option{background:#121a33;color:var(--text)}
.field .hint{font-weight:400;opacity:.7}
.field input.err{border-color:var(--bad);animation:shake .35s}
@keyframes shake{25%{transform:translateX(-5px)}75%{transform:translateX(5px)}}
.row{display:flex;gap:12px;margin-top:22px;flex-wrap:wrap}
button{font-family:inherit;cursor:pointer;border:none;border-radius:12px;font-weight:600;font-size:.95rem;position:relative;overflow:hidden;transition:transform .2s,box-shadow .3s,opacity .2s}
.btn-primary{flex:1;min-width:160px;padding:14px 22px;color:#fff;background:linear-gradient(135deg,var(--primary),#4f46e5 50%,#0ea5e9);
  background-size:200% 200%;box-shadow:0 10px 25px rgba(99,102,241,.4)}
.btn-primary:hover{transform:translateY(-2px);background-position:100% 0;box-shadow:0 14px 32px rgba(99,102,241,.55)}
.btn-primary:active{transform:scale(.98)}
.btn-primary:disabled{opacity:.7;cursor:wait}
.btn-ghost{padding:14px 20px;color:var(--text);background:transparent;border:1px solid var(--border)}
.btn-ghost:hover{background:rgba(255,255,255,.08);transform:translateY(-2px)}
.spinner{display:none;width:16px;height:16px;border:2px solid rgba(255,255,255,.4);border-top-color:#fff;border-radius:50%;
  animation:spin .7s linear infinite;margin-right:8px;vertical-align:-3px}
.loading .spinner{display:inline-block}
@keyframes spin{to{transform:rotate(360deg)}}
.ripple{position:absolute;border-radius:50%;background:rgba(255,255,255,.45);transform:scale(0);animation:rip .6s linear;pointer-events:none}
@keyframes rip{to{transform:scale(4);opacity:0}}
.paste{margin-top:16px;font-size:.8rem;color:var(--muted)}
.paste input{width:100%;margin-top:6px;padding:10px 12px;border-radius:10px;border:1px dashed var(--border);background:transparent;color:var(--text);outline:none}
.paste input:focus{border-color:var(--accent)}
.result{margin-top:4px;text-align:center;padding:26px 10px;border-radius:16px;background:linear-gradient(160deg,rgba(99,102,241,.18),rgba(34,211,238,.1));
  border:1px solid var(--border);position:relative;overflow:hidden}
.result small{color:var(--muted);letter-spacing:1.5px;text-transform:uppercase;font-size:.7rem}
.value{font-family:'Space Grotesk',sans-serif;font-size:clamp(2.2rem,6vw,3.2rem);font-weight:700;margin:8px 0;
  background:linear-gradient(90deg,var(--accent),#fff);-webkit-background-clip:text;background-clip:text;color:transparent}
.result.pop{animation:pop .6s cubic-bezier(.2,1.4,.4,1)}
@keyframes pop{0%{transform:scale(.9);opacity:.4}100%{transform:scale(1);opacity:1}}
.result::after{content:"";position:absolute;inset:0;background:linear-gradient(110deg,transparent 30%,rgba(255,255,255,.12) 50%,transparent 70%);
  transform:translateX(-100%)}
.result.pop::after{animation:sweep 1.1s ease .1s}
@keyframes sweep{to{transform:translateX(100%)}}
.msg{min-height:20px;margin-top:10px;font-size:.85rem;text-align:center;color:var(--bad)}
.net{margin-top:22px}
.net svg{width:100%;height:auto;display:block}
.node{fill:#1e2748;stroke:var(--primary);stroke-width:1.5;transition:fill .3s}
.edge{stroke:rgba(154,166,199,.18);stroke-width:1}
.net.active .node{animation:glow 1.2s ease-in-out infinite;animation-delay:calc(var(--l)*.18s)}
.net.active .edge{stroke:rgba(34,211,238,.35)}
@keyframes glow{0%,100%{fill:#1e2748;stroke:var(--primary)}50%{fill:var(--accent);stroke:var(--accent)}}
.meta{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:16px}
.meta div{background:rgba(255,255,255,.04);border:1px solid var(--border);border-radius:12px;padding:10px;text-align:center}
.meta b{display:block;font-family:'Space Grotesk',sans-serif;font-size:1.05rem;color:var(--accent)}
.meta span{font-size:.7rem;color:var(--muted)}
footer{text-align:center;margin-top:34px;font-size:.8rem;color:var(--muted)}
</style>
</head>
<body>
<div class="orb o1"></div><div class="orb o2"></div><div class="orb o3"></div>
<div class="wrap">
  <header>
    <span class="badge"><span class="dot"></span> Model online &middot; Neural Network</span>
    <h1>Credit Balance Predictor</h1>
    <p>Enter the customer details and the trained neural network will estimate their credit card balance instantly.</p>
  </header>

  <div class="grid">
    <section class="card">
      <h2><i></i>Input Features</h2>
      <div class="fields" id="fields"></div>
      <div class="paste">Or paste all values (select fields use numeric codes), comma separated:
        <input id="bulk" placeholder="e.g. 45, 4700, 350, 3, 55, 13, 1, 0, 1, 2">
      </div>
      <div class="row">
        <button class="btn-primary" id="go"><span class="spinner"></span><span id="goText">Predict</span></button>
        <button class="btn-ghost" id="reset">Reset</button>
      </div>
      <div class="msg" id="msg"></div>
    </section>

    <section class="card right">
      <h2><i></i>Prediction</h2>
      <div class="result" id="result">
        <small>__OUTPUT_LABEL__</small>
        <div class="value" id="val">&mdash;</div>
        <small>Awaiting input</small>
      </div>
      <div class="net" id="net"></div>
      <div class="meta">
        <div><b id="mIn"></b><span>Inputs</span></div>
        <div><b id="mLay"></b><span>Layers</span></div>
        <div><b id="mNeu"></b><span>Neurons</span></div>
      </div>
    </section>
  </div>
  <footer>Powered by Flask &amp; a Keras ANN &middot; Deployed on Render</footer>
</div>

<script>
const FEATURES = __FEATURES__;
const ARCH = __ARCH__;
const fields = document.getElementById('fields');
const $ = id => document.getElementById(id);

FEATURES.forEach((f,i)=>{
  const d = document.createElement('div');
  d.className='field'; d.style.animationDelay=(0.25+i*0.05)+'s';
  const hint = f.hint ? ` <span class="hint">(${f.hint})</span>` : '';
  const ctl = f.type === 'select'
    ? `<select id="f${i}">${f.options.map(o=>`<option value="${o.value}"${o.value===f.default?' selected':''}>${o.label}</option>`).join('')}</select>`
    : `<input type="number" step="${f.step||'any'}" ${f.min!==undefined?`min="${f.min}"`:''} id="f${i}" value="${f.default}">`;
  d.innerHTML = `<label for="f${i}">${f.name}${hint}</label>${ctl}`;
  fields.appendChild(d);
});
const inputs = () => FEATURES.map((_,i)=>$('f'+i));

// Network diagram
(function(){
  const W=420,H=200,pad=30, cols=ARCH.length, gap=(W-pad*2)/(cols-1);
  const pos = ARCH.map((n,c)=>{
    const shown=Math.min(n,8), step=(H-30)/Math.max(shown,1);
    return Array.from({length:shown},(_,r)=>[pad+c*gap, H/2-((shown-1)*step)/2+r*step]);
  });
  let s=`<svg viewBox="0 0 ${W} ${H}">`;
  for(let c=0;c<cols-1;c++) pos[c].forEach(a=>pos[c+1].forEach(b=>{s+=`<line class="edge" x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}"/>`}));
  pos.forEach((col,c)=>col.forEach(p=>{s+=`<circle class="node" style="--l:${c}" cx="${p[0]}" cy="${p[1]}" r="6"/>`}));
  $('net').innerHTML = s+'</svg>';
  $('mIn').textContent = ARCH[0];
  $('mLay').textContent = ARCH.length-1;
  $('mNeu').textContent = ARCH.slice(1).reduce((a,b)=>a+b,0);
})();

// Ripple effect
document.querySelectorAll('button').forEach(b=>b.addEventListener('click',e=>{
  const r=b.getBoundingClientRect(), s=Math.max(r.width,r.height), el=document.createElement('span');
  el.className='ripple'; el.style.cssText=`width:${s}px;height:${s}px;left:${e.clientX-r.left-s/2}px;top:${e.clientY-r.top-s/2}px`;
  b.appendChild(el); setTimeout(()=>el.remove(),600);
}));

// Bulk paste
$('bulk').addEventListener('input',e=>{
  const parts=e.target.value.split(/[,\s]+/).filter(Boolean);
  inputs().forEach((inp,i)=>{ if(parts[i]!==undefined) inp.value=parts[i]; });
});

function countUp(el,to){
  const start=performance.now(), dur=900;
  (function tick(t){
    const p=Math.min((t-start)/dur,1), e=1-Math.pow(1-p,3);
    el.textContent='$'+(to*e).toFixed(2);
    if(p<1) requestAnimationFrame(tick); else el.textContent='$'+to.toFixed(2);
  })(start);
}

async function predict(){
  const msg=$('msg'); msg.textContent='';
  const vals=inputs().map(i=>i.value.trim());
  let bad=false;
  inputs().forEach((i,k)=>{ i.classList.remove('err'); if(vals[k]===''||isNaN(Number(vals[k]))){i.classList.add('err');bad=true;} });
  if(bad){ msg.textContent='Please fill every field with a valid number.'; return; }

  const btn=$('go'); btn.classList.add('loading'); btn.disabled=true; $('goText').textContent='Predicting...';
  $('net').classList.add('active');
  try{
    const [res]=await Promise.all([
      fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({values:vals.map(Number)})}),
      new Promise(r=>setTimeout(r,900))
    ]);
    const data=await res.json();
    if(!res.ok) throw new Error(data.error||'Prediction failed');
    const box=$('result'); box.classList.remove('pop'); void box.offsetWidth; box.classList.add('pop');
    box.querySelector('small:last-child').textContent='Prediction complete';
    countUp($('val'),data.prediction);
  }catch(err){ msg.textContent=err.message; }
  finally{
    btn.classList.remove('loading'); btn.disabled=false; $('goText').textContent='Predict';
    setTimeout(()=>$('net').classList.remove('active'),600);
  }
}
$('go').addEventListener('click',predict);
document.addEventListener('keydown',e=>{ if(e.key==='Enter') predict(); });
$('reset').addEventListener('click',()=>{
  inputs().forEach((i,k)=>{i.value=FEATURES[k].default;i.classList.remove('err')});
  $('bulk').value=''; $('val').textContent='\u2014'; $('msg').textContent='';
  $('result').querySelector('small:last-child').textContent='Awaiting input';
});
</script>
</body>
</html>
"""


@app.get("/")
def index():
    html = (
        PAGE.replace("__FEATURES__", json.dumps(FEATURES))
        .replace("__ARCH__", json.dumps(ARCH))
        .replace("__OUTPUT_LABEL__", OUTPUT_LABEL)
    )
    return html


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
