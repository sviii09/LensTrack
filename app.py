"""Local browser interface for the cataract progression research prototype."""
from __future__ import annotations

import json
import math
import threading
from datetime import date
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image, UnidentifiedImageError

from train_model import MODEL_PATH, extract_features

ROOT = Path(__file__).resolve().parent
HISTORY_PATH = ROOT / "data" / "visits.json"
MODEL = json.loads(MODEL_PATH.read_text(encoding="utf-8")) if MODEL_PATH.exists() else None
WRITE_LOCK = threading.Lock()
MAX_UPLOAD = 12 * 1024 * 1024

PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LensTrack | Cataract research</title><style>
:root{--ink:#172721;--muted:#708078;--paper:#f5f5ef;--card:#fffefa;--line:#e4e8dd;--green:#285c48;--lime:#cde48b;--amber:#eab46a;--rose:#d78a79;--shadow:0 16px 40px #263d2710}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}header{height:72px;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;padding:0 max(24px,calc((100vw - 1160px)/2));background:#f9f9f4} .brand{display:flex;align-items:center;gap:11px;font-weight:720;letter-spacing:-.03em}.logo{width:34px;height:34px;border-radius:12px;background:var(--green);color:white;display:grid;place-items:center;font-size:19px}.tag{font-size:12px;padding:6px 10px;border:1px solid #dfe4d7;border-radius:999px;color:var(--muted);background:white}.wrap{max-width:1160px;margin:auto;padding:42px 24px 64px}.eyebrow{font-size:11px;text-transform:uppercase;letter-spacing:.16em;color:var(--green);font-weight:750}.hero{display:grid;grid-template-columns:1.2fr .8fr;gap:40px;align-items:end;margin-bottom:30px}.hero h1{font-size:clamp(36px,5vw,58px);line-height:1.02;letter-spacing:-.055em;margin:12px 0}.hero p{max-width:650px;color:#627068;margin:0}.hero-note{background:#e9efdd;padding:18px 20px;border-radius:16px;color:#35463a;font-size:13px}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:22px}.stat,.card{background:var(--card);border:1px solid var(--line);border-radius:18px;box-shadow:var(--shadow)}.stat{padding:16px 18px}.stat label{display:block;color:var(--muted);font-size:12px}.stat strong{font-size:23px;letter-spacing:-.04em;display:block;margin-top:5px}.layout{display:grid;grid-template-columns:.82fr 1.18fr;gap:18px;align-items:start}.card{padding:22px}.card h2{font-size:18px;letter-spacing:-.03em;margin:0}.sub{color:var(--muted);font-size:13px;margin:5px 0 18px}.drop{border:1.5px dashed #bdcaba;border-radius:15px;min-height:180px;display:grid;place-items:center;text-align:center;padding:22px;background:#fbfcf7;cursor:pointer}.drop:hover{border-color:var(--green);background:#f3f7ec}.drop b{display:block;margin:8px 0 3px}.drop small{color:var(--muted)}.icon{font-size:30px;color:var(--green)}input[type=file]{display:none}.fields{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:14px 0}.field label{display:block;color:var(--muted);font-size:11px;margin:0 0 5px}.field input{width:100%;padding:11px;border:1px solid var(--line);border-radius:10px;background:white;font:inherit;color:var(--ink)}button{border:0;border-radius:10px;padding:12px 16px;background:var(--green);color:white;font:600 14px inherit;cursor:pointer;width:100%}button:hover{background:#1e4837}button:disabled{opacity:.6;cursor:wait}.message{min-height:22px;margin-top:8px;color:var(--muted);font-size:12px}.result{display:none;margin-top:16px;padding:16px;border-radius:14px;background:#eff4e7}.result-top{display:flex;justify-content:space-between;align-items:start;gap:12px}.phase{font-size:21px;font-weight:700;letter-spacing:-.04em}.pill{border-radius:99px;padding:5px 9px;background:white;font-size:11px;color:var(--green)}.meter{height:9px;border-radius:99px;background:#dce5d2;margin:14px 0 5px;overflow:hidden}.meter i{display:block;height:100%;background:var(--green);border-radius:inherit}.small{font-size:12px;color:var(--muted)}.section{margin-top:18px}.chart{width:100%;height:auto;min-height:200px}.empty{border:1px dashed var(--line);border-radius:12px;padding:26px;text-align:center;color:var(--muted);font-size:13px}.history-head{display:flex;justify-content:space-between;align-items:center}.clear{width:auto;background:transparent;color:#8b6554;padding:5px 9px;font-size:12px}.legend{display:flex;gap:16px;color:var(--muted);font-size:11px;margin-top:8px}.dot{display:inline-block;width:8px;height:8px;background:var(--green);border-radius:9px;margin-right:5px}.dot2{background:var(--amber)}.research{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:18px}.research article{padding:17px;border-radius:15px;background:#eef1e9;border:1px solid #e1e7d9}.research h3{font-size:14px;margin:0 0 6px}.research p{font-size:12px;color:#667169;margin:0 0 10px}.research a{font-size:11px;color:var(--green);text-decoration:none;font-weight:650}.disclaimer{margin-top:22px;padding:15px 17px;border-radius:12px;background:#f8eee5;color:#745c49;font-size:12px}.foot{font-size:11px;color:var(--muted);margin-top:16px}.barrow{display:flex;align-items:center;gap:8px;font-size:12px;margin:10px 0}.bar{height:8px;border-radius:8px;background:#dfe7d9;flex:1;overflow:hidden}.bar i{display:block;height:100%;background:var(--green)}
@media(max-width:800px){.hero,.layout{grid-template-columns:1fr}.stats{grid-template-columns:1fr 1fr}.hero{gap:18px}.wrap{padding-top:28px}}@media(max-width:480px){.research{grid-template-columns:1fr}.card{padding:17px}}
</style></head><body>
<header><div class="brand"><span class="logo">◉</span> LensTrack <span style="color:#88948b;font-weight:450">/ research lab</span></div><span class="tag">LOCAL PROTOTYPE · v0.1</span></header>
<main class="wrap"><section class="hero"><div><div class="eyebrow">A longitudinal cataract research concept</div><h1>See the change,<br>visit by visit.</h1><p>Explore a small image model and track how its visual signal changes across dated visits. Built for experimentation with the supplied two-class dataset.</p></div><div class="hero-note"><b>How it works</b><br>Image features → immature/mature pattern score → visit timeline. Repeated images should use the same camera, lighting and eye for a meaningful comparison.</div></section>
<section class="stats"><div class="stat"><label>Training images</label><strong id="ntrain">—</strong></div><div class="stat"><label>Held-out accuracy</label><strong id="accuracy">—</strong></div><div class="stat"><label>Held-out set</label><strong id="nhold">—</strong></div><div class="stat"><label>Model</label><strong style="font-size:17px">Visual baseline</strong></div></section>
<section class="layout"><div class="card"><h2>Analyze a visit</h2><p class="sub">Upload a slit-lamp or anterior-segment image. The file is processed locally and discarded after scoring.</p><label class="drop" for="image"><span><span class="icon">＋</span><b id="file-name">Choose an eye image</b><small>JPG or PNG · up to 12 MB</small></span></label><input id="image" type="file" accept="image/png,image/jpeg"><div class="fields"><div class="field"><label>Pseudonymous patient ID</label><input id="patient" placeholder="e.g. case-014"></div><div class="field"><label>Visit date</label><input id="visitDate" type="date"></div></div><button id="analyze">Analyze and save visit</button><div class="message" id="message"></div><div class="result" id="result"><div class="result-top"><div><div class="eyebrow">Model pattern</div><div class="phase" id="phase">—</div></div><span class="pill" id="class-pill">—</span></div><div class="meter"><i id="meter"></i></div><div class="small"><span id="score-label">Mature-pattern signal</span> <b id="score">—</b> · model confidence <b id="confidence">—</b></div><p class="small" id="explanation"></p></div><div class="foot">Only the score, date and ID are saved in local data/visits.json. Images are not retained.</div></div>
<div class="card"><div class="history-head"><div><h2>Growth analysis</h2><p class="sub" style="margin-bottom:0">Mature-pattern score over recorded visits</p></div><button class="clear" id="clear">Clear this ID</button></div><div id="chart" class="section"><div class="empty">Enter an ID and add at least two dated visits to see a trend.</div></div><div class="legend"><span><i class="dot"></i>Model score</span><span><i class="dot2"></i>0.50 reference line</span></div><div id="history-list" class="section"></div><div class="section"><div class="eyebrow">Current visit summary</div><div id="class-bars"></div></div></div></section>
<section class="card section"><div class="eyebrow">Research directions</div><h2 style="margin-top:5px">Where the field is moving</h2><div class="research"><article><h3>Longitudinal severity measurement</h3><p>DeepLensNet studied repeated eye photographs and quantitative severity estimates for nuclear, cortical and posterior subcapsular cataract, illustrating why consistent measurements across visits matter.</p><a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC9038670/" target="_blank" rel="noreferrer">Read the peer-reviewed study ↗</a></article><article><h3>Generalization across clinics</h3><p>Recent multicenter screening work highlights camera and population differences as a source of domain shift. A useful next step is testing on outside clinics and demographics.</p><a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC12695777/" target="_blank" rel="noreferrer">Read the multicenter study ↗</a></article></div><div class="disclaimer"><b>Research prototype only.</b> “Phase-like zone” is a rough visualization of the model’s probability for the mature folder label. It is not a clinical cataract stage, a validated severity grade, a progression forecast, or medical advice. The dataset has only immature/mature labels and cannot support early/mid/late clinical staging.</div></section>
<p class="foot">Uses a compact logistic-regression baseline trained from the supplied images. No image is transmitted or retained. Ask an eye-care professional about diagnosis or follow-up.</p></main>
<script>
const $=s=>document.querySelector(s), image=$('#image'), patient=$('#patient'), dateInput=$('#visitDate'), msg=$('#message');dateInput.value=new Date(Date.now()-new Date().getTimezoneOffset()*60000).toISOString().slice(0,10);
let lastResult=null;
image.onchange=()=>$('#file-name').textContent=image.files[0]?.name||'Choose an eye image';
async function loadMetrics(){try{let m=await(await fetch('/api/metrics')).json();$('#ntrain').textContent=m.train_images;$('#nhold').textContent=m.holdout_images;$('#accuracy').textContent=(m.accuracy*100).toFixed(1)+'%';const cm=m.confusion_matrix;$('#class-bars').innerHTML=`<div class="barrow">Immature recall <div class="bar"><i style="width:${100*m.specificity_immature}%"></i></div><b>${(100*m.specificity_immature).toFixed(0)}%</b></div><div class="barrow">Mature recall <div class="bar"><i style="width:${100*m.sensitivity_mature}%"></i></div><b>${(100*m.sensitivity_mature).toFixed(0)}%</b></div><div class="small">Held-out confusion matrix (true rows × predicted columns): [[${cm[0].join(', ')}], [${cm[1].join(', ')}]].</div>`}catch(e){msg.textContent='Model metrics unavailable. Run python train_model.py first.'}}
$('#analyze').onclick=async()=>{if(!image.files[0]){msg.textContent='Choose an image first.';return}if(!patient.value.trim()){msg.textContent='Add a pseudonymous patient ID to save a visit.';return}const b=$('#analyze');b.disabled=true;b.textContent='Analyzing…';msg.textContent='Scoring image locally…';try{const f=new FormData();f.append('image',image.files[0]);f.append('patient_id',patient.value.trim());f.append('visit_date',dateInput.value);const r=await fetch('/api/predict',{method:'POST',body:f});const d=await r.json();if(!r.ok)throw Error(d.error||'Could not analyze image');lastResult=d;$('#result').style.display='block';$('#phase').textContent=d.phase_proxy;$('#class-pill').textContent=d.predicted_class+' pattern';$('#score').textContent=(100*d.mature_probability).toFixed(1)+'%';$('#confidence').textContent=(100*d.confidence).toFixed(1)+'%';$('#meter').style.width=(100*d.mature_probability)+'%';$('#explanation').textContent=d.phase_note;msg.textContent='Visit saved. Image bytes were discarded.';await loadHistory()}catch(e){msg.textContent=e.message}finally{b.disabled=false;b.textContent='Analyze and save visit'}};
async function loadHistory(){const id=patient.value.trim();if(!id)return;try{const rows=await(await fetch('/api/history?patient_id='+encodeURIComponent(id))).json();render(rows)}catch(e){}}
function render(rows){if(rows.length<2){$('#chart').innerHTML='<div class="empty">'+(rows.length?'One visit saved. Add another dated visit for a growth trend.':'No visits for this ID yet. Analyze an image to begin.')+'</div>'}else{const W=640,H=220,L=45,R=15,T=12,B=34, pw=W-L-R,ph=H-T-B, x=i=>L+i*pw/(rows.length-1),y=v=>T+(1-v)*ph;let grid=[0,.25,.5,.75,1].map(v=>`<line x1="${L}" y1="${y(v)}" x2="${W-R}" y2="${y(v)}" stroke="${v===.5?'#eab46a':'#e7eadf'}" stroke-dasharray="${v===.5?'5 5':'0'}"/><text x="${L-8}" y="${y(v)+4}" text-anchor="end" fill="#839087" font-size="10">${Math.round(v*100)}%</text>`).join('');let pts=rows.map((d,i)=>`${x(i)},${y(d.mature_probability)}`).join(' ');let dots=rows.map((d,i)=>`<circle cx="${x(i)}" cy="${y(d.mature_probability)}" r="5" fill="#285c48"/><text x="${x(i)}" y="${H-10}" text-anchor="middle" fill="#839087" font-size="10">${d.visit_date.slice(5)}</text>`).join('');$('#chart').innerHTML=`<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Mature-pattern score over ${rows.length} visits">${grid}<polyline points="${pts}" fill="none" stroke="#285c48" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>${dots}</svg>`}$('#history-list').innerHTML=rows.length?`<div class="small">${rows.length} saved ${rows.length===1?'visit':'visits'} · newest score ${(100*rows.at(-1).mature_probability).toFixed(1)}%</div>`:''}
patient.onchange=loadHistory;patient.oninput=()=>{clearTimeout(window.ht);window.ht=setTimeout(loadHistory,350)};
$('#clear').onclick=async()=>{if(!patient.value.trim())return;await fetch('/api/history?patient_id='+encodeURIComponent(patient.value.trim()),{method:'DELETE'});render([]);msg.textContent='Saved scores cleared for this ID.'};
loadMetrics();
</script></body></html>'''


def predict(image_bytes: bytes) -> dict:
    if MODEL is None:
        raise RuntimeError("Model not found. Run python train_model.py first.")
    try:
        with Image.open(__import__("io").BytesIO(image_bytes)) as im:
            if im.width < 64 or im.height < 64:
                raise ValueError("Image must be at least 64 × 64 pixels.")
            features = np.asarray(extract_features(im), dtype=float)
    except (UnidentifiedImageError, OSError):
        raise ValueError("Could not read that image. Please use a JPG or PNG file.")
    scale = np.asarray(MODEL["feature_scale"])
    scale[scale < 1e-6] = 1
    normalized = (features - np.asarray(MODEL["feature_mean"])) / scale
    probability = 1 / (1 + math.exp(-float(np.clip(np.dot(np.r_[1.0, normalized], MODEL["weights"]), -35, 35))))
    predicted = "mature" if probability >= 0.5 else "immature"
    if probability < 0.34:
        phase = "Early-like zone"
    elif probability < 0.67:
        phase = "Intermediate-like zone"
    else:
        phase = "Mature-like zone"
    return {"mature_probability": probability, "predicted_class": predicted,
            "confidence": max(probability, 1 - probability), "phase_proxy": phase,
            "phase_note": "This zone only bins the model's mature-label probability; it is not a clinical stage or a rate-of-growth estimate."}


def read_history():
    try:
        return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_history(patient_id: str, record: dict):
    with WRITE_LOCK:
        all_visits = read_history()
        visits = all_visits.get(patient_id, [])
        visits = [v for v in visits if v["visit_date"] != record["visit_date"]]
        visits.append(record)
        visits.sort(key=lambda v: v["visit_date"])
        all_visits[patient_id] = visits[-80:]
        HISTORY_PATH.parent.mkdir(exist_ok=True)
        HISTORY_PATH.write_text(json.dumps(all_visits, indent=2), encoding="utf-8")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args))

    def send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/metrics":
            if MODEL is None:
                return self.send_json({"error": "Model not trained. Run python train_model.py."}, 503)
            return self.send_json(MODEL["metrics"])
        if parsed.path == "/api/history":
            patient_id = parse_qs(parsed.query).get("patient_id", [""])[0][:64]
            return self.send_json(read_history().get(patient_id, []))
        if parsed.path != "/":
            self.send_error(404)
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_DELETE(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/history":
            return self.send_json({"error": "Not found."}, 404)
        patient_id = parse_qs(parsed.query).get("patient_id", [""])[0][:64]
        with WRITE_LOCK:
            visits = read_history()
            visits.pop(patient_id, None)
            HISTORY_PATH.parent.mkdir(exist_ok=True)
            HISTORY_PATH.write_text(json.dumps(visits, indent=2), encoding="utf-8")
        self.send_json({"ok": True})

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            return self.send_json({"error": "Not found."}, 404)
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_UPLOAD:
            return self.send_json({"error": "Upload must be under 12 MB."}, 413)
        raw = self.rfile.read(length)
        content_type = self.headers.get("Content-Type", "")
        message = BytesParser(policy=policy.default).parsebytes(
            (f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n").encode() + raw)
        fields = {}
        image_bytes = None
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if name == "image":
                image_bytes = part.get_payload(decode=True)
            elif name:
                fields[name] = part.get_content()
        patient_id = " ".join(fields.get("patient_id", "").split())[:64]
        visit_date = fields.get("visit_date", "")
        if not patient_id or not image_bytes:
            return self.send_json({"error": "A pseudonymous ID and an image are required."}, 400)
        try:
            date.fromisoformat(visit_date)
            result = predict(image_bytes)
            result["patient_id"] = patient_id
            result["visit_date"] = visit_date
            save_history(patient_id, {k: result[k] for k in ("visit_date", "mature_probability", "predicted_class")})
            return self.send_json(result)
        except ValueError as exc:
            return self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            return self.send_json({"error": f"Could not analyze image: {exc}"}, 500)


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 8501), Handler)
    print("LensTrack is running at http://127.0.0.1:8501")
    print("Press Ctrl+C to stop. Visit scores are stored locally in data/visits.json.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping LensTrack.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
