"""Interface web minimaliste (sans dépendance : http.server de la stdlib).

Lancer :  python -m zik2grille.webui [port]
Puis ouvrir http://127.0.0.1:8000
"""
import html
import io
import json
import os
import sys
import tempfile
import threading
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .pipeline import make_grid

MAX_UPLOAD = 200 * 1024 * 1024  # 200 Mo

JOBS = {}  # id -> {"status":..., "result":..., "error":...}


def _parse_multipart(body: bytes, boundary: bytes):
    """Parse minimal multipart/form-data -> {field: value} et fichiers {name: bytes}."""
    fields, files = {}, {}
    parts = body.split(b"--" + boundary)
    for part in parts:
        part = part.strip(b"\r\n")
        if not part or part == b"--":
            continue
        try:
            head, _, data = part.partition(b"\r\n\r\n")
        except Exception:
            continue
        headers = head.decode("utf-8", "replace")
        name = fn = None
        for line in headers.splitlines():
            if "name=" in line:
                for seg in line.split(";"):
                    seg = seg.strip()
                    if seg.startswith("name="):
                        name = seg[5:].strip('"')
                    elif seg.startswith("filename="):
                        fn = seg[10:].strip('"')
        if name is None:
            continue
        if fn:
            files[name] = (fn, data)
        else:
            fields[name] = data.decode("utf-8", "replace")
    return fields, files


def run_job(job_id, source, opts):
    try:
        JOBS[job_id]["status"] = "running"
        res = make_grid(source, **opts)
        JOBS[job_id].update(status="done", result=res)
    except Exception as e:
        traceback.print_exc()
        JOBS[job_id].update(status="error", error=str(e))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, ctype, data):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/index"):
            self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
        elif self.path.startswith("/file/"):
            job_id, _, fmt = self.path[6:].partition("/")
            job = JOBS.get(job_id)
            if not job or job.get("status") != "done":
                self._send(404, "text/plain", b"introuvable")
                return
            path = job["result"]["files"].get(fmt)
            if not path or not os.path.exists(path):
                self._send(404, "text/plain", b"introuvable")
                return
            with open(path, "rb") as f:
                data = f.read()
            ctype = {"pdf": "application/pdf", "svg": "image/svg+xml",
                     "txt": "text/plain; charset=utf-8", "json": "application/json"}.get(fmt, "application/octet-stream")
            fname = os.path.basename(path)
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path.startswith("/status/"):
            job = JOBS.get(self.path[8:])
            if not job:
                self._send(404, "application/json", b'{"status":"unknown"}')
                return
            out = {"status": job["status"]}
            if job["status"] == "done":
                r = job["result"]
                out.update(title=r["title"], key=r["key"]["name"],
                           camelot=r["key"]["camelot"], bpm=round(r["bpm"]),
                           bars=[{"chords": b.chords, "repeats": b.repeats} for b in r["bars"]],
                           formats=list(r["files"].keys()))
            elif job["status"] == "error":
                out["error"] = job.get("error", "")
            self._send(200, "application/json", json.dumps(out).encode("utf-8"))
        else:
            self._send(404, "text/plain", b"404")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_UPLOAD:
            self._send(413, "text/plain", "trop gros".encode())
            return
        body = self.rfile.read(length)
        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" in ctype:
            boundary = ctype.split("boundary=")[-1].encode()
            fields, files = _parse_multipart(body, boundary)
        else:  # urlencodes (form simple)
            qs = urllib.parse.parse_qs(body.decode("utf-8"))
            fields = {k: v[0] for k, v in qs.items()}
            files = {}

        up = files.get("audio")
        source = None
        if up and up[1]:
            tmpdir = tempfile.mkdtemp(prefix="zik2grille_up_")
            source = os.path.join(tmpdir, os.path.basename(up[0]) or "audio.mp3")
            with open(source, "wb") as f:
                f.write(up[1])
        elif fields.get("url"):
            source = fields["url"].strip()

        if not source:
            self._send(400, "text/plain", "Aucun fichier ni URL fourni.".encode("utf-8"))
            return

        opts = {"beats_per_bar": int(fields.get("bpb", 4) or 4),
                "transpose": int(fields.get("transpose", 0) or 0),
                "separate": fields.get("separate") == "on",
                "formats": ("pdf", "svg", "txt", "json")}
        job_id = f"job{len(JOBS)+1}"
        JOBS[job_id] = {"status": "queued"}
        threading.Thread(target=run_job, args=(job_id, source, opts), daemon=True).start()
        self._send(200, "application/json", json.dumps({"job": job_id}).encode())


PAGE = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>Zik2Grille</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;background:#fafafa;color:#222}
 h1{font-size:1.6rem} .card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:1.2rem;margin:1rem 0}
 input[type=text],input[type=number]{padding:.5rem;width:100%;box-sizing:border-box;border:1px solid #ccc;border-radius:6px}
 button{background:#111;color:#fff;border:0;padding:.6rem 1.2rem;border-radius:6px;cursor:pointer;font-size:1rem}
 .grid{display:flex;flex-wrap:wrap;gap:6px} .box{border:1.5px solid #222;padding:.4rem .6rem;min-width:64px;text-align:center;font-weight:600}
 .rep{color:#c00;font-size:.8rem} a.dl{display:inline-block;margin:.2rem .4rem .2rem 0;padding:.4rem .8rem;background:#eee;border-radius:6px;color:#111;text-decoration:none}
 #status{font-style:italic;color:#555}
</style></head><body>
<h1>🎸 Zik2Grille</h1>
<p>Génère une grille d'accords (PDF/SVG/TXT) à partir d'un MP3 ou d'une URL YouTube.</p>
<div class="card">
 <form id="f" action="/upload" method="post" enctype="multipart/form-data">
  <p><input type="file" name="audio" accept="audio/*,.mp3,.wav,.m4a,.flac,.ogg"></p>
  <p>… ou URL : <input type="text" name="url" placeholder="https://www.youtube.com/watch?v=..."></p>
  <p style="display:flex;gap:1rem;align-items:center">
   <label>Tempos/mesure <input type="number" name="bpb" value="4" style="width:70px"></label>
   <label>Transposition <input type="number" name="transpose" value="0" style="width:70px"></label>
   <label><input type="checkbox" name="separate"> séparation stems (demucs)</label>
  </p>
  <button type="submit">Générer la grille</button>
 </form>
</div>
<div class="card" id="result" style="display:none">
 <h2 id="rtitle"></h2><p id="rmeta"></p><div class="grid" id="rgrid"></div><p id="rdl"></p>
</div>
<p id="status"></p>
<script>
const f=document.getElementById('f');
f.addEventListener('submit',async e=>{
 e.preventDefault();
 document.getElementById('status').textContent='Traitement en cours… (quelques secondes à quelques minutes)';
 const fd=new FormData(f);
 const r=await fetch('/upload',{method:'POST',body:fd});
 const j=await r.json();
 if(j.job) poll(j.job); else document.getElementById('status').textContent='Erreur: '+JSON.stringify(j);
});
async function poll(id){
 const s=await (await fetch('/status/'+id)).json();
 if(s.status==='queued'||s.status==='running'){setTimeout(()=>poll(id),1500);return;}
 document.getElementById('status').textContent='';
 if(s.status==='error'){document.getElementById('status').textContent='Erreur : '+(s.error||'');return;}
 document.getElementById('result').style.display='block';
 document.getElementById('rtitle').textContent=s.title;
 document.getElementById('rmeta').textContent=s.key+' ('+s.camelot+') — '+s.bpm+' BPM';
 document.getElementById('rgrid').innerHTML=s.bars.map(b=>
  '<div class="box">'+b.chords+(b.repeats>1?'<div class="rep">x'+b.repeats+'</div>':'')+'</div>').join('');
 document.getElementById('rdl').innerHTML=s.formats.map(fm=>
  '<a class="dl" href="/file/'+id+'/'+fm+'">Télécharger .'+fm+'</a>').join('');
}
</script></body></html>
"""


def run(port=8000):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Zik2Grille web UI : http://127.0.0.1:{port}")
    srv.serve_forever()


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
