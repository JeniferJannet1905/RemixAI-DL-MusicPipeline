"""
RemixAI v5.0 – Flask Backend
Two-phase async: /upload → separation; /analyse → full harmonic brain
"""

import os, uuid, json, threading
from flask import Flask, request, jsonify, render_template, send_file, Response
from flask_cors import CORS

from separator    import separate_audio
from analyzer     import detect_key, detect_bpm_and_beats, \
                         extract_notes_pyin, detect_structure
from remix_engine import remix_midi, automated_gain_staging, export_all

app  = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ─── In-memory job store ───────────────────────────────────────────────────
jobs: dict[str, dict] = {}


# ─── Helpers ──────────────────────────────────────────────────────────────
def _job(job_id: str) -> dict:
    return jobs.setdefault(job_id, {"progress": 0, "status": "pending"})


# ─── Routes ───────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400

    f       = request.files["file"]
    job_id  = str(uuid.uuid4())
    ext     = os.path.splitext(f.filename)[1]
    save_to = os.path.join(UPLOAD_FOLDER, f"{job_id}{ext}")
    f.save(save_to)

    j = _job(job_id)
    j.update({"status": "separating", "file_path": save_to})

    def run():
        try:
            def cb(p, msg):
                j.update({"progress": p, "status_msg": msg})
            stems = separate_audio(save_to, progress_cb=cb)
            j.update({"progress": 100, "status": "separated",
                       "stems": stems, "status_msg": "Stems ready"})
        except Exception as e:
            j.update({"status": "error", "error": str(e)})

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/progress/<job_id>")
def progress(job_id: str):
    j = _job(job_id)
    return jsonify({"progress": j.get("progress", 0),
                    "status":   j.get("status", "pending"),
                    "msg":      j.get("status_msg", "")})


@app.route("/analyse/<job_id>", methods=["POST"])
def analyse(job_id: str):
    j = _job(job_id)
    if "stems" not in j:
        return jsonify({"error": "Stems not ready"}), 400

    data  = request.get_json() or {}
    scale = data.get("scale", "Auto")

    vocals_path = j["stems"]["vocals"]

    def run():
        try:
            j.update({"analysis_status": "running", "analysis_msg": "Detecting key…"})

            audio_mono, sr = __import__("librosa").load(vocals_path, sr=None,
                                                         mono=True, duration=120)
            root, mode = detect_key(audio_mono, sr)
            bpm_info   = detect_bpm_and_beats(audio_mono, sr)

            j.update({"analysis_msg": "Extracting notes with pyin…"})
            note_data = extract_notes_pyin(vocals_path, root, mode, scale)

            j.update({"analysis_msg": "Detecting song structure…"})
            structure = detect_structure(vocals_path)

            j.update({
                "analysis_status": "done",
                "analysis_msg":    "Analysis complete",
                "notes":      note_data["notes"],
                "midi_path":  note_data["midi_path"],
                "key":        root,
                "mode":       mode,
                "bpm":        note_data["bpm"],
                "structure":  structure,
            })
        except Exception as e:
            j.update({"analysis_status": "error", "analysis_error": str(e)})

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"started": True})


@app.route("/analysis_progress/<job_id>")
def analysis_progress(job_id: str):
    j = _job(job_id)
    resp = {
        "status": j.get("analysis_status", "pending"),
        "msg":    j.get("analysis_msg",    ""),
    }
    if j.get("analysis_status") == "done":
        resp.update({
            "notes":     j.get("notes", []),
            "key":       j.get("key",   ""),
            "mode":      j.get("mode",  ""),
            "bpm":       j.get("bpm",   0),
            "structure": j.get("structure", []),
            "midi_path": j.get("midi_path", ""),
        })
    if j.get("analysis_status") == "error":
        resp["error"] = j.get("analysis_error", "")
    return jsonify(resp)


@app.route("/remix/<job_id>", methods=["POST"])
def remix(job_id: str):
    j = _job(job_id)
    if "midi_path" not in j:
        return jsonify({"error": "No MIDI yet"}), 400

    data      = request.get_json() or {}
    semitones = int(data.get("semitones", 0))
    tempo     = float(data.get("tempo", j.get("bpm", 120)))
    velocity  = int(data.get("velocity", 80))
    swing     = float(data.get("swing", 0))
    seg_label = data.get("segment", None)

    segment = None
    if seg_label:
        for s in j.get("structure", []):
            if s["label"] == seg_label:
                segment = s
                break

    remix_path = remix_midi(
        j["midi_path"], semitones, tempo, velocity, swing, segment)
    j["remix_midi_path"] = remix_path
    return jsonify({"remix_midi": os.path.basename(remix_path)})


@app.route("/export/<job_id>", methods=["POST"])
def export(job_id: str):
    j = _job(job_id)
    if "stems" not in j:
        return jsonify({"error": "No stems"}), 400

    data    = request.get_json() or {}
    volumes = data.get("volumes", {s: 1.0 for s in j["stems"]})

    folder  = os.path.dirname(list(j["stems"].values())[0])
    exports = export_all(
        folder,
        j["stems"],
        volumes,
        j.get("midi_path", ""),
        j.get("remix_midi_path", ""),
    )
    j["exports"] = exports
    return jsonify({k: os.path.basename(v) for k, v in exports.items()})


@app.route("/stream/<job_id>/<stem>")
def stream(job_id: str, stem: str):
    j     = _job(job_id)
    stems = j.get("stems", {})
    if stem not in stems:
        return jsonify({"error": "Not found"}), 404
    return send_file(stems[stem], mimetype="audio/wav")


@app.route("/download/<job_id>/<kind>")
def download(job_id: str, kind: str):
    j = _job(job_id)
    path = None
    if kind == "original_midi":
        path = j.get("midi_path")
    elif kind == "remix_midi":
        path = j.get("remix_midi_path")
    elif kind == "mix":
        path = j.get("exports", {}).get("mix_wav")
    elif kind in j.get("stems", {}):
        path = j["stems"][kind]
    if not path or not os.path.exists(path):
        return jsonify({"error": "File not found"}), 404
    return send_file(path, as_attachment=True,
                     download_name=os.path.basename(path))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
