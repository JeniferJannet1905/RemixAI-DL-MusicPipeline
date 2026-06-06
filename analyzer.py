"""
Phase II – Structural & Harmonic Analysis
  • Key detection   (Krumhansl-Schmuckler profiles)
  • BPM + beat grid (librosa.beat)
  • Vocal-to-MIDI   (pyin  → quantise → pretty_midi)
  • Structure       (chroma self-similarity → agglomerative segmentation)
"""

import numpy as np
import librosa
import pretty_midi

# ──────────────────────────────────────────────
# Krumhansl-Schmuckler key profiles
# ──────────────────────────────────────────────
_KS_MAJOR = np.array([6.35,2.23,3.48,2.33,4.38,4.09,
                       2.52,5.19,2.39,3.66,2.29,2.88])
_KS_MINOR = np.array([6.33,2.68,3.52,5.38,2.60,3.53,
                       2.54,4.75,3.98,2.69,3.34,3.17])
_NOTE_NAMES = ['C','C#','D','D#','E','F',
               'F#','G','G#','A','A#','B']


def detect_key(audio: np.ndarray, sr: int) -> tuple[str, str]:
    """Return (root_note, mode) e.g. ('D', 'Minor')."""
    chroma = librosa.feature.chroma_cqt(y=audio, sr=sr)
    chroma_mean = chroma.mean(axis=1)

    best_score, best_root, best_mode = -np.inf, 0, "Major"
    for shift in range(12):
        rotated = np.roll(chroma_mean, -shift)
        maj_score = np.corrcoef(rotated, _KS_MAJOR)[0, 1]
        min_score = np.corrcoef(rotated, _KS_MINOR)[0, 1]
        if maj_score > best_score:
            best_score, best_root, best_mode = maj_score, shift, "Major"
        if min_score > best_score:
            best_score, best_root, best_mode = min_score, shift, "Minor"

    return _NOTE_NAMES[best_root], best_mode


def detect_bpm_and_beats(audio: np.ndarray, sr: int) -> dict:
    """Return bpm (float), beat_times, onset_times."""
    tempo, beat_frames = librosa.beat.beat_track(y=audio, sr=sr)
    beat_times   = librosa.frames_to_time(beat_frames, sr=sr).tolist()
    onset_frames = librosa.onset.onset_detect(y=audio, sr=sr)
    onset_times  = librosa.frames_to_time(onset_frames, sr=sr).tolist()
    return {
        "bpm":         float(np.atleast_1d(tempo)[0]),
        "beat_times":  beat_times,
        "onset_times": onset_times,
    }


# ──────────────────────────────────────────────
# Scale profiles for quantisation
# ──────────────────────────────────────────────
_SCALE_INTERVALS = {
    "Major":      [0,2,4,5,7,9,11],
    "Minor":      [0,2,3,5,7,8,10],
    "Pentatonic": [0,2,4,7,9],
    "Blues":      [0,3,5,6,7,10],
    "Chromatic":  list(range(12)),
}

def _quantise_pitch(midi_pitch: int, root: int, scale: str) -> int:
    intervals = _SCALE_INTERVALS.get(scale, list(range(12)))
    octave    = midi_pitch // 12
    pc        = (midi_pitch - root) % 12
    closest   = min(intervals, key=lambda s: min(abs(pc-s), 12-abs(pc-s)))
    return octave * 12 + root + closest


def extract_notes_pyin(vocals_path: str,
                       root_note: str,
                       mode: str,
                       scale: str = "Auto",
                       max_duration: float = 120.0) -> dict:
    """
    pyin-based pitch extraction → MIDI.
    Returns {notes, midi_path, key, bpm, mode}.
    """
    audio, sr = librosa.load(vocals_path, sr=None,
                             duration=max_duration, mono=True)

    # Key & BPM
    if scale == "Auto":
        scale = mode    # "Major" or "Minor"
    root_idx = _NOTE_NAMES.index(root_note)

    bpm_info = detect_bpm_and_beats(audio, sr)
    bpm      = bpm_info["bpm"]

    # pyin
    f0, voiced_flag, voiced_prob = librosa.pyin(
        audio, fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C7'), sr=sr)

    hop_length = 512
    times      = librosa.times_like(f0, sr=sr, hop_length=hop_length)

    notes     = []
    prev_midi = None
    note_start= None
    note_vel  = []

    def _flush(end_t):
        if prev_midi is not None and note_start is not None and note_vel:
            vel = int(np.clip(np.mean(note_vel) * 127, 30, 127))
            notes.append({
                "pitch": prev_midi,
                "name":  pretty_midi.note_number_to_name(prev_midi),
                "start": round(note_start, 3),
                "end":   round(end_t, 3),
                "velocity": vel,
            })

    for t, f, vf, vp in zip(times, f0, voiced_flag, voiced_prob):
        if not vf or np.isnan(f):
            _flush(t)
            prev_midi  = None
            note_start = None
            note_vel   = []
            continue
        raw_midi = int(round(librosa.hz_to_midi(f)))
        qmidi    = _quantise_pitch(raw_midi, root_idx, scale)
        if qmidi != prev_midi:
            _flush(t)
            prev_midi  = qmidi
            note_start = t
            note_vel   = [float(vp)]
        else:
            note_vel.append(float(vp))
    _flush(times[-1] if len(times) else 0)

    # Filter very short notes (< 80 ms)
    notes = [n for n in notes if (n["end"] - n["start"]) >= 0.08]

    # Build MIDI file
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    inst = pretty_midi.Instrument(program=0, name="Vocals")
    for n in notes:
        inst.notes.append(pretty_midi.Note(
            velocity=n["velocity"],
            pitch=n["pitch"],
            start=n["start"],
            end=n["end"],
        ))
    pm.instruments.append(inst)

    midi_path = vocals_path.replace(".wav", "_notes.mid")
    pm.write(midi_path)

    return {
        "notes":     notes,
        "midi_path": midi_path,
        "key":       root_note,
        "mode":      mode,
        "bpm":       round(bpm, 1),
    }


# ──────────────────────────────────────────────
# Structural segmentation
# ──────────────────────────────────────────────
_SEGMENT_LABELS = ["Intro", "Verse", "Chorus", "Bridge", "Outro"]

def detect_structure(vocals_path: str,
                     n_segments: int = 5) -> list[dict]:
    """
    Chroma self-similarity → agglomerative segmentation.
    Returns list of {label, start, end}.
    """
    audio, sr = librosa.load(vocals_path, sr=22050,
                             duration=180.0, mono=True)
    hop = 512
    chroma    = librosa.feature.chroma_cqt(y=audio, sr=sr, hop_length=hop)
    rec_mat   = librosa.segment.recurrence_matrix(
                    chroma, mode='affinity', sym=True)
    bounds    = librosa.segment.agglomerative(rec_mat, n_segments)
    bound_t   = librosa.frames_to_time(bounds, sr=sr, hop_length=hop)

    segments  = []
    duration  = librosa.get_duration(y=audio, sr=sr)
    starts    = [0.0] + bound_t.tolist()
    ends      = bound_t.tolist() + [duration]

    labels = _SEGMENT_LABELS[:len(starts)]
    if len(labels) < len(starts):
        labels += [f"Section {i+1}" for i in range(len(labels), len(starts))]

    for label, s, e in zip(labels, starts, ends):
        segments.append({"label": label,
                         "start": round(float(s), 2),
                         "end":   round(float(e), 2)})
    return segments
