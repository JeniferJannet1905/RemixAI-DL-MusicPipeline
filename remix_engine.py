"""
Phase III & IV – Remix Engine + Mastering
  • remix_midi()          – transpose, time-stretch, segment crop
  • automated_gain_staging() – peak-normalise summed mix
  • export_all()          – writes every output file
"""

import os
import numpy as np
import soundfile as sf
import pretty_midi


# ──────────────────────────────────────────────
# MIDI remix
# ──────────────────────────────────────────────
def remix_midi(original_midi_path: str,
               semitones: int   = 0,
               tempo_bpm: float = None,
               velocity: int    = None,
               swing_pct: float = 0.0,
               segment: dict    = None) -> str:
    """
    Load original MIDI, apply transformations, save as *_remix.mid.
    Returns new path.
    """
    pm        = pretty_midi.PrettyMIDI(original_midi_path)
    orig_bpm  = pm.estimate_tempo()
    tempo_scale = (orig_bpm / tempo_bpm) if tempo_bpm and tempo_bpm > 0 else 1.0
    swing_offset = swing_pct / 100.0 * (60.0 / (tempo_bpm or orig_bpm)) * 0.5

    out_pm = pretty_midi.PrettyMIDI(
        initial_tempo=tempo_bpm if tempo_bpm else orig_bpm)
    out_inst = pretty_midi.Instrument(program=0, name="Remix")

    for inst in pm.instruments:
        for note in inst.notes:
            # Segment crop
            if segment:
                if note.end < segment["start"] or note.start > segment["end"]:
                    continue

            # Time-stretch
            new_start = note.start  * tempo_scale
            new_end   = note.end    * tempo_scale

            # Swing on every second beat (odd 16th notes)
            beat_dur = 60.0 / (tempo_bpm or orig_bpm)
            sixteenth = beat_dur / 4.0
            if sixteenth > 0:
                beat_pos = new_start % beat_dur
                pos_in_beat = beat_pos / sixteenth
                if 1 <= (round(pos_in_beat) % 2) <= 1:
                    new_start += swing_offset
                    new_end   += swing_offset

            new_pitch = max(0, min(127, note.pitch + semitones))
            new_vel   = int(np.clip(velocity if velocity else note.velocity,
                                    1, 127))
            out_inst.notes.append(pretty_midi.Note(
                velocity=new_vel,
                pitch=new_pitch,
                start=max(0.0, new_start),
                end=max(0.0, new_end),
            ))

    out_pm.instruments.append(out_inst)
    remix_path = original_midi_path.replace("_notes.mid", "_remix.mid")
    out_pm.write(remix_path)
    return remix_path


# ──────────────────────────────────────────────
# Gain staging
# ──────────────────────────────────────────────
def automated_gain_staging(stem_paths: dict,
                            volumes: dict,
                            output_path: str,
                            sr: int = 44100,
                            target_peak_db: float = -1.0) -> str:
    """
    Sum stems with given volume multipliers (0-1.5), peak-normalise.
    Writes output_path (WAV). Returns output_path.
    """
    mix = None
    for stem, path in stem_paths.items():
        data, file_sr = sf.read(path)
        if data.ndim == 1:
            data = np.stack([data, data], axis=1)
        vol = float(volumes.get(stem, 1.0))
        if mix is None:
            mix = data * vol
        else:
            min_len = min(len(mix), len(data))
            mix     = mix[:min_len] + data[:min_len] * vol

    if mix is None:
        return output_path

    peak = np.abs(mix).max()
    if peak > 0:
        target_linear = 10 ** (target_peak_db / 20.0)
        mix = mix * (target_linear / peak)

    sf.write(output_path, mix, sr)
    return output_path


# ──────────────────────────────────────────────
# Multi-format export
# ──────────────────────────────────────────────
def export_all(job_folder: str,
               stem_paths: dict,
               volumes: dict,
               original_midi_path: str,
               remix_midi_path: str) -> dict:
    """
    Returns a dict of {label: file_path} for every exportable asset.
    """
    exports = {}

    # Individual stems (already exist)
    for stem, path in stem_paths.items():
        exports[f"stem_{stem}"] = path

    # Gain-staged mix
    mix_path = os.path.join(job_folder, "mixed_output.wav")
    automated_gain_staging(stem_paths, volumes, mix_path)
    exports["mix_wav"] = mix_path

    # MIDI files
    if original_midi_path and os.path.exists(original_midi_path):
        exports["midi_original"] = original_midi_path
    if remix_midi_path and os.path.exists(remix_midi_path):
        exports["midi_remix"] = remix_midi_path

    return exports
