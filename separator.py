import os
import numpy as np
import torch
import soundfile as sf
import librosa
from demucs.pretrained import get_model
from demucs.apply import apply_model


def apply_noise_gate(audio: np.ndarray, sr: int,
                     threshold_db: float = -42.0,
                     attack_ms: float = 8.0,
                     release_ms: float = 60.0) -> np.ndarray:
    """Soft noise gate to remove backing-track bleed from vocals stem."""
    threshold_lin = 10 ** (threshold_db / 20.0)
    attack_coef  = np.exp(-1.0 / (sr * attack_ms  / 1000.0))
    release_coef = np.exp(-1.0 / (sr * release_ms / 1000.0))

    mono = audio.mean(axis=0) if audio.ndim == 2 else audio
    rms_env = np.zeros_like(mono)
    level = 0.0
    for i, sample in enumerate(mono):
        abs_s = abs(float(sample))
        if abs_s > level:
            level = attack_coef  * level + (1 - attack_coef)  * abs_s
        else:
            level = release_coef * level + (1 - release_coef) * abs_s
        rms_env[i] = level

    gain = np.where(rms_env >= threshold_lin, 1.0,
                    np.clip(rms_env / (threshold_lin + 1e-9), 0.0, 1.0))

    if audio.ndim == 2:
        return audio * gain[np.newaxis, :]
    return audio * gain


def separate_audio(file_path: str, progress_cb=None) -> dict:
    def _cb(p, msg):
        if progress_cb:
            progress_cb(p, msg)

    _cb(5,  "Loading HTDemucs model…")
    model = get_model("htdemucs")
    model.cpu()
    model.eval()

    _cb(20, "Loading & resampling audio…")
    audio, sr = librosa.load(file_path, sr=44100, mono=False)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=0)

    waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)

    _cb(40, "AI separating stems — this may take a few minutes…")
    with torch.no_grad():
        sources = apply_model(model, waveform, progress=False)[0]

    filename      = os.path.splitext(os.path.basename(file_path))[0]
    output_folder = os.path.join("separated", filename)
    os.makedirs(output_folder, exist_ok=True)

    stems        = ["drums", "bass", "other", "vocals"]
    output_paths = {}

    _cb(85, "Writing stem files…")
    for i, stem in enumerate(stems):
        stem_np = sources[i].numpy()          # (2, T)
        if stem == "vocals":
            stem_np = apply_noise_gate(stem_np, sr)
        out_path = os.path.join(output_folder, f"{stem}.wav")
        sf.write(out_path, stem_np.T, sr)     # soundfile wants (T, C)
        output_paths[stem] = out_path

    _cb(100, "Separation complete!")
    return output_paths
