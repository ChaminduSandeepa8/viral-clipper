from pathlib import Path
import wave

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
SFX_DIR = BASE_DIR / "assets" / "sfx"
SAMPLE_RATE = 44100


def _write_wav(path, samples):
    """Writes normalized float32 [-1, 1] mono audio samples to a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(clean, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def _generate_whoosh(duration=0.35):
    """Generates a smooth air-whoosh transition sound using swept low-pass noise."""
    rng = np.random.default_rng(42)
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    noise = rng.normal(0.0, 1.0, n).astype(np.float32)

    # Smooth moving-average lowpass whose cutoff sweeps from muffled -> bright -> muffled
    out = np.zeros(n, dtype=np.float32)
    prev = 0.0
    for i in range(n):
        sin_val = max(0.0, float(np.sin(np.pi * t[i])))
        alpha = 0.03 + 0.25 * (sin_val ** 2)
        prev = prev + alpha * (float(noise[i]) - prev)
        out[i] = prev

    envelope = np.maximum(0.0, np.sin(np.pi * t)) ** 1.4
    peak = float(np.max(np.abs(out))) or 1.0
    return (out / peak) * envelope * 0.65


def _generate_pop(duration=0.11):
    """Generates a crisp UI/caption pop using a fast downward pitch sweep."""
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, dtype=np.float32)
    freq = 420.0 * np.exp(-18.0 * t) + 110.0
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    envelope = np.exp(-32.0 * t) * (1.0 - np.exp(-260.0 * t))
    tone = np.sin(phase) * envelope
    peak = float(np.max(np.abs(tone))) or 1.0
    return (tone / peak) * 0.70


def _generate_riser(duration=0.45):
    """Generates a subtle upward tension riser swell."""
    rng = np.random.default_rng(99)
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    freq = 160.0 + 520.0 * (t ** 2)
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    sub = np.sin(phase) * 0.45
    air = rng.normal(0.0, 0.25, n).astype(np.float32)
    # Gentle low-pass on air layer
    filt = np.zeros(n, dtype=np.float32)
    acc = 0.0
    for i in range(n):
        acc = acc + 0.12 * (float(air[i]) - acc)
        filt[i] = acc
    envelope = (t ** 1.8) * np.clip((1.0 - t) * 10.0, 0.0, 1.0)
    mix = (sub + filt) * envelope
    peak = float(np.max(np.abs(mix))) or 1.0
    return (mix / peak) * 0.55


def ensure_sfx_assets():
    """Creates local royalty-free WAV SFX files if missing and returns their paths."""
    paths = {
        "whoosh": SFX_DIR / "whoosh.wav",
        "pop": SFX_DIR / "pop.wav",
        "riser": SFX_DIR / "riser.wav",
    }
    generators = {
        "whoosh": _generate_whoosh,
        "pop": _generate_pop,
        "riser": _generate_riser,
    }
    for name, path in paths.items():
        if not path.exists():
            _write_wav(path, generators[name]())
    return paths


if __name__ == "__main__":
    created = ensure_sfx_assets()
    for name, p in created.items():
        print(f"SFX ready: {name} -> {p} ({p.stat().st_size} bytes)")
