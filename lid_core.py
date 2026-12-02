"""
Core of the language-identification demo (no Streamlit code here, so it can be tested on its own).

Pipeline (identical to training):
  audio -> 16 kHz mono -> 3 s windows -> RMS normalisation (-23 dBFS) -> per-window standardisation
  -> frozen XLS-R 300M, hidden layers 9, 12, 15, 18 -> mean and std over time
  -> standardise with the TRAINING statistics (clip at +-10)
  -> remove the speaker directions (final system only) -> linear classifier -> probabilities
"""
import io
import os
import subprocess
import tempfile
import time
from math import gcd
from pathlib import Path

import numpy as np

SR, WIN = 16000, 48000
LANGS = ["hindi", "kannada", "malayalam", "tamil", "telugu"]
META = {
    "hindi": dict(en="Hindi", native="हिन्दी", color="#E4572E"),
    "kannada": dict(en="Kannada", native="ಕನ್ನಡ", color="#F3A712"),
    "malayalam": dict(en="Malayalam", native="മലയാളം", color="#17BEBB"),
    "tamil": dict(en="Tamil", native="தமிழ்", color="#5B6CFF"),
    "telugu": dict(en="Telugu", native="తెలుగు", color="#A24BCF"),
}
MODEL_NAME = "facebook/wav2vec2-xls-r-300m"


# ------------------------------------------------------------------ audio
def decode_audio(data: bytes):
    """bytes of wav / flac / ogg / mp3 (or anything ffmpeg can read) -> (float32 array, sample rate)"""
    import soundfile as sf
    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        return x, int(sr)
    except Exception:
        pass
    with tempfile.TemporaryDirectory() as d:                      # fallback: ffmpeg
        src, dst = Path(d) / "in.bin", Path(d) / "out.wav"
        src.write_bytes(data)
        r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(SR), str(dst)],
                           capture_output=True)
        if r.returncode != 0 or not dst.exists():
            raise ValueError("This audio file could not be read. Use WAV, FLAC, OGG or MP3, or install ffmpeg to read m4a/aac "
                             "(Anaconda: conda install -c conda-forge ffmpeg).")
        x, sr = sf.read(str(dst), dtype="float32")
        return x, int(sr)


def to_16k_mono(audio, sr):
    x = np.asarray(audio)
    if x.dtype.kind in "iu":
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max + 1)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1 if x.shape[1] <= 8 else 0)
    if sr != SR:
        try:
            from scipy.signal import resample_poly
            g = gcd(int(sr), SR)
            x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
        except ImportError:
            x = np.interp(np.arange(int(len(x) * SR / sr)) / SR, np.arange(len(x)) / sr, x).astype(np.float32)
    return x


def rms_normalize(x, target_dbfs=-23.0):
    y = x.astype(np.float64)
    y = y * (10 ** (target_dbfs / 20.0) / (np.sqrt(np.mean(y ** 2)) + 1e-9))
    peak = np.abs(y).max()
    return (y * (0.99 / peak) if peak > 0.99 else y).astype(np.float32)


def prepare(win):
    w = rms_normalize(win)
    return ((w - w.mean()) / np.sqrt(w.var() + 1e-7)).astype(np.float32)


def make_windows(x, hop_s=1.5, max_windows=12):
    """3 s windows. Shorter clips (>= 1 s) are used as they are. Returns [(start_sample, window)]."""
    if len(x) < SR:
        return []
    if len(x) < WIN:
        return [(0, x)]
    starts = np.arange(0, len(x) - WIN + 1, max(int(hop_s * SR), 1))
    if len(starts) > max_windows:
        starts = np.unique(np.linspace(0, starts[-1], max_windows).astype(int))
    return [(int(s), x[s:s + WIN]) for s in starts]


def add_noise(x, snr_db, kind="white", seed=0):
    """Mix synthetic noise at the requested signal-to-noise ratio (power over the whole clip)."""
    rng = np.random.RandomState(seed)
    n = rng.randn(len(x)).astype(np.float64)
    if kind == "pink":
        f = np.fft.rfft(n)
        f[1:] /= np.sqrt(np.arange(1, len(f)))
        n = np.fft.irfft(f, len(x))
    ps, pn = np.mean(x.astype(np.float64) ** 2) + 1e-12, np.mean(n ** 2) + 1e-12
    noisy = x + n * np.sqrt(ps / (pn * 10 ** (snr_db / 10.0)))
    peak = np.abs(noisy).max()
    return (noisy * (0.99 / peak) if peak > 0.99 else noisy).astype(np.float32)


def audio_quality(x):
    rms_db = 20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-9)
    return dict(duration=len(x) / SR, rms_db=float(rms_db), clipped=float((np.abs(x) >= 0.99).mean()))


# ------------------------------------------------------------------ models
class Head:
    """Trained linear head (+ optional speaker-subspace projection). Pure numpy at inference time."""

    def __init__(self, head_path, std_path):
        import torch
        try:
            ck = torch.load(head_path, map_location="cpu", weights_only=False)
        except TypeError:
            ck = torch.load(head_path, map_location="cpu")
        assert ck["head"] == "lin", "this app expects the linear head"
        sd = ck["state"]
        self.W, self.b = sd["cls.weight"].float().numpy(), sd["cls.bias"].float().numpy()
        self.U = None if ck.get("U") is None else ck["U"].float().numpy()
        self.layers = list(ck["layers"])
        z = np.load(std_path)
        self.mean, self.std = z["mean"].astype(np.float32), z["std"].astype(np.float32)
        assert self.mean.shape == (len(self.layers), 2048), f"unexpected standardisation shape {self.mean.shape}"

    def probs(self, pooled):
        x = pooled.astype(np.float32).reshape(len(pooled), len(self.layers), -1)
        x = np.clip((x - self.mean) / self.std, -10, 10).reshape(len(x), -1)
        if self.U is not None:
            x = x - (x @ self.U) @ self.U.T
        z = x @ self.W.T + self.b
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)


class Encoder:
    def __init__(self, layers, device=None):
        import torch
        from transformers import Wav2Vec2Model
        self.torch, self.layers = torch, layers
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = self.device == "cuda"
        m = Wav2Vec2Model.from_pretrained(MODEL_NAME).eval().to(self.device)
        self.model = m.half() if self.fp16 else m

    def __call__(self, waves):
        torch = self.torch
        with torch.no_grad():
            x = torch.from_numpy(np.stack(waves)).to(self.device)
            x = x.half() if self.fp16 else x
            hs = self.model(x, output_hidden_states=True).hidden_states
            sel = torch.stack([hs[l] for l in self.layers], 1).float()
            return torch.stack([sel.mean(2), sel.std(2)], 2).half().cpu().numpy()


class MockEncoder:
    """ONLY for testing the interface (LID_MOCK=1). Produces meaningless embeddings."""
    device, layers = "mock", [9, 12, 15, 18]

    def __call__(self, waves):
        out = []
        for w in waves:
            rng = np.random.RandomState(int(abs(w[:100]).sum() * 1000) % (2 ** 31))
            out.append(rng.randn(4, 2, 1024).astype(np.float16))
        return np.stack(out)


class MockHead:
    def __init__(self, seed):
        self.layers, self.rng = [9, 12, 15, 18], np.random.RandomState(seed)
        self.W = self.rng.randn(5, 8192).astype(np.float32) * 0.02
        self.U = None

    def probs(self, pooled):
        x = pooled.astype(np.float32).reshape(len(pooled), -1)
        z = x @ self.W.T
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)


def analyse(x16, systems, encoder, hop_s=1.5):
    """returns dict(windows=[(t_start, t_end)], probs={system: (n_windows, 5)}, mean={system: (5,)}, seconds)"""
    wins = make_windows(x16, hop_s)
    if not wins:
        raise ValueError("The recording is shorter than 1 second. Please record at least 3 seconds.")
    t0 = time.time()
    pooled = encoder([prepare(w) for _, w in wins])
    probs = {name: h.probs(pooled) for name, h in systems.items()}
    return dict(windows=[(s / SR, (s + len(w)) / SR) for s, w in wins], probs=probs,
                mean={k: v.mean(0) for k, v in probs.items()}, seconds=time.time() - t0, short=len(x16) < WIN)


def confidence_label(p):
    return ("High", "#2E9E5B") if p >= 0.8 else (("Medium", "#E0A100") if p >= 0.5 else ("Low", "#D64545"))



# ------------------------------------------------------------------ silence trimming (voice activity)
def _dilate(b, r):
    return np.convolve(b.astype(int), np.ones(2 * r + 1, int), "same") > 0


def _erode(b, r):
    return np.convolve((~b).astype(int), np.ones(2 * r + 1, int), "same") == 0


def speech_only(x, frame_ms=30, pad_ms=150, close_ms=300, min_run_ms=150, min_keep_s=1.0):
    """
    Energy-based voice activity detection. Our model was trained on speech windows, so silence and room noise in a
    live recording push the averaged probabilities towards whichever class is the 'default' one.
    Returns (audio with the silence removed, boolean mask over the original samples, info dict).
    The original audio is returned if no clear speech is found or less than min_keep_s of speech remains.
    """
    n = int(SR * frame_ms / 1000)
    nf = len(x) // n
    info = dict(total_s=len(x) / SR, speech_s=len(x) / SR, ratio=1.0, snr_db=None, used="original")
    full = np.ones(len(x), bool)
    if nf < 10:
        return x, full, info
    fr = x[:nf * n].astype(np.float64).reshape(nf, n)
    db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
    floor, peak = np.percentile(db, 10), np.percentile(db, 95)
    info.update(floor_db=float(floor), peak_db=float(peak))
    if peak - floor < 12:                       # no clear difference between speech and background
        info["used"] = "original (no clear speech/silence contrast)"
        return x, full, info
    sp = db > max(floor + 9.0, peak - 28.0)
    sp = _erode(_dilate(sp, max(int(close_ms / frame_ms) // 2, 1)), max(int(close_ms / frame_ms) // 2, 1))
    edges = np.diff(np.r_[0, sp.astype(int), 0])                      # drop very short bursts (clicks, coughs)
    for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        if (b - a) * frame_ms < min_run_ms:
            sp[a:b] = False
    sp = _dilate(sp, max(int(pad_ms / frame_ms), 1))
    mask = np.zeros(len(x), bool)
    mask[:nf * n] = np.repeat(sp, n)
    if sp.any() and (~sp).sum() >= 5:                                  # rough SNR from speech vs background frames
        ps, pn = np.mean(fr[sp] ** 2), np.mean(fr[~sp] ** 2)
        info["snr_db"] = float(10 * np.log10(max(ps - pn, 1e-12) / max(pn, 1e-12))) if ps > pn else 0.0
    if mask.sum() / SR < min_keep_s:
        info["used"] = "original (too little speech found)"
        return x, full, info
    info.update(speech_s=float(mask.sum() / SR), ratio=float(mask.mean()), used="speech only")
    return x[mask], mask, info


# ------------------------------------------------------------------ open-set guard (other languages)
CODES = {"hi": "hindi", "kn": "kannada", "ml": "malayalam", "ta": "tamil", "te": "telugu"}


def gate_available():
    try:
        import speechbrain  # noqa: F401
        return True
    except Exception:
        return False


class Gate:
    """
    Second opinion from an existing pretrained system (SpeechBrain ECAPA-TDNN, trained on VoxLingua107, 107 languages).
    Our own classifier only knows five languages and must always answer with one of them; this guard can name
    other languages (English, Bengali, Marathi, ...) so the app can say "not one of the five".
    """

    def __init__(self, cache_dir="pretrained_voxlingua", device="cpu"):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        try:
            from speechbrain.inference.classifiers import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier
        kw = {}
        try:                                    # Windows without administrator rights cannot create symlinks -> copy the files instead
            from speechbrain.utils.fetching import LocalStrategy
            kw["local_strategy"] = LocalStrategy.COPY
        except Exception:
            pass
        try:
            self.clf = EncoderClassifier.from_hparams(source="speechbrain/lang-id-voxlingua107-ecapa", savedir=cache_dir,
                                                      run_opts={"device": device}, **kw)
        except TypeError:                       # older SpeechBrain without local_strategy
            self.clf = EncoderClassifier.from_hparams(source="speechbrain/lang-id-voxlingua107-ecapa", savedir=cache_dir,
                                                      run_opts={"device": device})
        self.labels = {int(i): str(l) for i, l in self.clf.hparams.label_encoder.ind2lab.items()}
        self.device = device

    def predict(self, x16, max_windows=3, topk=3):
        import torch
        wins = [w for _, w in make_windows(x16, 3.0, max_windows)]
        if not wins:
            return []
        with torch.no_grad():
            lp = self.clf.classify_batch(torch.from_numpy(np.stack(wins)).to(self.device))[0]
            p = lp.reshape(len(wins), -1).exp().float().mean(0).cpu().numpy()
        out = []
        for i in np.argsort(-p)[:topk]:
            code, _, name = self.labels[int(i)].partition(":")
            out.append(dict(code=code.strip().lower(), name=(name.strip() or code.strip()), prob=float(p[i])))
        return out


class MockGate:
    """ONLY for interface tests: mode 'other' pretends the speech is English, 'agree' pretends it is Tamil."""

    def __init__(self, mode="agree"):
        self.mode = mode

    def predict(self, x16, max_windows=3, topk=3):
        if self.mode == "other":
            return [dict(code="en", name="English", prob=0.91), dict(code="de", name="German", prob=0.04), dict(code="fr", name="French", prob=0.02)]
        return [dict(code="ta", name="Tamil", prob=0.80), dict(code="ml", name="Malayalam", prob=0.10), dict(code="te", name="Telugu", prob=0.05)]


def decide(p, gate_top=None, conf_thr=0.5, margin_thr=0.10, gate_thr=0.5):
    """
    Turns the five probabilities (+ optional guard output) into a status:
      'other'     the guard is confident the language is NOT one of our five
      'uncertain' our own confidence or margin between the top two languages is low
      'ok'        otherwise
    The thresholds are heuristics (not calibrated on a labelled 'other-language' set).
    """
    order = np.argsort(-p)
    i, j = int(order[0]), int(order[1])
    out = dict(status="ok", index=i, conf=float(p[i]), second=j, margin=float(p[i] - p[j]), notes=[], other=None)
    g = gate_top[0] if gate_top else None
    if g is not None:
        if g["code"] not in CODES and g["prob"] >= gate_thr:
            out["status"], out["other"] = "other", g
            return out
        if g["code"] in CODES and CODES[g["code"]] != LANGS[i] and g["prob"] >= 0.5:
            out["notes"].append(f"Independent second opinion (VoxLingua107): {META[CODES[g['code']]]['en']} ({100 * g['prob']:.0f}%).")
    if out["conf"] < conf_thr or out["margin"] < margin_thr:
        out["status"] = "uncertain"
    return out


# ------------------------------------------------------------------ self-test
def selftest():
    rng = np.random.RandomState(0)
    t = np.arange(8 * 44100) / 44100
    audio = (np.sin(2 * np.pi * 220 * t) * 12000 + rng.randn(len(t)) * 800).astype(np.int16)
    x = to_16k_mono(audio, 44100)
    print("resample:", x.shape, "| expected about", 8 * SR)
    print("windows 8 s hop 1.5:", len(make_windows(x, 1.5)), "| hop 3:", len(make_windows(x, 3.0)),
          "| 2 s:", len(make_windows(x[:2 * SR])), "| 0.5 s:", len(make_windows(x[:SR // 2])), "| 60 s capped:", len(make_windows(np.tile(x, 8), 1.5)))
    for kind in ("white", "pink"):
        n = add_noise(x, 10, kind)
        sig = x * (np.abs(n).max() / np.abs(x).max()) if False else x
        est = 10 * np.log10(np.mean(x ** 2) / (np.mean((n - x) ** 2) + 1e-12))
        print(f"{kind} noise requested 10 dB -> measured {est:.1f} dB (the peak limiter can shift this slightly)")
    w = prepare(make_windows(x)[0][1]); print("prepared window mean %.3f std %.3f" % (w.mean(), w.std()))
    h = MockHead(1); r = analyse(x, {"final": h, "base": MockHead(2)}, MockEncoder())
    print("analyse:", len(r["windows"]), "windows | mean probs sum to 1:", np.allclose(r["mean"]["final"].sum(), 1), f"| {r['seconds']:.3f}s")
    import soundfile as sf
    buf = io.BytesIO(); sf.write(buf, x, SR, format="WAV"); y, s2 = decode_audio(buf.getvalue()); print("decode_audio round trip:", y.shape, s2)
    print("confidence labels:", [confidence_label(p)[0] for p in (0.9, 0.6, 0.3)])
    # voice activity: 1.5 s of 'speech' (amplitude-modulated noise) inside 5 s of quiet background
    sig = np.zeros(8 * SR, np.float32)
    sig += 0.003 * rng.randn(len(sig)).astype(np.float32)
    for a, b in ((int(1.0 * SR), int(2.6 * SR)), (int(4.0 * SR), int(5.2 * SR))):
        tt = np.arange(b - a) / SR
        sig[a:b] += (0.2 * rng.randn(b - a) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * tt) ** 2)).astype(np.float32)
    y, mask, info = speech_only(sig)
    print(f"speech_only: kept {info['speech_s']:.1f} s of {info['total_s']:.1f} s ({info['used']}), estimated SNR {info['snr_db']:.0f} dB"
          f" | the two bursts are 2.8 s in total")
    flat = 0.05 * rng.randn(8 * SR).astype(np.float32)
    print("constant noise only ->", speech_only(flat)[2]["used"])
    pr = np.array([0.55, 0.30, 0.05, 0.05, 0.05])
    print("decide, our top1 Hindi, guard says English 91%:", decide(pr, MockGate("other").predict(x))["status"],
          "| guard agrees:", decide(np.array([.05, .05, .05, .8, .05]), MockGate("agree").predict(x))["status"],
          "| close call:", decide(np.array([.38, .35, .1, .1, .07]))["status"],
          "| guard disagrees note:", decide(np.array([.05, .05, .05, .05, .8]), MockGate("agree").predict(x))["notes"])
    print("selftest finished")


if __name__ == "__main__":
    selftest()
