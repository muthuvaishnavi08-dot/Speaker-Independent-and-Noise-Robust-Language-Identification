"""
Streamlit app - Speaker-Independent and Noise-Robust Language Identification from Short Speech
for Hindi and Dravidian languages (frozen XLS-R representations).

Run:   streamlit run streamlit_app.py
Needs: models/head_noise_cons_nap.pt, models/head_base.pt (optional), models/standardization.npz
       (copy them from the 'final3' folder of the Step 28 notebook output). See README.md.
"""
import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import html as _html

import lid_core as core
import translate_core as tr
import ui_visuals as ui

APP_DIR = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("LID_MODELS_DIR", APP_DIR / "models"))
ASSETS = APP_DIR / "assets"
MOCK = os.environ.get("LID_MOCK") == "1"
AUTHOR = "Vaishnavi V M"
PROGRAMME = "M.Sc. Data Science, Dayananda Sagar University, Bangalore"
GUIDE = "Guide: (add the guide's name here)"
TITLE = "Speaker-Independent and Noise-Robust Language Identification from Short Speech"
FINAL, BASE = "Final system", "Baseline (clean training)"
EN = [core.META[l]["en"] for l in core.LANGS]
COLORS = [core.META[l]["color"] for l in core.LANGS]

st.set_page_config(page_title="Language Identification", page_icon="🎙️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #1D2B64 0%, #5B6CFF 60%, #A24BCF 100%); color: white; padding: 1.6rem 2rem;
       border-radius: 18px; margin-bottom: 1rem; box-shadow: 0 6px 24px rgba(40,50,120,.25);}
.hero h1 {margin: 0; font-size: 1.85rem; font-weight: 750; color: white;}
.hero p {margin: .35rem 0 0 0; font-size: 1.02rem; opacity: .93; color: white;}
.chip {display: inline-block; padding: .18rem .7rem; margin: .55rem .4rem 0 0; border-radius: 999px; font-size: .78rem;
       background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35); color: white;}
.card {border: 1px solid rgba(120,130,170,.28); border-radius: 16px; padding: 1.0rem 1.3rem; background: rgba(120,130,200,.07);}
.bigname {font-size: 3.0rem; font-weight: 800; line-height: 1.15;}
.en {font-size: 1.15rem; opacity: .85; margin-bottom: .4rem;}
.sub {font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; opacity: .65; margin-bottom: .2rem;}
.pill {color: white; padding: .12rem .65rem; border-radius: 999px; font-size: .8rem; font-weight: 600; margin-right: .5rem;}
.note {font-size: .86rem; opacity: .8;}
.footer {text-align: center; font-size: .82rem; opacity: .65; margin-top: 2rem;}
.tgrid {display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin: .5rem 0 .8rem 0;}
@media (max-width: 800px) {.tgrid {grid-template-columns: 1fr;}}
.tbox {border: 1px solid rgba(120,130,170,.28); border-radius: 16px; padding: 1.0rem 1.3rem; background: rgba(120,130,200,.07);}
.tbox.en {background: linear-gradient(120deg, rgba(29,43,100,.10), rgba(162,75,207,.10));}
.tbox .ttext {font-size: 1.45rem; line-height: 1.6; font-weight: 600; margin-top: .25rem; overflow-wrap: anywhere;}
.tmeta {font-size: .82rem; opacity: .7; margin-bottom: .6rem;}

/* ---- visual layer ---- */
.hero {position: relative; overflow: hidden;}
.hero h1, .hero p {position: relative; max-width: 54rem;}
.hero .eq {position: absolute; right: 2rem; top: 50%; transform: translateY(-50%); display: flex; align-items: center;
           gap: 4px; height: 96px; opacity: .28; pointer-events: none;}
.hero .eq span {display: block; width: 5px; height: var(--h); border-radius: 3px; background: #fff;}
@media (prefers-reduced-motion: no-preference) {
  .hero .eq span {animation: eqbar 1.8s ease-in-out infinite; animation-delay: var(--d);}
  .ring-fg {animation: ringdraw .9s ease-out;}
  .rcard {animation: rise .45s ease-out;}
}
@keyframes eqbar {0%, 100% {transform: scaleY(.3);} 50% {transform: scaleY(1);}}
@keyframes ringdraw {from {stroke-dashoffset: var(--c);}}
@keyframes rise {from {opacity: 0; transform: translateY(8px);}}
@media (max-width: 900px) {.hero .eq {display: none;}}

.tiles {display: grid; grid-template-columns: repeat(4, 1fr); gap: .8rem; margin: 0 0 1.1rem 0;}
@media (max-width: 900px) {.tiles {grid-template-columns: repeat(2, 1fr);}}
.tile {border: 1px solid rgba(120,130,170,.28); border-radius: 14px; padding: .8rem 1rem; background: rgba(120,130,200,.07);}
.tile b {display: block; font-size: 1.75rem; font-weight: 800; line-height: 1.1;}
.tile span {font-size: .82rem; opacity: .75;}

.steps {display: flex; align-items: center; margin: .2rem 0 1.1rem 0;}
.step {display: flex; align-items: center; gap: .55rem; font-size: .92rem; font-weight: 600; opacity: .5; white-space: nowrap;}
.step i {display: grid; place-items: center; width: 1.9rem; height: 1.9rem; border-radius: 50%; font-style: normal; font-size: .85rem;
         border: 2px solid rgba(120,130,170,.55);}
.step.done {opacity: 1;} .step.done i {background: #2E9E6B; border-color: #2E9E6B; color: #fff;}
.step.current {opacity: 1;}
.step.current i {background: linear-gradient(120deg, #5B6CFF, #A24BCF); border-color: transparent; color: #fff; box-shadow: 0 0 0 4px rgba(91,108,255,.22);}
.step-line {flex: 1; height: 2px; min-width: 1rem; margin: 0 .7rem; background: rgba(120,130,170,.3);}
.step-line.done {background: #2E9E6B;}
@media (max-width: 700px) {.step span {display: none;} .step.current span {display: inline;}}

.rcard {display: flex; align-items: center; justify-content: space-between; gap: 1rem;}
.rcard .ring {flex: none;}
.sstrip {display: flex; flex-wrap: wrap; gap: .6rem; margin: .4rem 0 1rem 0;}
.sp {padding: .35rem 1rem; border-radius: 999px; font-size: 1.25rem; font-weight: 700; border: 2px solid var(--c); color: var(--c);
     opacity: .72; line-height: 1.25;}
.sp small {display: block; font-size: .68rem; font-weight: 600; opacity: .85; text-align: center;}
.sp.on {background: var(--c); color: #fff; opacity: 1; box-shadow: 0 8px 18px -8px var(--c);}
.empty {border: 2px dashed rgba(120,130,170,.4); border-radius: 18px; padding: 1.4rem; text-align: center; margin: .6rem 0;}
.empty .sstrip {justify-content: center; margin-bottom: 0;}
.wstrip {display: flex; gap: 4px; margin: .3rem 0;}
.wseg {flex: 1; min-width: 8px; height: 46px; border-radius: 8px;}
.wlegend {display: flex; justify-content: space-between; font-size: .8rem; opacity: .7;}
.dots {display: flex; flex-wrap: wrap; gap: .9rem; font-size: .82rem; margin-top: .5rem;}
.dots i {display: inline-block; width: .7rem; height: .7rem; border-radius: 50%; margin-right: .35rem;}

div[data-testid="stMetric"] {border: 1px solid rgba(120,130,170,.28); border-radius: 14px; padding: .7rem 1rem; background: rgba(120,130,200,.07);}
button[data-baseweb="tab"] {font-weight: 600; font-size: 1rem;}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(120deg, #4A5BEF, #A24BCF); border: 0; color: #fff; font-weight: 700; border-radius: 12px; padding: .6rem 1rem;}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {filter: brightness(1.08); color: #fff;}
.stButton > button:focus-visible {outline: 3px solid #7aa7ff; outline-offset: 2px;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def stretch_chart(chart):
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def stretch_image(img):
    try:
        st.image(img, width="stretch")
    except Exception:
        st.image(img, use_container_width=True)


def primary_button(label):
    try:
        return st.button(label, type="primary", width="stretch")
    except TypeError:
        return st.button(label, type="primary", use_container_width=True)


@st.cache_resource(show_spinner="Loading the speech model (the very first start downloads about 1.2 GB)...")
def load_system():
    if MOCK:
        return {FINAL: core.MockHead(1), BASE: core.MockHead(2)}, core.MockEncoder()
    std, fin, base = MODELS / "standardization.npz", MODELS / "head_noise_cons_nap.pt", MODELS / "head_base.pt"
    if not (std.exists() and fin.exists()):
        raise FileNotFoundError(f"Model files not found in {MODELS}. Copy head_noise_cons_nap.pt and standardization.npz there "
                                "(optionally head_base.pt for the comparison view).")
    systems = {FINAL: core.Head(fin, std)}
    if base.exists():
        systems[BASE] = core.Head(base, std)
    return systems, core.Encoder(systems[FINAL].layers)


@st.cache_resource(show_spinner="Loading the open-set guard (pretrained VoxLingua107, about 100 MB on the first start)...")
def load_gate():
    if MOCK:
        return core.MockGate(os.environ.get("LID_MOCK_GATE", "agree"))
    return core.Gate(cache_dir=str(APP_DIR / "pretrained_voxlingua"))


def prob_chart(p, height=190):
    df = pd.DataFrame({"Language": EN, "Probability": [float(v) for v in p]})
    base = alt.Chart(df).encode(y=alt.Y("Language:N", sort="-x", title=None),
                                x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)))
    bars = base.mark_bar(cornerRadiusEnd=5, size=22).encode(
        color=alt.Color("Language:N", scale=alt.Scale(domain=EN, range=COLORS), legend=None),
        tooltip=["Language", alt.Tooltip("Probability:Q", format=".1%")])
    text = base.mark_text(align="left", dx=5, fontSize=13).encode(text=alt.Text("Probability:Q", format=".0%"))
    stretch_chart((bars + text).properties(height=height))


def timeline_chart(windows, probs):
    mid = [(a + b) / 2 for a, b in windows]
    df = pd.DataFrame([{"Time (s)": t, "Language": EN[k], "Probability": float(probs[i, k])}
                       for i, t in enumerate(mid) for k in range(5)])
    ch = alt.Chart(df).mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X("Time (s):Q"), y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("Language:N", scale=alt.Scale(domain=EN, range=COLORS)),
        tooltip=["Language", "Time (s)", alt.Tooltip("Probability:Q", format=".1%")]).properties(height=220)
    stretch_chart(ch)


def wave_chart(x):
    n = 1500
    step = max(len(x) // n, 1)
    seg = x[:len(x) // step * step].reshape(-1, step)
    df = pd.DataFrame({"t": np.arange(len(seg)) * step / core.SR, "lo": seg.min(1), "hi": seg.max(1)})
    ch = alt.Chart(df).mark_area(opacity=.75, color="#5B6CFF").encode(
        x=alt.X("t:Q", title="seconds"), y=alt.Y("lo:Q", title=None, axis=None), y2="hi:Q").properties(height=90)
    stretch_chart(ch)


def result_card(name, p, decision=None):
    i = int(np.argmax(p))
    lang = core.LANGS[i]
    m = core.META[lang]
    status = decision["status"] if decision else "ok"
    if status == "other":
        g = decision["other"]
        st.markdown(f"""<div class="card" style="border-left: 9px solid #7A7F8C;">
          <div class="sub">{name}</div><div class="bigname" style="font-size:2.2rem;">Other language</div>
          <div class="en">Not one of the five trained languages — it sounds like <b>{g['name']}</b> ({100 * g['prob']:.0f}%)</div>
          <span class="note">If forced to choose among the five, the system would say {m['en']} ({100 * float(p[i]):.0f}%) — ignore this.</span></div>""",
                    unsafe_allow_html=True)
        return
    if status == "uncertain":
        j = decision["second"]
        st.markdown(f"""<div class="card" style="border-left: 9px solid #E0A100;">
          <div class="sub">{name}</div><div class="bigname" style="font-size:2.2rem;">Not sure</div>
          <div class="en">Best guess {m['en']} ({100 * float(p[i]):.0f}%), then {core.META[core.LANGS[j]]['en']} ({100 * float(p[j]):.0f}%)</div>
          <span class="note">The two top choices are close, or the confidence is low. Try a longer recording of clear speech.</span></div>""",
                    unsafe_allow_html=True)
        return
    label, col = core.confidence_label(float(p[i]))
    st.markdown(ui.H(f"""<div class="card rcard" style="border-left: 9px solid {m['color']};">
      <div><div class="sub">{name}</div><div class="bigname" style="color:{m['color']};">{m['native']}</div><div class="en">{m['en']}</div>
      <span class="pill" style="background:{col};">{label} confidence</span></div>{ui.ring_svg(float(p[i]), m['color'])}</div>"""),
                unsafe_allow_html=True)


def visual_summary(r):
    """Script strip, language radar and language-over-time strip under the result cards."""
    res, dec = r["res"], r["decision"]
    p = res["mean"][r["primary"]]
    native = [core.META[l]["native"] for l in core.LANGS]
    top = int(np.argmax(p))
    active = set() if dec["status"] == "other" else {top} if dec["status"] == "ok" else {top, dec.get("second", top)}
    st.markdown(ui.script_strip_html(native, EN, COLORS, active), unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        st.markdown("**Language fingerprint**")
        st.markdown(ui.radar_svg(p, native, EN, COLORS, active), unsafe_allow_html=True)
        st.caption("The further a corner stretches, the more the system believes that language.")
    with c2:
        st.markdown("**Language over time**")
        if len(res["windows"]) > 1:
            st.markdown(ui.window_strip_html(res["windows"], res["probs"][r["primary"]], native, EN, COLORS), unsafe_allow_html=True)
            st.caption("Each block is one analysis window. A stronger colour means the system is more sure.")
        else:
            st.info("This clip is short enough to be analysed as one window, so there is no change over time to show.")


@st.cache_resource(show_spinner="Loading the speech-to-text model (the first use downloads it)...")
def load_whisper(model_id):
    return tr.load_whisper(model_id)


def translation_section(r, model_id, engine):
    """Step 4: write down what was said and translate it to English."""
    st.markdown("---")
    st.subheader("4 · What was said, in English")
    dec, p = r["decision"], r["res"]["mean"][r["primary"]]
    options = ["Auto-detect (let Whisper decide)"] + EN
    default = 0 if dec["status"] == "other" else int(np.argmax(p)) + 1
    lang = st.selectbox("Language spoken in the recording", options, index=default, key=f"asr_lang_{r['n']}",
                        help="Pre-filled with the language identified above. Change it if the result was wrong.")
    if primary_button("🌐 Translate to English"):
        try:
            with st.spinner("Writing down the speech and translating it..."):
                bundle = load_whisper(model_id)
                out = tr.speech_to_english(bundle, r["audio"], None if lang == options[0] else lang.lower(), engine)
            st.session_state["translation"] = dict(out=out, n=r["n"], model=model_id)
        except tr.TranslateError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Translation failed: {e}")
    t = st.session_state.get("translation")
    if not t or t["n"] != r["n"]:
        return
    out = t["out"]
    if not out["native"]:
        st.warning("No speech was recognised. Try a longer, clearer recording or a larger speech-to-text model.")
        return
    name = tr.NAMES.get(out["lang"], "")
    idx = [e.lower() for e in EN].index(name) if name in [e.lower() for e in EN] else None
    color = COLORS[idx] if idx is not None else "#5B6CFF"
    heard = f"Heard in {EN[idx]}" if idx is not None else "Heard"
    fmt = lambda x: _html.escape(x).replace("\n", "<br>")
    st.markdown(f"""<div class="tgrid"><div class="tbox" style="border-top: 6px solid {color};"><div class="sub">{heard}</div><div class="ttext">{fmt(out['native'])}</div></div><div class="tbox en" style="border-top: 6px solid #5B6CFF;"><div class="sub">In English</div><div class="ttext">{fmt(out['english'])}</div></div></div>""",
                unsafe_allow_html=True)
    st.markdown(f"<div class='tmeta'>Translated with {out['engine']} · {out['seconds']:.1f} s</div>", unsafe_allow_html=True)
    if out["note"]:
        st.info(out["note"])
    with st.expander("Copy the text"):
        st.code(out["english"], language=None)
        st.code(out["native"], language=None)
    st.download_button("⬇️ Download text (.txt)", f"{heard}:\n{out['native']}\n\nEnglish:\n{out['english']}\n",
                       "transcript_and_translation.txt", "text/plain")
    st.caption("Automatic speech recognition can make mistakes, especially on short, noisy or fast speech. "
               "Check the English against what was said.")


# ------------------------------------------------------------------ header + sidebar
st.markdown(f"""<div class="hero"><div class="eq" aria-hidden="true">{ui.EQ_BARS}</div><h1>🎙️ {TITLE}</h1>
<p>Hindi · Kannada · Malayalam · Tamil · Telugu — tested on speakers the system has never heard, with unseen noise and 1–3 second clips.</p>
<span class="chip">Frozen XLS-R 300M</span><span class="chip">Noise-aware training</span>
<span class="chip">Speaker-subspace removal</span><span class="chip">Evaluated on Kathbath + FLEURS</span></div>""", unsafe_allow_html=True)
st.markdown(ui.stat_tiles_html([("89.2%", "accuracy on 3 s clips, clean speech"), ("86.1%", "accuracy on 3 s clips with 10 dB noise"),
                                ("5", "languages: Hindi, Kannada, Malayalam, Tamil, Telugu"),
                                ("20", "unseen speakers per language in the test set")]), unsafe_allow_html=True)

try:
    systems, encoder = load_system()
except Exception as e:                      # missing files / no internet on the first start
    st.error(f"The model could not be loaded: {e}")
    st.stop()
if MOCK:
    st.warning("MOCK MODE (LID_MOCK=1): the interface is running with random numbers, NOT the trained model. Do not use for a demo.")

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    options = [FINAL] + ([BASE, "Compare both"] if BASE in systems else [])
    choice = st.radio("System", options, help="The baseline is the same model trained on clean speech only.")
    overlap = st.select_slider("Window overlap", options=["None (3 s steps)", "50% (1.5 s steps)"], value="50% (1.5 s steps)")
    thr = st.slider("Confidence threshold", 0.40, 0.90, 0.50, 0.05)
    margin_thr = st.slider("Minimum gap between the top two languages", 0.0, 0.40, 0.10, 0.05,
                           help="If the best and second-best language are closer than this, the app says 'Not sure'.")
    trim = st.toggle("Trim silence (recommended)", value=True,
                     help="The model was trained on speech. Silence and room noise in a live recording push the result towards one class.")
    guard_ok = MOCK or core.gate_available()
    guard = st.toggle("Open-set guard: detect other languages", value=guard_ok, disabled=not guard_ok,
                      help="Uses an existing pretrained system (VoxLingua107, 107 languages) to flag speech that is NOT one of the five.")
    if not guard_ok:
        st.caption("To enable the guard run: pip install speechbrain")
    st.markdown("### 🔊 Noise lab")
    noise_on = st.toggle("Add noise to the recording", value=False)
    kind = st.selectbox("Noise type", ["White", "Pink"])
    snr = st.slider("Signal-to-noise ratio (dB)", 0, 30, 10, help="Lower = noisier. We tested at 20 dB and 10 dB.")
    st.caption("Try the same clip with and without noise, and compare the final system with the baseline.")
    st.markdown("### 🌐 English translation")
    asr_label = st.selectbox("Speech-to-text model", list(tr.WHISPER_MODELS), index=1,
                             help="Larger models write down Kannada, Malayalam, Tamil and Telugu more accurately but are slower and download once.")
    engine_label = st.radio("Translate with", ["Google Translate (online)", "Whisper only (offline)"],
                            help="Google Translate needs internet and is usually more natural. Whisper only works offline.")
    st.markdown("---")
    st.caption(f"Running on: {encoder.device}  \nAudio is processed in memory and is not stored.")

tab_demo, tab_res, tab_how, tab_about = st.tabs(["🎙️ Live demo", "📊 Results", "🔬 How it works", "ℹ️ About & limits"])

# ------------------------------------------------------------------ live demo
with tab_demo:
    stepper_ph = st.empty()
    left, right = st.columns([1.2, 1], gap="large")
    data, x16 = None, None
    with left:
        st.subheader("1 · Give it some speech")
        mode = st.radio("Input", ["🎙️ Record", "📁 Upload"], horizontal=True, label_visibility="collapsed")
        if mode.startswith("🎙️"):
            if hasattr(st, "audio_input"):
                rec = st.audio_input("Press the microphone and speak for 3–10 seconds")
                data = rec.getvalue() if rec is not None else None
            else:
                st.warning("This Streamlit version has no microphone widget. Run `pip install -U streamlit` or use Upload.")
        else:
            up = st.file_uploader("WAV, FLAC, OGG or MP3", type=["wav", "flac", "ogg", "mp3"])
            data = up.getvalue() if up is not None else None
        test = st.session_state.get("test_audio")                 # hook for automated tests
        try:
            if data is not None:
                audio, sr = core.decode_audio(data)
                x16 = core.to_16k_mono(audio, sr)
            elif test is not None:
                t_sr, t_audio = test
                x16 = core.to_16k_mono(t_audio, t_sr)
        except Exception as e:
            st.error(str(e))
    with right:
        st.subheader("Tips")
        st.markdown("""<div class="card note">
        • Speak <b>3 seconds or more</b> in one language — accuracy drops below that.<br>
        • A quiet room helps, but try the <b>Noise lab</b> in the sidebar.<br>
        • Natural sentences work better than single words.<br>
        • Short clips (1–2 s) are the hardest: our accuracy is about 70% at 1 s, 85% at 2 s and 89% at 3 s.</div>""",
                    unsafe_allow_html=True)

    if x16 is not None:
        if noise_on:
            x16 = core.add_noise(x16, snr, kind.lower())
        q = core.audio_quality(x16)
        st.markdown("---")
        a, b = st.columns([1, 1.4], gap="large")
        with a:
            st.subheader("2 · Your recording" + (f" (with {kind.lower()} noise, {snr} dB)" if noise_on else ""))
            st.audio(x16, sample_rate=core.SR)
            st.caption(f"{q['duration']:.1f} s · level {q['rms_db']:.0f} dBFS")
            if q["duration"] < 1.0:
                st.error("Shorter than 1 second — please record at least 3 seconds.")
            elif q["duration"] < 3.0:
                st.warning("Under 3 seconds: the system works, but accuracy is lower on very short clips.")
            if q["rms_db"] < -45:
                st.warning("The recording is very quiet. Move closer to the microphone.")
            if q["clipped"] > 0.01:
                st.warning("The recording is distorted (clipping). Speak a little further from the microphone.")
        with b:
            wave_chart(x16)
            stretch_image(ui.spectrogram_image(x16))
            st.caption("Waveform (loudness) above, spectrogram (which pitches are present over time) below.")
        go = primary_button("🔍 Identify language")
        if go and q["duration"] >= 1.0:
            active = {k: v for k, v in systems.items() if choice == "Compare both" or k == choice}
            with st.spinner("Listening..."):
                x_an, _, vinfo = core.speech_only(x16) if trim else (x16, None, dict(used="not trimmed", speech_s=q["duration"], snr_db=None))
                res = core.analyse(x_an, active, encoder, hop_s=1.5 if overlap.startswith("50") else 3.0)
                gate_top = load_gate().predict(x_an) if guard else None
            primary = FINAL if FINAL in active else list(active)[0]
            decision = core.decide(res["mean"][primary], gate_top, thr, margin_thr)
            st.session_state["result"] = dict(res=res, duration=q["duration"], noise=(kind, snr) if noise_on else None,
                                              names=list(active), vinfo=vinfo, gate=gate_top, decision=decision, primary=primary,
                                              audio=np.asarray(x_an, dtype=np.float32), n=st.session_state.get("result_n", 0) + 1)
            st.session_state["result_n"] = st.session_state["result"]["n"]
            st.session_state.pop("translation", None)
    if x16 is None and st.session_state.get("result") is None:
        st.markdown(ui.empty_state_html([core.META[l]["native"] for l in core.LANGS], EN, COLORS), unsafe_allow_html=True)
    r = st.session_state.get("result")
    if r is not None:
        res = r["res"]
        st.markdown("---")
        st.subheader("3 · Result")
        cols = st.columns(len(r["names"]), gap="large")
        for col, name in zip(cols, r["names"]):
            with col:
                result_card(name, res["mean"][name], r["decision"] if name == r["primary"] else None)
                prob_chart(res["mean"][name])
        visual_summary(r)
        for note in r["decision"]["notes"]:
            st.warning(note)
        translation_section(r, tr.WHISPER_MODELS[asr_label], "google" if engine_label.startswith("Google") else "whisper")
        vi = r["vinfo"]
        if vi.get("used") == "speech only":
            st.caption(f"Silence trimmed: {vi['speech_s']:.1f} s of speech kept from {vi['total_s']:.1f} s"
                       + (f" · estimated signal-to-noise ratio about {vi['snr_db']:.0f} dB" if vi.get("snr_db") is not None else ""))
        elif vi.get("used") != "not trimmed":
            st.caption(f"Whole recording used ({vi['used']}).")
        if r["gate"]:
            with st.expander("Second opinion: what an independent 107-language system hears"):
                st.table(pd.DataFrame([{"Language": g["name"], "Probability": f"{100 * g['prob']:.0f}%",
                                        "One of our five": "yes" if g["code"] in core.CODES else "no"} for g in r["gate"]]))
        if len(r["names"]) == 2:
            pf, pb = res["mean"][FINAL], res["mean"][BASE]
            same = int(pf.argmax()) == int(pb.argmax())
            st.info("Both systems agree." if same else
                    f"The systems disagree: final system says {EN[int(pf.argmax())]}, baseline says {EN[int(pb.argmax())]}. "
                    "On average the final system is about 4 points more accurate (6 points at 10 dB noise) on unseen speakers.")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Audio analysed", f"{r['duration']:.1f} s")
        m2.metric("Windows", len(res["windows"]))
        m3.metric("Processing time", f"{res['seconds']:.1f} s")
        m4.metric("Noise added", "none" if r["noise"] is None else f"{r['noise'][0]} {r['noise'][1]} dB")
        if len(res["windows"]) > 1:
            st.markdown("**Per-window probabilities over time** (final system)" if FINAL in res["probs"] else "**Per-window probabilities over time**")
            name = FINAL if FINAL in res["probs"] else r["names"][0]
            timeline_chart(res["windows"], res["probs"][name])
        export = {"duration_s": r["duration"], "noise": r["noise"], "windows_s": res["windows"],
                  "mean_probabilities": {n: {EN[k]: float(v[k]) for k in range(5)} for n, v in res["mean"].items()}}
        st.download_button("⬇️ Download result (JSON)", json.dumps(export, indent=2), "language_identification_result.json", "application/json")

    t_ = st.session_state.get("translation")
    stage = 1 if (x16 is None and r is None) else 2 if r is None else 3
    if r is not None and t_ and t_.get("n") == r["n"]:
        stage = 5
    stepper_ph.markdown(ui.stepper_html(stage), unsafe_allow_html=True)

# ------------------------------------------------------------------ results
with tab_res:
    st.subheader("How well does it work on speakers it has never heard?")
    st.caption("Kathbath test set: 20 unseen speakers per language (15 for Malayalam). Intervals are 95%, resampling speakers.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("3 s clean", "89.2%", "+4.1 vs baseline")
    c2.metric("3 s, 10 dB noise", "86.1%", "+5.8 vs baseline")
    c3.metric("Real noisy recordings", "87.5%", "+4.2 vs baseline")
    c4.metric("1 s clean", "69.7%", "+2.7 vs baseline")
    rows = {
        "Final system (this app)": ["89.2 [86.8, 91.4]", "88.5 [86.0, 90.7]", "86.1 [83.3, 88.6]", "87.5 [84.1, 90.8]", "85.0 [82.5, 87.3]", "69.7 [67.0, 72.2]"],
        "Same model, clean training only": ["85.2 [81.7, 88.1]", "84.5 [81.0, 87.4]", "80.3 [76.3, 83.8]", "83.3 [78.0, 88.0]", "81.5 [78.1, 84.5]", "66.9 [63.2, 70.7]"],
        "SpeechBrain VoxLingua107 (zero-shot)": ["88.3 [86.0, 90.5]", "88.1 [85.7, 90.4]", "86.5 [83.9, 88.9]", "85.9 [83.0, 88.6]", "82.7 [80.1, 85.2]", "67.5 [64.7, 70.2]"],
        "MMS-LID-256 (zero-shot)": ["90.5 [88.8, 92.1]", "90.5 [88.7, 92.1]", "88.5 [86.4, 90.3]", "89.2 [86.6, 91.5]", "83.6 [81.3, 85.8]", "63.4 [60.1, 66.7]"],
    }
    df = pd.DataFrame(rows, index=["3 s clean", "3 s, 20 dB", "3 s, 10 dB", "Real noisy", "2 s clean", "1 s clean"]).T
    st.dataframe(df)
    st.markdown("""<div class="note">The two pretrained systems were trained on far more language data and were used zero-shot, restricted to
    these five languages. Our system is statistically comparable to SpeechBrain, comparable to MMS-LID at 3 s, and clearly better than MMS-LID on
    1-second clips (+6 points). It does <b>not</b> beat large pretrained systems overall.</div>""", unsafe_allow_html=True)
    st.markdown("#### Independent check on a second dataset (FLEURS, 3 s clips, nothing tuned on it)")
    st.dataframe(pd.DataFrame({"Clean training": ["82.2%"], "Final system": ["86.9%"], "Gain": ["+4.7 points"]}, index=["Accuracy"]))
    st.markdown("#### The main finding")
    st.markdown("""The system scores **98.7%** on speakers it saw in training but only **85.2%** on new speakers (clean-trained model): it partly
    learns *voices*, not just languages. Noise-aware training plus removing speaker-specific directions cut this gap from **13.5 to 9.5 points**.""")
    figs = [("fig1_main_results.png", "Accuracy by condition"), ("fig2_clip_length.png", "Accuracy by clip length"),
            ("fig3_layers.png", "Which XLS-R layer matters"), ("fig4_speaker_count.png", "More speakers beat more audio"),
            ("fig5_speaker_gap.png", "Seen vs unseen speakers"), ("fig6_confusion.png", "Confusion matrix"), ("fig7_fleurs.png", "FLEURS check")]
    present = [(ASSETS / f, c) for f, c in figs if (ASSETS / f).exists()]
    if present:
        st.markdown("#### Figures")
        cols = st.columns(2)
        for i, (p, cap) in enumerate(present):
            cols[i % 2].image(str(p), caption=cap)

# ------------------------------------------------------------------ how it works
with tab_how:
    st.subheader("From sound to language")
    st.graphviz_chart("""digraph { rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fillcolor="#EEF1FF", color="#5B6CFF", fontname="Helvetica", fontsize=11];
      a [label="Microphone\\nor file"]; b [label="16 kHz mono\\n3 s windows"]; c [label="Loudness\\nnormalisation"];
      d [label="XLS-R 300M\\n(frozen)\\nlayers 9·12·15·18"]; e [label="Mean + spread\\nover time"];
      f [label="Remove speaker\\ndirections"]; g [label="Linear\\nclassifier"]; h [label="Language\\nprobabilities"];
      a -> b -> c -> d -> e -> f -> g -> h }""")
    with st.expander("Why test on speakers the system has never heard?", expanded=True):
        st.write("A model can cheat by recognising a person's voice instead of their language. We keep training and test speakers completely "
                 "separate, and checked automatically that none is shared.")
    with st.expander("Why these layers of XLS-R?"):
        st.write("Middle layers hold the most language information: about 81% for one middle layer against 65% for the last layer, and 85% when "
                 "four layers are combined.")
    with st.expander("Why train with noise?"):
        st.write("We mix real background noise into the training speech and ask the model to give the same answer for the clean and the noisy "
                 "version. This added about 4 points at 10 dB noise.")
    with st.expander("What is speaker-subspace removal?"):
        st.write("We measure the directions along which different speakers of the same language differ and remove them from the representation. "
                 "The language information stays; the voice information shrinks. It improved accuracy on new speakers by about 1.7 points, on two datasets.")
    with st.expander("What we tried that did not help"):
        st.write("Speed changes on top of noise, mixing speakers' embeddings, a speaker-adversarial network, a language-family classifier, and "
                 "training on 1–2 second crops. We report these honestly in the paper.")

# ------------------------------------------------------------------ about
with tab_about:
    st.subheader("About this project")
    st.markdown(f"**{TITLE} for Hindi and Dravidian Languages Using Frozen Self-Supervised Representations**")
    st.write(f"{AUTHOR} · {PROGRAMME}")
    st.write(GUIDE)
    st.markdown("""**Data and models.** Kathbath speech corpus (training, validation, held-out-speaker tests), DEMAND noise recordings (noise split
    by environment, so test noise is never seen in training), FLEURS (independent check), XLS-R 300M (Meta AI). Please check each source's licence page.""")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Limitations (please read)**")
        st.markdown("""- 1-second clips are only about 70% accurate.
- Only five languages; other languages get forced into one of them.
- 20 test speakers per language, so accuracy numbers carry about ±3 points of uncertainty.
- The FLEURS check uses one training run and has no speaker labels.
- Kannada and Malayalam (about 81–82%) are the weakest.
- Accent detection is not included: the public dataset has no accent labels.
- A research prototype, not a production system.""")
    with c2:
        st.markdown("**Future work**")
        st.markdown("""- Fine-tuning the speech model instead of keeping it frozen.
- More speakers and more external datasets.
- An "other language" option and streaming input.
- Regional accent and dialect, with proper labels.
- A mobile app.""")

st.markdown(f"<div class='footer'>{AUTHOR} · {PROGRAMME}</div>", unsafe_allow_html=True)
