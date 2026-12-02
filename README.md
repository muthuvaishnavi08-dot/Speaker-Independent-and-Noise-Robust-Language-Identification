# Language Identification demo (Streamlit)

Speaker-independent, noise-robust language identification for Hindi, Kannada, Malayalam, Tamil and Telugu
(frozen XLS-R 300M + noise-aware training + speaker-subspace removal).

## 1. Folder layout
```
streamlit_demo/
  streamlit_app.py      the app
  lid_core.py           audio + model code (tested separately)
  requirements.txt
  .streamlit/config.toml
  models/               <- put the trained files here (see step 3)
  assets/               <- optional: figures from 14_make_figures.py (fig1_*.png ... fig7_*.png)
```

## 2. Install (Python 3.10+)
```
python -m venv venv
venv\Scripts\activate          (Windows)    or    source venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
```

## 3. Copy the trained files into `models/`
From the `final3` folder of your Step 28 notebook output (Kaggle -> Output tab -> download):
- `head_noise_cons_nap.pt`  (final system, about 3.4 MB)  **required**
- `standardization.npz`     (about 66 KB)                 **required**
- `head_base.pt`            (clean-training baseline)     optional, enables the "Compare both" view

## 4. Run
```
streamlit run streamlit_app.py
```
A page opens at http://localhost:8501. **The first start downloads the XLS-R model (about 1.2 GB) and needs internet;
afterwards it works offline.** Loading takes a minute; each analysis takes a few seconds on a laptop CPU.

## 5. Check before the presentation
- Test one phone recording per language, a file upload, a 1-2 second clip, and the Noise lab (white noise, 10 dB).
- The comparison view ("Compare both") shows where the final system differs from the baseline most: short and noisy clips.
- Have a backup: a screen recording of the app working, in case the venue's wifi or microphone fails.
- Allow microphone access in the browser. Chrome or Edge work best.

## Interface test without the model
`LID_MOCK=1 streamlit run streamlit_app.py` runs the interface with random numbers (a red banner says so). Never use it for a demo.

## Wrong language? Other languages? (read this before the demo)
The classifier knows exactly five languages and must always answer with one of them, so a sixth language (or English, music,
silence) is forced into the nearest class. Two features in this version reduce the problem:
- **Trim silence** (sidebar, on by default): the model was trained on speech, so silence and room noise are removed before analysis.
- **Open-set guard** (sidebar): an independent pretrained system (VoxLingua107, 107 languages) can say "this sounds like English -
  not one of the five". It needs `pip install speechbrain` and downloads about 100 MB on first use.
- If the top two languages are close, the app says **Not sure** instead of guessing.
The thresholds are heuristics. For a demo: speak 5-8 seconds of natural sentences in a quiet room, ideally with a headset microphone.
To test your own voice systematically: `python diagnose_recordings.py --folder my_recordings` (see the file header).

## Troubleshooting
- *"Model files not found"*: check the file names in `models/`.
- *Microphone widget missing*: `pip install -U streamlit` (needs 1.40 or newer), or use Upload.
- *Slow first start*: the 1.2 GB model download. Later starts are fast.
- *Out of memory on a small laptop*: close other programs; recordings are capped at 12 analysis windows.
