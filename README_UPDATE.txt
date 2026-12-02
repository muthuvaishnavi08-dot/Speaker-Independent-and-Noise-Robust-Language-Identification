Translation + visual design update for Clid_demo
=================================================
1. Copy ALL THREE .py files into your Clid_demo folder (next to lid_core.py), replacing streamlit_app.py:
     streamlit_app.py     (your app, updated)
     translate_core.py    (speech -> text -> English)
     ui_visuals.py        (spectrogram, confidence ring, language radar, step tracker, timeline strip)
2. Install the one new package, with the same Python that runs the app:
     python -m pip install deep-translator
   (transformers, torch and Pillow are already installed.)
3. Run:
     python -m streamlit run streamlit_app.py

What is new
- Header with a moving sound-bar graphic and four result tiles taken from your Results tab.
- A step tracker: Give speech > Your recording > Result > In English.
- A spectrogram under the waveform.
- Result card with a confidence ring, a row of the five scripts (the detected one lights up),
  a "language fingerprint" radar chart and a coloured language-over-time strip.
- Step 4: speech written in the original script and in English, side by side, with copy and download.
- Styled metric cards and buttons. Works in light and dark themes. Animations switch off if the
  computer is set to reduce motion.
