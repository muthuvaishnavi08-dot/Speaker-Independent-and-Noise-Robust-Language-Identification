# Speaker-Independent and Noise-Robust Language Identification Using Frozen Speech Representations

## Overview

This research project presents a speaker-independent language identification (LID) framework for Indian languages using frozen XLS-R speech representations and Speaker-Balanced Nuisance Attribute Projection (SB-NAP).

The framework investigates the suppression of speaker-specific information to improve language identification across unseen speakers, noisy environments and independent speech datasets without fine-tuning the pretrained speech encoder.

## Supported Languages

- Hindi
- Kannada
- Malayalam
- Tamil
- Telugu

## Key Features

- Frozen XLS-R 300M speech encoder.
- Speaker-Balanced Nuisance Attribute Projection.
- Speaker-disjoint training, validation and testing.
- Controlled noise evaluation at 20 dB and 10 dB SNR.
- Real-world noisy speech evaluation.
- Cross-corpus generalisation without retraining.
- Hyperparameter optimisation and ablation studies.
- Statistical significance analysis.
- Interactive Streamlit dashboard and microphone-based language identification.

## System Architecture

```mermaid
flowchart TD
    A[Input Speech Audio] --> B[Audio Preprocessing]
    B --> C[Frozen XLS-R 300M]
    C --> D[Hidden Layers 9, 12, 15, 18]
    D --> E[Mean and Standard Deviation Pooling]
    E --> F[8192-Dimensional Features]
    F --> G[Feature Standardisation]
    G --> H[Speaker-Balanced NAP]
    H --> I[Ridge Classifier]
    I --> J[Language Prediction]
```

## Datasets

| Dataset | Purpose |
|---|---|
| AI4Bharat Kathbath | Training, validation and speaker-independent testing |
| Google FLEURS | Independent cross-corpus evaluation |
| DEMAND | Environmental noise generation |

### Kathbath Dataset Distribution

| Split | Speech Segments | Speakers |
|---|---:|---:|
| Training | 70,645 | 334 |
| Validation | 13,120 | 55 |
| Unseen Clean Testing | 13,160 | 95 |
| Unseen Real Noisy Testing | 6,170 | 95 |
| Known-Speaker Testing | 10,775 | 79 |
| Total | 113,870 | — |

Training, validation and unseen-speaker testing partitions are speaker-disjoint. Known-speaker testing intentionally uses familiar speakers with different recordings.

### FLEURS Cross-Corpus Dataset

| Language | Test Recordings |
|---|---:|
| Hindi | 418 |
| Kannada | 837 |
| Malayalam | 958 |
| Tamil | 591 |
| Telugu | 472 |
| Total | 3,276 |

FLEURS is used exclusively for external evaluation without classifier retraining or target-domain adaptation.

## Proposed Methodology

The proposed framework extracts multilingual speech representations using a frozen XLS-R encoder. Mean and standard deviation pooling are applied to selected hidden layers to obtain fixed-dimensional speech embeddings.

Speaker-Balanced NAP estimates nuisance directions from within-language speaker residuals while accounting for unequal speaker populations across languages.

Singular Value Decomposition (SVD) is applied to the weighted speaker residuals to identify the dominant nuisance directions. The selected directions are removed before classification using a Ridge classifier.

## Model Configuration

| Parameter | Configuration |
|---|---|
| Pretrained Model | facebook/wav2vec2-xls-r-300m |
| Encoder Parameters | Approximately 315.4 million |
| Trainable Encoder Parameters | 0 |
| Transformer Layers | 24 |
| Selected Hidden Layers | 9, 12, 15, 18 |
| Hidden Dimension | 1,024 |
| Sampling Rate | 16 kHz |
| Segment Duration | 3 seconds |
| Pooling | Mean and Standard Deviation |
| Feature Dimension | 8,192 |
| Feature Normalisation | StandardScaler |
| Projection Method | Speaker-Balanced NAP |
| Projection Rank | 128 |
| Projection Strength | 1.0 |
| Classifier | RidgeClassifier |
| Ridge Alpha | 10,000 |
| Solver | LSQR |
| Maximum Iterations | 1,000 |
| Tolerance | 0.0001 |
| Class Weight | Balanced |
| Random Seed | 42 |

## Experimental Models

| Model | Description |
|---|---|
| E01 | Frozen XLS-R + Ridge Classifier |
| E02 | Frozen XLS-R + Conventional NAP + Ridge Classifier |
| E03 | Frozen XLS-R + Speaker-Balanced NAP + Ridge Classifier |

## Experimental Results

### Kathbath Evaluation

All results are reported as accuracy percentages.

| Testing Condition | Baseline | Conventional NAP | Proposed SB-NAP |
|---|---:|---:|---:|
| Unseen Clean | 87.99 | 88.71 | **89.12** |
| 20 dB SNR | 88.09 | 88.47 | **88.76** |
| 10 dB SNR | 84.07 | **84.56** | 84.51 |
| Real Noisy | 85.19 | 86.21 | **86.79** |
| Known Speakers | **99.12** | 98.95 | 98.96 |

The proposed approach improves absolute accuracy over the baseline across all four unseen-speaker testing conditions.

### FLEURS Cross-Corpus Evaluation

| Metric | Baseline | Conventional NAP | Proposed SB-NAP |
|---|---:|---:|---:|
| Accuracy | 88.77% | 89.90% | **90.05%** |
| Balanced Accuracy | 89.15% | 90.20% | **90.43%** |
| Macro-F1 | 88.64% | 89.70% | **89.80%** |

The proposed model achieves 90.05% cross-corpus accuracy without retraining on FLEURS.

### Speaker Information Suppression

| Method | Speaker Probe Accuracy |
|---|---:|
| Baseline | 99.42% |
| Conventional NAP | 97.75% |
| Speaker-Balanced NAP | 97.60% |

The proposed method reduces measured speaker recoverability by approximately 1.82 percentage points. However, complete speaker invariance is not achieved.

## Noise Evaluation

The framework is evaluated under the following conditions:

- Clean speech.
- Artificial environmental noise at 20 dB SNR.
- Artificial environmental noise at 10 dB SNR.
- Naturally occurring real-world background noise.

The DEMAND noise dataset is partitioned into separate environmental groups for training, validation and testing. The final research classifiers are trained on clean speech embeddings.

Paired-condition evaluation uses the same underlying speech segments across clean and artificial noise conditions.

## Research Contributions

- Investigation of speaker-balanced nuisance suppression in frozen multilingual speech representations.
- Speaker-disjoint evaluation across clean and noisy speech.
- Reduction of selected embedding dimensions from 16,384 to 8,192.
- Rank-matched and energy-matched projection control experiments.
- Ridge regularisation and nuisance projection rank analysis.
- Independent cross-corpus evaluation without target-domain adaptation.
- Speaker identification probes to quantify residual speaker information.
- Paired bootstrap statistical analysis with 10,000 repetitions.

## Repository Structure

The planned repository organisation is:

```text
Speaker-Independent-and-Noise-Robust-Language-Identification/
│
├── experiments/
│   ├── program1/
│   ├── program2/
│   ├── program3/
│   ├── program4/
│   ├── program5/
│   ├── program6/
│   └── program7/
│
├── notebooks/
├── datasets/
├── results/
├── figures/
├── checkpoints/
│
├── demo/
│   ├── original/
│   └── updated/
│       ├── streamlit_app.py
│       ├── lid_core.py
│       ├── legacy_core.py
│       ├── setup_models.py
│       ├── diagnose_recordings.py
│       └── requirements.txt
│
├── docs/
│   ├── Indic_LID_Research_Report.pdf
│   └── Indic_LID_Research_Graphs.pdf
│
├── README.md
└── .gitignore
```

The original experiment programs are retained separately from the final research methodology.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- NumPy
- Pandas
- SciPy
- Librosa
- SoundFile
- Streamlit
- Matplotlib
- Kaggle
- WebRTC Voice Activity Detection

## Installation

Python 3.12 is recommended for the local demonstration.

Navigate to the updated demo directory after cloning the repository:

```bash
cd demo/updated
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```cmd
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For compatibility with the local demonstration environment, the following numerical library versions can be used:

```bash
python -m pip install numpy==1.26.4 pandas==2.2.3 scipy==1.15.3 scikit-learn==1.6.1
```

Verify dependency compatibility:

```bash
python -m pip check
```

## Model Setup

The final research checkpoint archive is intended to be distributed separately through GitHub Releases.

Place `lpssp_FINAL_RESEARCH.zip` inside the updated demo directory without extracting it manually.

Run:

```bash
python setup_models.py
```

The setup script extracts the trained classifiers, standardisation parameters and nuisance projection bases required for inference.

The pretrained XLS-R encoder is downloaded during initial model loading.

## Running the Application

```bash
python -m streamlit run streamlit_app.py
```

The application provides:

- Microphone-based language identification.
- Audio file upload.
- Baseline and proposed model comparisons.
- Language prediction scores.
- Speech window analysis.
- Research performance dashboard.
- Noise robustness results.
- Cross-corpus evaluation results.
- Auxiliary unsupported-language detection.

The updated demonstration uses Whisper Small as an auxiliary language detector for unsupported languages. This component is separate from the evaluated research methodology.

## Statistical Analysis

Paired bootstrap analysis is performed to evaluate performance differences between the baseline, conventional NAP and proposed SB-NAP models.

The FLEURS evaluation demonstrates statistically significant improvement over the baseline under the selected utterance-cluster bootstrap analysis.

However, statistically significant superiority over conventional NAP has not been established. Kathbath comparisons do not remain significant after Holm multiple-comparison correction.

## Limitations

- The research classifier supports only five Indian languages.
- Complete speaker invariance is not achieved.
- Controlled noise evaluation is limited to 20 dB and 10 dB SNR.
- Code-mixed speech has not been systematically evaluated.
- The pretrained speech encoder remains computationally demanding.
- FLEURS speaker identifiers are unavailable for independent speaker-disjoint verification.
- Live microphone accuracy and unsupported-language rejection require further controlled evaluation.
- Higher absolute noisy-test accuracy does not necessarily imply reduced sensitivity to noise.
- Statistical superiority over conventional NAP remains unestablished.

## Future Work

- Extend language coverage to additional Indian languages.
- Improve speaker information suppression.
- Evaluate severe noise conditions.
- Investigate code-mixed language identification.
- Develop calibrated open-set language recognition.
- Explore lightweight speech encoders for edge deployment.
- Conduct larger real-world microphone evaluations.

## Dataset and Model Resources

- Kathbath: https://github.com/AI4Bharat/IndicSUPERB
- FLEURS: https://huggingface.co/datasets/google/fleurs
- DEMAND: https://zenodo.org/records/1227121
- XLS-R: https://huggingface.co/facebook/wav2vec2-xls-r-300m

Raw datasets and pretrained encoder weights are not distributed directly through this repository. Users should obtain them from their respective official sources and comply with applicable licences.

## Research Documentation

The repository is intended to include the following supporting documents:

- Complete Research Report
- Experimental Performance Graphs
- Research Notebooks
- Model Configuration
- Hyperparameter Analysis
- Statistical Evaluation Results

## Citation

If you use this project in your research, please cite:

**Speaker-Independent and Noise-Robust Language Identification Using Frozen Speech Representations**

Publication and author details will be updated upon publication.

## Acknowledgements

We acknowledge AI4Bharat, Google Research, the DEMAND dataset contributors, Meta AI, Hugging Face and the open-source machine learning community for providing the datasets, pretrained models and tools used in this research.

## License

Project licensing will be specified after confirming the applicable institutional, source-code, model and dataset redistribution requirements.
