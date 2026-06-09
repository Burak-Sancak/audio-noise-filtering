# Audio Noise Filtering

Classical signal processing pipeline for audio noise reduction applied to 549 audio file pairs.

## Methods

| Method | Description |
|---|---|
| Butterworth Low-Pass | 6th-order, 4000 Hz cutoff |
| Butterworth Band-Stop | 4th-order, FFT-detected noise band |
| Spectral Subtraction | STFT-based, Hann window, 1024-point |

Best-performing method selected automatically per file based on SNR.

## Results

- 549 audio file pairs processed
- 78% average MSE reduction
- SNR improvement in 82% of files (451/549)
- No ML libraries or pre-built noise reduction functions used

## Usage

```bash
pip install numpy scipy matplotlib librosa
python ses_filtreleme.py
```

Place `original/` and `noisy/` folders in the same directory before running.

## Course

Signals and Systems — Sakarya Uygulamalı Bilimler Üniversitesi