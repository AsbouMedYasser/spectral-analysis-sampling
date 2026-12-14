# spectral-analysis-sampling
Python demonstration of sampling, aliasing and signal reconstruction with FFT verification.
# Spectral Analysis and Sampling (DSP, TD-02)

An educational Python script about sampling, spectral aliasing and
reconstruction. Comments and output are in French.

## Features
- Theoretical spectra of original, sampled and filtered signals
- Automatic Nyquist-Shannon (aliasing) diagnostic
- Ideal low-pass filter reconstruction
- Time-domain comparison of x(t), x[n] and y(t)
- FFT check against the theoretical spectral lines
- Four preconfigured exercises and a console summary

## Installation
```bash
pip install numpy matplotlib
```

## Usage
```bash
python Projet_TDS.py
```
Close each plot window to continue. To save the figures as PNG files, set
`DOSSIER_EXPORT = "figures_td02"` in the script.

## Authors
- [@AsbouMedYasser](https://github.com/AsbouMedYasser)
- [@anasmaazil](https://github.com/anasmaazil)
- [@diaesebaielfassi](https://github.com/diaesebaielfassi)
