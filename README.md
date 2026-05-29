# Note Checker 💵

A Streamlit web app that detects whether a currency note is **Real** or **Fake**
using OpenCV-based feature extraction and a scikit-learn machine learning model.

## Features

- Upload an image of a currency note via a clean Streamlit UI
- OpenCV preprocessing (resize, denoise, color-space conversion)
- Feature extraction: HSV color histogram + Canny edge histogram + intensity stats
- Random Forest classifier trained on your own dataset
- Clear **Real / Fake** result with a confidence score

## Project structure

```
note-checker/
├── app.py              # Streamlit app
├── train_model.py      # Trains and saves model.pkl
├── requirements.txt
├── README.md
├── model.pkl           # Created after training
└── dataset/
    ├── real/           # Real note images (.jpg/.png/...)
    └── fake/           # Fake note images (.jpg/.png/...)
```

## Setup

```bash
pip install -r requirements.txt
```

## 1. Prepare the dataset

Place training images into:

- `dataset/real/` — genuine note photos
- `dataset/fake/` — fake / counterfeit note photos

A few dozen images per class is enough to get started; more is better.

## 2. Train the model

```bash
python train_model.py
```

This prints test accuracy + a classification report and writes `model.pkl`.

## 3. Run the app

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually http://localhost:8501), upload a note
image, and the app will display **REAL** or **FAKE** along with a confidence
percentage.

## How it works

1. **Preprocessing** (`app.py:preprocess_image`) — resize to 128×128 and apply
   a Gaussian blur to reduce noise.
2. **Feature extraction** (`app.py:extract_features`) — combines:
   - 8×8×8 HSV color histogram (normalized)
   - 16-bin Canny edge histogram
   - Grayscale intensity stats (mean, std, median, edge mean)
3. **Model** — `RandomForestClassifier` (200 trees) from scikit-learn.
4. **Prediction** — the app loads `model.pkl`, runs the same feature pipeline
   on the uploaded image, and returns the predicted class + probability.

## Notes

- This is a baseline approach. For higher accuracy, collect more data and
  consider a CNN (e.g. transfer learning with MobileNet / ResNet).
- The "real vs fake" decision depends heavily on dataset quality — use
  high-resolution, well-lit images that resemble what users will upload.
