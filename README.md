# ImageClass

A six-class natural-scene image classifier built with a compact CNN, served through a FastAPI backend and a monochrome HTML/CSS/JS interface.

**Classes:** buildings · forest · glacier · mountain · sea · street

![ImageClass web interface — upload and prediction result](assets/ui-demo.png)

---

## Table of contents

- [Overview](#overview)
- [Results](#results)
- [Model](#model)
- [Dataset](#dataset)
- [Web interface](#web-interface)
- [Quick start](#quick-start)
- [Python usage](#python-usage)
- [Training notebook](#training-notebook)
- [Predictions CSV](#predictions-csv)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Author](#author)
- [Acknowledgements](#acknowledgements)

---

## Overview

ImageClass classifies a photo into one of six natural-scene categories using a small convolutional neural network trained from scratch. The repository includes the trained model, the training notebook, a prediction CSV, and a local web app.

| | |
|---|---|
| **Task** | 6-class single-label image classification |
| **Input** | RGB image, resized to 180 × 180, scaled to 0–1 |
| **Model** | Sequential CNN, **453,574 parameters** |
| **Test accuracy** | **86.97%** on 3,000 held-out images |
| **Inference** | ~90–230 ms per image on CPU |
| **Backend** | FastAPI + Uvicorn |
| **Frontend** | Vanilla HTML, CSS, JavaScript (no build step) |
| **Framework** | TensorFlow 2.16+ / Keras 3 |

The design is deliberately small: three convolution blocks, global average pooling, and a dense head. There is no pretrained backbone, no batch normalization, and no data augmentation.

---

## Results

Measured by evaluating the committed `Model.keras` on the 3,000-image `img_test` split (these numbers match the notebook output).

| Metric | Value |
|---|---|
| Test accuracy | **0.8697** |
| Test loss | 0.3716 |
| Validation accuracy | 0.8721 |
| Validation loss | 0.3765 |

### Per-class performance (test set)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| buildings | 0.906 | 0.799 | 0.849 | 437 |
| forest | 0.963 | 0.985 | 0.974 | 474 |
| glacier | 0.866 | 0.772 | 0.816 | 553 |
| mountain | 0.800 | 0.844 | 0.821 | 525 |
| sea | 0.852 | 0.914 | 0.882 | 510 |
| street | 0.853 | 0.912 | 0.881 | 501 |
| **Macro avg** | **0.873** | **0.871** | **0.871** | **3,000** |

**What the model gets wrong:** most errors are between visually similar pairs. Glacier and mountain are confused in both directions (77 + 52 images), and buildings and street swap 96 times. Forest is the strongest class (98.5% recall); buildings and glacier have the weakest recall.

<details>
<summary><strong>Confusion matrix (rows = true, columns = predicted)</strong></summary>

| true \ pred | buildings | forest | glacier | mountain | sea | street |
|---|---:|---:|---:|---:|---:|---:|
| **buildings** | 349 | 4 | 2 | 5 | 9 | 68 |
| **forest** | 1 | 467 | 0 | 2 | 2 | 2 |
| **glacier** | 1 | 3 | 427 | 77 | 41 | 4 |
| **mountain** | 1 | 2 | 52 | 443 | 25 | 2 |
| **sea** | 5 | 5 | 11 | 20 | 466 | 3 |
| **street** | 28 | 4 | 1 | 7 | 4 | 457 |

</details>

---

## Model

A from-scratch `Sequential` CNN saved as `Model.keras` with Keras 3.15.1.

### Architecture

| Layer | Configuration | Output shape | Parameters |
|---|---|---|---:|
| Input | RGB, scaled to 0–1 | 180 × 180 × 3 | – |
| Conv2D | 64 filters, 3 × 3, valid, ReLU | 178 × 178 × 64 | 1,792 |
| MaxPooling2D | 2 × 2 | 89 × 89 × 64 | – |
| Conv2D | 128 filters, 3 × 3, valid, ReLU | 87 × 87 × 128 | 73,856 |
| MaxPooling2D | 2 × 2 | 43 × 43 × 128 | – |
| Conv2D | 256 filters, 3 × 3, valid, ReLU | 41 × 41 × 256 | 295,168 |
| MaxPooling2D | 2 × 2 | 20 × 20 × 256 | – |
| GlobalAveragePooling2D | – | 256 | – |
| Dense | 128 units, ReLU | 128 | 32,896 |
| Dense | 256 units, ReLU | 256 | 33,024 |
| Dense | 64 units, ReLU | 64 | 16,448 |
| Dropout | rate 0.3 | 64 | – |
| Dense | 6 units, softmax | 6 | 390 |

**Total trainable parameters:** 453,574 ≈ 1.8 MB in float32. The 5.5 MB `.keras` file also stores Adam optimizer state; load with `compile=False` for inference.

Parameter notes:

- The convolution stack keeps spatial padding `valid`, so each block loses 2 pixels before pooling.
- Global average pooling reduces 20 × 20 × 256 to a 256-vector without a large flatten layer.
- The dense head grows from 128 to 256 before shrinking to 64 — an unusual but valid choice; it adds capacity after pooling.

### Preprocessing contract

The model has **no normalization layer inside it**. Inputs must be prepared exactly as in training:

1. Open as RGB.
2. Resize to **180 × 180** with bilinear sampling.
3. Convert to `float32` and divide by **255**.
4. Add a batch dimension → `(1, 180, 180, 3)`.

The FastAPI backend does this in `UI/app.py`.

### Training configuration

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate `1e-3` |
| Loss | `sparse_categorical_crossentropy` |
| Metric | `accuracy` |
| Batch size | 32 |
| Epochs | up to 100, early stopping |
| Early stopping | monitor `val_loss`, patience 5, restore best weights |
| Validation split | 20% of `img_train`, seed 42 |
| Augmentation | none |
| Normalization | `Rescaling(1/255)` outside the model |
| Keras version | 3.15.1 |
| JIT compile | enabled |

### Class mapping

Folder names are sorted alphabetically by `image_dataset_from_directory`, so class indices are:

| Index | Class |
|---:|---|
| 0 | buildings |
| 1 | forest |
| 2 | glacier |
| 3 | mountain |
| 4 | sea |
| 5 | street |

---

## Dataset

The project uses the public **Intel Image Classification** dataset from Kaggle:

<https://www.kaggle.com/datasets/puneet6060/intel-image-classification>

It contains 150 × 150 RGB JPG images of natural scenes in six classes.

| Class | Train | Test |
|---|---:|---:|
| buildings | 2,191 | 437 |
| forest | 2,271 | 474 |
| glacier | 2,404 | 553 |
| mountain | 2,512 | 525 |
| sea | 2,274 | 510 |
| street | 2,382 | 501 |
| **Total** | **14,034** | **3,000** |

There are also **7,301 unlabeled images** in `img_pred/`, used to produce `ImgClass_Predictions.csv`.

### Expected layout

```text
ImageClass/
├── img_train/
│   ├── buildings/
│   ├── forest/
│   ├── glacier/
│   ├── mountain/
│   ├── sea/
│   └── street/
├── img_test/
│   └── ...same six classes...
└── img_pred/          # flat folder, no labels
```

> **The dataset archive is not committed to this repository.** It is 347 MB, above GitHub's 100 MB file limit. Download it from Kaggle and unzip it at the project root as `ImageClass/`. The web UI still runs without it — six sample images are bundled in `UI/static/samples/` — but evaluation and batch prediction need the dataset.

---

## Web interface

The UI is a single page with drag-and-drop upload, live prediction, per-class confidence bars, and session history. It uses a strict white / grey / black palette, flat surfaces, rectangular buttons, and no gradients.

![ImageClass home screen](assets/ui-home.png)

### Features

- Drag-and-drop, file picker, or clipboard paste
- Client and server validation (JPG, PNG, WebP, BMP · 10 MB max)
- Six one-click sample images
- Top prediction plus animated probabilities for all six classes
- Session history with thumbnails
- Live model status from `/api/health`
- Smooth scrolling, scroll reveals, animated dot background
- `prefers-reduced-motion` support

### API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Single-page UI |
| `GET` | `/api/health` | Model status, class list, input size, engine version |
| `POST` | `/api/predict` | Multipart image upload (`file`), ranked probabilities |

Example:

```bash
curl -X POST -F "file=@UI/static/samples/mountain-01.jpg" \
  http://127.0.0.1:8000/api/predict
```

```json
{
  "top": { "class": "mountain", "probability": 0.942792 },
  "predictions": [
    { "class": "mountain", "probability": 0.942792 },
    { "class": "sea", "probability": 0.03309 },
    { "class": "glacier", "probability": 0.022799 }
  ],
  "took_ms": 97.0,
  "image": { "filename": "mountain-01.jpg", "bytes": 20317 }
}
```

---

## Quick start

### Run the web app

```bash
git clone https://github.com/Lavish09-Mehra/ImageClass_model.git
cd ImageClass_model

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r UI/requirements.txt

cd UI
uvicorn app:app --reload
```

Open **<http://127.0.0.1:8000>**. The server loads `../Model.keras` at startup; `/api/health` confirms that the engine is online.

> TensorFlow is a large dependency (~300 MB download). Startup takes a few seconds the first time.

### Model-only setup

```bash
pip install tensorflow pillow numpy
```

---

## Python usage

### Predict one image

```python
import numpy as np
import keras
from PIL import Image

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

model = keras.models.load_model("Model.keras", compile=False)

def predict(path: str) -> tuple[str, float]:
    img = Image.open(path).convert("RGB").resize((180, 180), Image.Resampling.BILINEAR)
    x = np.asarray(img, dtype="float32")[None, ...] / 255.0
    probs = model.predict(x, verbose=0)[0]
    index = int(np.argmax(probs))
    return CLASS_NAMES[index], float(probs[index])

label, confidence = predict("UI/static/samples/mountain-01.jpg")
print(f"{label} ({confidence:.1%})")
```

### Predict a folder

```python
import numpy as np
import keras
from keras.utils import image_dataset_from_directory

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
model = keras.models.load_model("Model.keras", compile=False)

ds = image_dataset_from_directory(
    "ImageClass/img_pred",
    image_size=(180, 180),
    batch_size=32,
    shuffle=False,
    labels=None,  # flat folder, no class subdirectories
)
paths = ds.file_paths

probs = model.predict(ds.map(lambda x: x / 255.0), verbose=1)
preds = [CLASS_NAMES[i] for i in np.argmax(probs, axis=1)]

for path, label in zip(paths, preds):
    print(path.rsplit("/", 1)[-1], "->", label)
```

### Evaluate on the test set

```python
import keras
from keras.utils import image_dataset_from_directory

model = keras.models.load_model("Model.keras")
test_ds = image_dataset_from_directory(
    "ImageClass/img_test",
    image_size=(180, 180),
    batch_size=32,
    shuffle=False,
)
test_ds = test_ds.map(lambda images, labels: (images / 255.0, labels))

loss, accuracy = model.evaluate(test_ds)
print(f"Test accuracy: {accuracy:.2%} | loss: {loss:.4f}")
```

---

## Training notebook

`ImageClass.ipynb` is the original Colab notebook. It:

1. Mounts Google Drive and unzips the dataset to `/content/ImageClass`.
2. Loads 80% of `img_train` for training and 20% for validation (`seed=42`).
3. Applies `Rescaling(1/255)`.
4. Defines and trains the CNN for up to 100 epochs with early stopping.
5. Evaluates on validation and on the 3,000-image test set.
6. Runs inference over `img_pred` and writes `ImgClass_Predictions.csv`.

Its saved outputs include the metrics shown in [Results](#results).

---

## Predictions CSV

`ImgClass_Predictions.csv` contains one row per unlabeled image:

```csv
image,predicted_class
10004.jpg,buildings
10005.jpg,mountain
10012.jpg,street
...
```

Coverage: 7,301 images — every file in `img_pred/` exactly once. Distribution:

| Class | Predictions |
|---|---:|
| buildings | 1,071 |
| forest | 1,184 |
| glacier | 1,073 |
| mountain | 1,407 |
| sea | 1,234 |
| street | 1,332 |
| **Total** | **7,301** |

---

## Project structure

```text
ImageClass_model/
├── Model.keras                 # Trained model (Keras 3)
├── ImageClass.ipynb            # Training / evaluation notebook
├── ImgClass_Predictions.csv    # Predictions for img_pred (7,301 rows)
├── README.md
├── assets/                     # README screenshots
│   ├── ui-home.png
│   └── ui-demo.png
└── UI/
    ├── app.py                  # FastAPI backend + prediction API
    ├── index.html              # Single-page interface
    ├── requirements.txt
    └── static/
        ├── style.css           # White / grey / black theme
        ├── script.js           # Upload, prediction, bars, history
        └── samples/            # One sample image per class
```

---

## Limitations

- **Upscaling:** dataset images are 150 × 150, but the model consumes 180 × 180, so training and inference upscale them. Native-resolution training may improve sharpness-sensitive classes.
- **No augmentation:** flips, crops, and color jitter could improve robustness.
- **Confusion between neighbours:** glacier ↔ mountain and buildings ↔ street account for most errors.
- **Uncalibrated confidence:** softmax probabilities are not calibrated; a 94% score is a ranking signal, not a guaranteed probability.
- **Small model:** no pretrained features. A transfer-learning backbone would likely add several accuracy points.
- **CPU only:** inference is fast enough for a local demo but has not been optimized or exported.

---

## Roadmap

- Add data augmentation and retrain at 150 × 150.
- Try transfer learning (MobileNetV2 / EfficientNetB0) and compare against the baseline.
- Calibrate probabilities with temperature scaling.
- Add `pytest` coverage for preprocessing, API validation, and model loading.
- Export to TensorFlow Lite / ONNX for portable inference.
- Add a Dockerfile and GitHub Actions checks.

---

## Author

**Lavish Mehra**

- GitHub: <https://github.com/Lavish09-Mehra>
- LinkedIn: <https://www.linkedin.com/in/lavish09dev>
- Email: <lavishjee247@gmail.com>

---

## Acknowledgements

- **Intel Image Classification** dataset, published on Kaggle by `puneet6060`. The dataset retains its original terms of use.
- [Keras](https://keras.io/) and [TensorFlow](https://www.tensorflow.org/) for training.
- [FastAPI](https://fastapi.tiangolo.com/) and [Uvicorn](https://www.uvicorn.org/) for serving.
