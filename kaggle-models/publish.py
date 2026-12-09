"""Stage Kaggle Models (metadata + weight files) for `kaggle models create` / `kaggle models instances create`.

Usage (from the repo root):  .venv/bin/python kaggle-models/publish.py <staging_dir> <landmarks_logreg.json>
Model weights are not stored in git (see .gitignore); they come from each notebook's outputs/ folder.
"""
import json, shutil, sys, pathlib

OWNER = 'nurmukhammedernestov'
stage = pathlib.Path(sys.argv[1]); logreg_json = pathlib.Path(sys.argv[2])
VERSIONS = 'Trained with TensorFlow 2.22 / Keras 3.16, scikit-learn 1.9.1, MediaPipe 1.3.0.'

SIGN_DESC = f"""# Model Summary
Recognises 8 static sign-language letters (**A, B, C, D, E, F, K, L**) from a photo of one hand. Two variations:

| Variation | Input | Approach | Random split | Train webcam → test phone |
|---|---|---|---|---|
| `landmarks-logreg` | 21 MediaPipe hand landmarks | logistic regression | 99.1% | **100%** |
| `efficientnetb0` | 224×224 RGB image | EfficientNetB0 fine-tuned | 98.3% | 70.6% |

**Use `landmarks-logreg`**: it ignores background and lighting, so it transfers to new cameras; the CNN partly learned the webcam scene.

# Model Characteristics
- `landmarks-logreg`: StandardScaler + LogisticRegression on 63 normalised landmark coordinates. Ships as a scikit-learn pipeline (`.joblib`) and as plain JSON weights (numpy only).
- `efficientnetb0`: ImageNet EfficientNetB0, augmentation (rotation, zoom, shift, contrast, brightness), head training then fine-tuning of the top 40 layers.

# Data Overview
775 photos of my own hand: 673 webcam frames (224×224) and 102 phone photos. Images: [letters-more-classes](https://www.kaggle.com/datasets/{OWNER}/letters-more-classes); landmarks: [sign-language-hand-landmarks](https://www.kaggle.com/datasets/{OWNER}/sign-language-hand-landmarks).

# Evaluation Results
- Random stratified 70/15/15 split: optimistic, because consecutive webcam frames are near-duplicates.
- **Train on webcam frames, test on phone photos** (different camera and session): the honest number.

Limitations: one signer, similar backgrounds, 8 letters only. Not tested on other people's hands.

Notebooks: [sign-lang](https://www.kaggle.com/code/{OWNER}/sign-lang), [sign-lang-landmarks](https://www.kaggle.com/code/{OWNER}/sign-lang-landmarks).
"""

LUNG_DESC = f"""# Model Summary
Predicts the probability of **pneumonia** from a paediatric chest X-ray (EfficientNetB0 fine-tuned on the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset).

# Model Characteristics
- ImageNet EfficientNetB0, mild augmentation (no flips), class weights for the 1 : 3 normal : pneumonia imbalance.
- Two-stage training (head, then top 40 layers), early stopping on a **patient-level** validation split.
- Input: 224×224, grayscale repeated to 3 channels, pixel values 0–255. Output: one sigmoid, P(pneumonia).
- Decision threshold **0.424**, chosen on validation (Youden's J), stored in `lung_check_config.json`.

# Data Overview
5,856 X-rays (children aged 1–5, one hospital). Training uses `train/` + `val/`; evaluation uses the official `test/` folder (624 images, separate patients).

# Evaluation Results (official test set)
| ROC AUC | Accuracy | Sensitivity | Specificity |
|---|---|---|---|
| 0.956 | 83.5% | 99.0% | 57.7% |

The model almost never misses pneumonia but flags many healthy X-rays: the test images were collected separately and differ from training. Grad-CAM shows it often looks at the chest edges, not only the lungs.

**Not a medical device.** Learning project only. Notebook: [lung-check](https://www.kaggle.com/code/{OWNER}/lung-check).
"""

SIGN_LR_USAGE = f"""# Model Format
- `landmarks_logreg.json`: scaler mean/scale, coefficients, intercepts and class names (works with numpy only).
- `sign_lang_landmarks.joblib`: the same model as a scikit-learn pipeline, `{{'model': pipeline, 'class_names': [...]}}` (needs scikit-learn 1.9).

# Training Data
[sign-language-hand-landmarks](https://www.kaggle.com/datasets/{OWNER}/sign-language-hand-landmarks): 775 rows, 8 letters.

# Model Inputs
The 21 **world** landmarks from MediaPipe Hand Landmarker (`result.hand_world_landmarks[0]`), as a (21, 3) array. Normalise: subtract the wrist (point 0), divide by the length of wrist → middle-finger MCP (point 9), flatten to 63 values.

# Model Outputs
8 scores, one per letter in `class_names` order (`A B C D E F K L`); the argmax is the prediction. `predict_proba` of the pipeline gives probabilities.

# Model Usage
```python
import json, numpy as np, kagglehub
path = kagglehub.model_download('{OWNER}/sign-language-letters/scikitLearn/landmarks-logreg')
w = json.load(open(f'{{path}}/landmarks_logreg.json'))

def predict(world_landmarks):              # (21, 3) array from MediaPipe
    p = np.asarray(world_landmarks, dtype=float)
    p = p - p[0]
    p = p / np.linalg.norm(p[9])
    z = ((p.ravel() - w['scaler_mean']) / w['scaler_scale']) @ np.array(w['coef']).T + w['intercept']
    return w['class_names'][int(z.argmax())]
```
Get the landmarks with MediaPipe (`pip install mediapipe`, model file `hand_landmarker.task` from Google). Load photos with `PIL.ImageOps.exif_transpose` so phone photos are upright.

# Fine-tuning
Retrain in seconds on new landmark rows (e.g. more signers) with `StandardScaler` + `LogisticRegression(max_iter=5000)`.

# Changelog
v1: trained on all 775 images. {VERSIONS}
"""

SIGN_CNN_USAGE = f"""# Model Format
`sign_lang_model.keras` (Keras 3) and `labels.json` (class order).

# Training Data
[letters-more-classes](https://www.kaggle.com/datasets/{OWNER}/letters-more-classes): 775 photos, stratified 70/15/15 split.

# Model Inputs
RGB image resized/centre-cropped to 224×224, **raw 0–255 values** (EfficientNet normalises internally), shape (batch, 224, 224, 3).

# Model Outputs
Softmax over 8 letters in `labels.json` order.

# Model Usage
```python
import json, numpy as np, keras, kagglehub
from PIL import Image, ImageOps
path = kagglehub.model_download('{OWNER}/sign-language-letters/keras/efficientnetb0')
model = keras.models.load_model(f'{{path}}/sign_lang_model.keras')
labels = json.load(open(f'{{path}}/labels.json'))
img = ImageOps.fit(ImageOps.exif_transpose(Image.open('hand.jpg')).convert('RGB'), (224, 224))
print(labels[int(model.predict(np.asarray(img)[None]).argmax())])
```

# Fine-tuning
Unfreeze the top layers of the EfficientNetB0 backbone and train with a low learning rate (1e-5).

# Changelog
v1. Prefer the `landmarks-logreg` variation for new cameras (70.6% vs 100% on unseen phone photos). {VERSIONS}
"""

LUNG_USAGE = f"""# Model Format
`lung_check_model.keras` (Keras 3) and `lung_check_config.json` (`threshold`, `img_size`, `classes`).

# Training Data
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia): `train/` + `val/`, 15% of patients held out for validation.

# Model Inputs
Chest X-ray as grayscale, resized to 224×224, repeated to 3 channels, raw 0–255 values: shape (batch, 224, 224, 3).

# Model Outputs
One value in 0–1: probability of pneumonia. Above `threshold` (0.424) → PNEUMONIA.

# Model Usage
```python
import json, numpy as np, keras, kagglehub
from PIL import Image
path = kagglehub.model_download('{OWNER}/pneumonia-chest-xray/keras/efficientnetb0')
model = keras.models.load_model(f'{{path}}/lung_check_model.keras')
cfg = json.load(open(f'{{path}}/lung_check_config.json'))
x = np.asarray(Image.open('xray.jpeg').convert('L').resize((224, 224)))[..., None].repeat(3, -1)[None]
p = float(model.predict(x)[0, 0])
print('PNEUMONIA' if p >= cfg['threshold'] else 'NORMAL', round(p, 3))
```

# Fine-tuning
Continue training the top of the backbone with a low learning rate on X-rays from your own source, and re-pick the threshold on a validation set from that source.

# Changelog
v1. Official test set: AUC 0.956, sensitivity 99.0%, specificity 57.7%. {VERSIONS}
"""

def model(slug, title, subtitle, desc, notebook):
    d = stage / slug; d.mkdir(parents=True, exist_ok=True)
    json.dump({'ownerSlug': OWNER, 'title': title, 'slug': slug, 'subtitle': subtitle, 'isPrivate': False,
               'description': desc, 'publishTime': '', 'provenanceSources': f'https://www.kaggle.com/code/{OWNER}/{notebook}'},
              open(d / 'model-metadata.json', 'w'), indent=2)

def instance(model_slug, inst, framework, overview, usage, files, training_data):
    d = stage / f'{model_slug}--{inst}'; d.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy(f, d / pathlib.Path(f).name)
    json.dump({'ownerSlug': OWNER, 'modelSlug': model_slug, 'instanceSlug': inst, 'framework': framework,
               'overview': overview, 'usage': usage, 'licenseName': 'Apache 2.0', 'fineTunable': True,
               'trainingData': training_data, 'modelInstanceType': 'Unspecified', 'baseModelInstanceId': 0,
               'externalBaseModelUrl': ''}, open(d / 'model-instance-metadata.json', 'w'), indent=2)

model('sign-language-letters', 'Sign Language Letters', 'Recognise 8 sign-language letters from a hand photo', SIGN_DESC, 'sign-lang-landmarks')
instance('sign-language-letters', 'landmarks-logreg', 'scikitLearn',
         'Logistic regression on 21 MediaPipe hand landmarks. 100% on unseen phone photos when trained on webcam frames.',
         SIGN_LR_USAGE, [logreg_json, 'notebooks/sign-lang-landmarks/outputs/sign_lang_landmarks.joblib'],
         [f'https://www.kaggle.com/datasets/{OWNER}/sign-language-hand-landmarks'])
instance('sign-language-letters', 'efficientnetb0', 'keras',
         'EfficientNetB0 fine-tuned on 224x224 hand photos. 98.3% on a random split, 70.6% on unseen phone photos.',
         SIGN_CNN_USAGE, ['notebooks/sign-lang/outputs/sign_lang_model.keras', 'notebooks/sign-lang/outputs/labels.json'],
         [f'https://www.kaggle.com/datasets/{OWNER}/letters-more-classes'])
model('pneumonia-chest-xray', 'Pneumonia Chest X-ray', 'Pneumonia probability from a paediatric chest X-ray', LUNG_DESC, 'lung-check')
instance('pneumonia-chest-xray', 'efficientnetb0', 'keras',
         'EfficientNetB0 fine-tuned on paediatric chest X-rays. Test AUC 0.956, sensitivity 99%, specificity 58%.',
         LUNG_USAGE, ['notebooks/lung-check/outputs/lung_check_model.keras', 'notebooks/lung-check/outputs/lung_check_config.json'],
         ['https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia'])
print('staged:', sorted(p.name for p in stage.iterdir()))
