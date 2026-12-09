"""sign_lang_utils: helpers for recognising sign-language letters from hand photos.

Use as a Kaggle utility script (File -> Add utility script), then:

    from sign_lang_utils import load_rgb, HandLandmarks, LetterModel
    hands = HandLandmarks()                 # downloads the MediaPipe hand model once
    model = LetterModel.from_kaggle_input() # finds landmarks_logreg.json under /kaggle/input
    world, pixels = hands.detect(load_rgb('photo.jpg'))
    letter, confidence = model.predict(world)

Model: https://www.kaggle.com/models/nurmukhammedernestov/sign-language-letters
"""
import importlib.util
import json
import pathlib
import subprocess
import sys
import urllib.request

import numpy as np
from PIL import Image, ImageOps

HAND_MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
                  'hand_landmarker/float16/latest/hand_landmarker.task')
LANDMARK_NAMES = ['wrist',
                  'thumb_cmc', 'thumb_mcp', 'thumb_ip', 'thumb_tip',
                  'index_mcp', 'index_pip', 'index_dip', 'index_tip',
                  'middle_mcp', 'middle_pip', 'middle_dip', 'middle_tip',
                  'ring_mcp', 'ring_pip', 'ring_dip', 'ring_tip',
                  'pinky_mcp', 'pinky_pip', 'pinky_dip', 'pinky_tip']


def load_rgb(path):
    """Load an image as an RGB uint8 array, applying the EXIF rotation tag (phone photos are stored sideways)."""
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert('RGB'))


def normalise(world_landmarks):
    """(21, 3) world landmarks -> 63 features: wrist at the origin, wrist->middle_mcp distance = 1."""
    p = np.asarray(world_landmarks, dtype=float)
    p = p - p[0]
    return (p / np.linalg.norm(p[9])).ravel()


class HandLandmarks:
    """Thin wrapper around MediaPipe Hand Landmarker (installs mediapipe if missing)."""

    def __init__(self, model_path='hand_landmarker.task'):
        if importlib.util.find_spec('mediapipe') is None:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'mediapipe'])
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        if not pathlib.Path(model_path).exists():
            urllib.request.urlretrieve(HAND_MODEL_URL, model_path)
        self._detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE, num_hands=1))

    def detect(self, rgb):
        """Return (world (21, 3) in metres, pixels (21, 2)) for the first hand, or (None, None)."""
        r = self._detector.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        if not r.hand_landmarks:
            return None, None
        h, w = rgb.shape[:2]
        world = np.array([[q.x, q.y, q.z] for q in r.hand_world_landmarks[0]])
        pixels = np.array([[q.x * w, q.y * h] for q in r.hand_landmarks[0]])
        return world, pixels


class LetterModel:
    """Logistic regression on normalised landmarks, loaded from landmarks_logreg.json (numpy only)."""

    def __init__(self, weights):
        self.class_names = weights['class_names']
        self.mean, self.scale = np.array(weights['scaler_mean']), np.array(weights['scaler_scale'])
        self.coef, self.intercept = np.array(weights['coef']), np.array(weights['intercept'])

    @classmethod
    def from_json(cls, path):
        return cls(json.load(open(path)))

    @classmethod
    def from_kaggle_input(cls, root='/kaggle/input'):
        hits = sorted(pathlib.Path(root).glob('**/landmarks_logreg.json'))
        if not hits:
            raise FileNotFoundError('Add the model nurmukhammedernestov/sign-language-letters '
                                    '(scikitLearn / landmarks-logreg) to the notebook inputs.')
        return cls.from_json(hits[0])

    def predict_proba(self, world_landmarks):
        z = ((normalise(world_landmarks) - self.mean) / self.scale) @ self.coef.T + self.intercept
        e = np.exp(z - z.max())
        return e / e.sum()

    def predict(self, world_landmarks):
        p = self.predict_proba(world_landmarks)
        return self.class_names[int(p.argmax())], float(p.max())
