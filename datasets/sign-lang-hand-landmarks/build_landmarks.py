"""Extract MediaPipe hand landmarks from the letters-more-classes images into a CSV.

Usage (from the repo root):
    .venv/bin/python datasets/sign-lang-hand-landmarks/build_landmarks.py \
        data/letters-more-classes models/hand_landmarker.task datasets/sign-lang-hand-landmarks/hand_landmarks.csv
"""
import sys, pathlib
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from PIL import Image, ImageOps

LANDMARKS = ['wrist',
             'thumb_cmc', 'thumb_mcp', 'thumb_ip', 'thumb_tip',
             'index_mcp', 'index_pip', 'index_dip', 'index_tip',
             'middle_mcp', 'middle_pip', 'middle_dip', 'middle_tip',
             'ring_mcp', 'ring_pip', 'ring_dip', 'ring_tip',
             'pinky_mcp', 'pinky_pip', 'pinky_dip', 'pinky_tip']

def main(data_dir, model_path, out_csv):
    detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE, num_hands=1))
    rows = []
    for d in sorted(p for p in pathlib.Path(data_dir).iterdir() if p.is_dir() and p.name.endswith('-samples')):
        letter = d.name.split('-')[0]
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
                continue
            img = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert('RGB'))  # phone photos carry a rotation tag
            h, w = img.shape[:2]
            r = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
            row = {'image': f'{d.name}/{p.name}', 'letter': letter,
                   'source': 'phone' if p.name.startswith('IMG_') else 'webcam',
                   'width': w, 'height': h, 'hand_detected': bool(r.hand_landmarks)}
            if r.hand_landmarks:
                row['handedness'] = r.handedness[0][0].category_name
                row['handedness_score'] = round(r.handedness[0][0].score, 4)
                for name, q in zip(LANDMARKS, r.hand_landmarks[0]):
                    row[f'{name}_x'], row[f'{name}_y'], row[f'{name}_z'] = round(q.x, 6), round(q.y, 6), round(q.z, 6)
                for name, q in zip(LANDMARKS, r.hand_world_landmarks[0]):
                    row[f'{name}_wx'], row[f'{name}_wy'], row[f'{name}_wz'] = round(q.x, 6), round(q.y, 6), round(q.z, 6)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(df.shape, df.hand_detected.mean(), df.groupby(['letter', 'source']).size().unstack().to_dict())

if __name__ == '__main__':
    main(*sys.argv[1:4])
