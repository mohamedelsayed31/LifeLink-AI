"""Draw a gaze heatmap from "Save results" of the Eye tracking card.

Same idea as the heatmap lab: X,Y points from a CSV -> density map
drawn over a screenshot of the screen that was being looked at. The density is a 2-D histogram smoothed with a
round Gaussian (so separate attention spots stay round), shown with matplotlib's 'jet' colours.

Usage (from the vision folder, with the Python of LifeLink_MediaPipe_Test/.venv_yolo):
    python gaze_heatmap.py --csv lifelink_face_gaze_1920x1080_2026-12-22-14-30-00.csv --image screenshot.png --out heatmap.png
The viewport size is read from the CSV file name (…_1920x1080_…) or given with --viewport 1920x1080, so the
points are scaled correctly even if the screenshot has a different resolution.
"""
import argparse
import re

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def viewport_from(csv_path, override):
    text = override or csv_path
    m = re.search(r'(\d{3,5})x(\d{3,5})', text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def main():
    ap = argparse.ArgumentParser(description='LifeLink gaze heatmap')
    ap.add_argument('--csv', required=True, help='lifelink_face_gaze_*.csv from Save results')
    ap.add_argument('--image', required=True, help='screenshot of the screen that was shown to the user')
    ap.add_argument('--out', default='gaze_heatmap.png')
    ap.add_argument('--viewport', help='WIDTHxHEIGHT of the browser window when recording (default: from file name)')
    args = ap.parse_args()

    # columns gaze_x, gaze_y of "Save results" (rows without eye tracking are empty)
    eye = np.genfromtxt(args.csv, delimiter=',', skip_header=1, usecols=(3, 4), ndmin=2)
    eye = eye[~np.isnan(eye).any(axis=1)]
    img = cv2.imread(args.image)
    if img is None or not len(eye): raise SystemExit('Could not read the image, or eye tracking was off when the results were saved.')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    vp = viewport_from(args.csv, args.viewport)
    if vp:                                              # map browser pixels -> screenshot pixels
        eye = eye * (w / vp[0], h / vp[1])
    print(f'{len(eye)} gaze samples drawn on a {w}x{h} image')

    # 2-D histogram on a coarse grid, then a round Gaussian blur (sigma ~ 2.5 % of the image width)
    bins = (int(h / 6), int(w / 6))
    hist, _, _ = np.histogram2d(eye[:, 1], eye[:, 0], bins=bins, range=[[0, h], [0, w]])
    sigma = max(1.0, 0.025 * w / 6)
    density = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), sigma)
    density = density / density.max() if density.max() > 0 else density
    density = np.ma.masked_less(density, 0.06)          # hide places that were hardly looked at

    fig, ax = plt.subplots(figsize=(w / 100, h / 100), dpi=100)
    ax.imshow(img)
    ax.imshow(density, extent=(0, w, h, 0), cmap='jet', alpha=.6, vmin=0, vmax=1, interpolation='bilinear')
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis('off')
    fig.savefig(args.out, bbox_inches='tight', pad_inches=0)
    print('saved', args.out)


if __name__ == '__main__':
    main()
