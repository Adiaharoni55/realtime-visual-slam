"""Predict metric depth for every RGB image of a TUM sequence (Depth Anything V2, metric indoor, Small).

Saves 16-bit PNGs in TUM's depth format (meters x 5000), named like the RGB images, so
rtvm_export_cloud --depth-dir <output folder> can read them in place of the Kinect depth.

Usage: python scripts/predict_depth.py <TUM folder> <output folder>
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import pipeline

MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    seq, out = Path(sys.argv[1]), Path(sys.argv[2])
    if not (seq / "rgb.txt").is_file():
        sys.exit(f"{seq / 'rgb.txt'} not found: is {seq} a TUM sequence folder?")
    out.mkdir(parents=True, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Model: {MODEL} on {device}")
    pipe = pipeline("depth-estimation", model=MODEL, device=device)

    names = [line.split()[1] for line in open(seq / "rgb.txt") if not line.startswith("#")]
    for k, name in enumerate(names):
        image = Image.open(seq / name).convert("RGB")
        # "predicted_depth" is the raw depth in meters. Don't use "depth": it's rescaled for display.
        depth = pipe(image)["predicted_depth"].squeeze()
        # Back to the image's size (a no-op if the pipeline already resized it).
        depth = torch.nn.functional.interpolate(depth[None, None], size=(image.height, image.width),
                                                mode="bilinear", align_corners=False)[0, 0]
        png = np.clip(depth.cpu().numpy() * 5000, 0, 65535).astype(np.uint16)   # TUM: 5000 = 1 m
        Image.fromarray(png).save(out / Path(name).name)
        if k % 100 == 0:
            print(f"{k} / {len(names)}")
    print(f"Saved {len(names)} depth images to {out}")


if __name__ == "__main__":
    main()
