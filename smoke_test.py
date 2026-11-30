"""Train briefly and reconstruct the bundled BioSR sample on CPU."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import tifffile


def main():
    repo = Path(__file__).resolve().parent
    sample = repo / "examples/Microtubules/Cell_001/RawSIMData_level_02.mrc"
    entry = [sys.executable, "-B", str(repo / "zs_prd.py")]
    with TemporaryDirectory(prefix="zs-prd-smoke-") as work:
        root = Path(work)
        models = root / "models"
        result = root / "result"
        subprocess.run(
            [*entry, "train", "--input", str(sample), "--output", str(models),
             "--steps", "2", "--device", "cpu"],
            check=True,
        )
        subprocess.run(
            [*entry, "infer", "--input", str(sample), "--checkpoint",
             str(models / "2_G.pth"), "--output", str(result), "--device", "cpu"],
            check=True,
        )
        source = tifffile.imread(result / "R.tif")
        prediction = tifffile.imread(result / "E.tif")
        if source.shape != (597, 597) or prediction.shape != source.shape:
            raise RuntimeError(f"Unexpected image shapes: {source.shape}, {prediction.shape}")
        for image in (source, prediction):
            if image.dtype != np.float32 or not np.isfinite(image).all() or image.min() < 0:
                raise RuntimeError("Expected finite nonnegative float32 TIFFs")
        if not 0 < source.max() <= 1:
            raise RuntimeError("Unexpected normalized DPR input range")
        print(f"Smoke test passed: R.tif and E.tif are {prediction.shape} float32 images.")


if __name__ == "__main__":
    main()
