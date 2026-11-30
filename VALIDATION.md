# Validation

The following checks passed on Windows with Python 3.13.9, PyTorch 2.6.0+cpu, NumPy 2.4.6, SciPy 1.16.3 and tifffile 2025.10.4.

| Check | Result |
| --- | --- |
| Extract the release archive and run `python smoke_test.py` | The included MT Cell_001 noise02 stack generated four PRS/DPR views. U-Net training ran for two optimizer steps and the saved checkpoint loaded for inference. |
| Verify single-file inference outputs | `R.tif` and `E.tif` were finite, nonnegative 597 × 597 float32 arrays. `R.tif` was in [0, 1] with a nonzero signal. |
| Exercise both `figure2` stages on a local MT subset | Two training steps read Cell_001–003. Inference processed only the available held-out Cell_004 and produced a finite 597 × 597 float32 result. Those extra inputs and test outputs were used only for local validation. |

These checks cover the training and inference paths. The full 50,000-step experiment and CUDA execution were outside this smoke test.
