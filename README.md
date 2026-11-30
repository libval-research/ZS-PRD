# ZS-PRD on BioSR

Training and inference code for the BioSR experiments in Figure 2. The package includes the DPR implementation, PRS training views, and the original U-Net architecture. The example data consists of one raw nine-phase acquisition from Microtubules Cell_001 at noise level 02.

## Installation

Use Python 3.10 or newer. For GPU training, install the PyTorch build appropriate for your platform and CUDA driver using the [PyTorch installer](https://pytorch.org/get-started/locally/). CPU execution is supported for the smoke test and inference.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `./.venv/Scripts/Activate.ps1`, or use `./.venv/Scripts/python.exe` in place of `python`. The tested environment is listed in [VALIDATION.md](VALIDATION.md).

## Run the included example

```bash
python smoke_test.py
```

The smoke test uses the provided acquisition for both training and inference. It checks file loading, PRS/DPR preparation, two optimizer steps, checkpoint loading, and TIFF output. The two-step model is solely for checking the workflow.

To keep the example outputs:

```bash
python zs_prd.py train --input examples/Microtubules/Cell_001/RawSIMData_level_02.mrc --output outputs/demo/models --steps 2 --device cpu
python zs_prd.py infer --input examples/Microtubules/Cell_001/RawSIMData_level_02.mrc --checkpoint outputs/demo/models/2_G.pth --output outputs/demo/result --device cpu
```

`R.tif` is the normalized DPR input and `E.tif` is the ZS-PRD reconstruction. Both are float32 images on the DPR output grid. `*_G.pth` contains U-Net weights and the adjacent JSON records training settings. The training command saves the final checkpoint after the requested number of steps.

## Obtain the full BioSR data

The BioSR authors document access in their Git repository:

```bash
git clone https://github.com/qc17-THU/DL-SR.git
```

Download the original BioSR archives from the authors' [Figshare dataset](https://doi.org/10.6084/m9.figshare.13264793.v9). Git clones the authors' documentation and code. The original MRC data archives are hosted on Figshare. Extract the archives so that `--data-root` points to a directory with this layout:

```text
BioSR/
  CCPs/CCPs/Cell_001/RawSIMData_level_02.mrc
  Microtubules/Microtubules/Cell_001/RawSIMData_level_02.mrc
  ER/ER/Cell_001/RawSIMData/RawSIMData_level_02.mrc
  ... matching paths for the other cells
```

The input is the original nine-phase stack. Use the raw SIM MRC, since a processed WF image or SIM reference lacks the nine input phases.

## Figure 2 training and inference

Run the following from the repository root. Use one model per structure at noise level 02:

```bash
for structure in ccps mts er; do
  python zs_prd.py figure2 train --data-root data/BioSR --structure "$structure" --output outputs/figure2 --device cuda:0 || exit 1
  python zs_prd.py figure2 infer --data-root data/BioSR --structure "$structure" --output outputs/figure2 --device cuda:0 || exit 1
done
```

For each structure, training uses Cell_001–003 and inference selects available cells from Cell_004 onward. The inputs are the arithmetic means of nine SIM phases, with negative means set to zero. Four PRS views are processed separately using DPR. Training samples aligned 128 × 128 patches from the original eight directed pairs and fits the U-Net using MSE. The defaults are batch size 4, 50,000 steps, seed 1234, and Adam at an initial learning rate of 0.0001. DPR uses PSF FWHM 7 pixels, gain 1, and background radius 10 pixels. The original source dtype determines the normalization divisor.

Inference applies DPR to the full nine-phase mean and passes the normalized result through the network in overlapping tiles. Results are saved to `outputs/figure2/<structure>/noise02/results/Cell_XXX/`. The checkpoint is stored in the sibling `models/` directory.

To train on another selection of cells from the same structure and noise level, pass their MRC paths together to `train --input`. For single-cell inference with an existing checkpoint from the original Figure 2 pipeline, pass its `50000_G.pth` to `infer --checkpoint` and use the same structure and noise condition.

See the [Chinese user guide](USAGE_ZH.md) and [BioSR data attribution](NOTICE.md).
