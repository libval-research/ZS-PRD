"""Train and run inference with the Figure 2 BioSR ZS-PRD model."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler

from biosr_dpr_utils import dpr_update_single, make_prs_views, open_mrc, write_tiff
from network import UNet


PATCH_SIZE = 128
EDGE_MARGIN = 10
BATCH_SIZE = 4
DPR_SETTINGS = (7.0, 1.0, 10)  # PSF FWHM, gain, local background radius
DIVISORS = {"uint8": 255.0, "uint16": 65535.0, "int16": 32767.0, "float32": 1.0}
VIEW_PAIRS = ((1, 0), (2, 1), (3, 2), (0, 3), (0, 1), (1, 2), (2, 3), (3, 0))
# (number of quarter turns, vertical flip), as in the local training augmentation.
AUGMENTATIONS = ((0, False), (1, True), (0, True), (3, False),
                 (2, True), (1, False), (2, False), (3, True))
STRUCTURES = {"ccps": "CCPs", "mts": "Microtubules", "er": "ER"}


def load_mean(path):
    header, raw = open_mrc(path)
    if header.nz != 9 or not np.isfinite(raw).all():
        raise ValueError(f"{path}: expected nine finite SIM phase images")
    dtype = header.dtype.name
    if dtype == "float32" and (raw.min() < 0 or raw.max() > 1):
        raise ValueError(f"{path}: float32 MRC intensities must already be in [0, 1]")
    return np.maximum(raw.mean(axis=0, dtype=np.float32), 0), dtype


def apply_dpr(image, device):
    result = dpr_update_single(torch.from_numpy(image).to(device), *DPR_SETTINGS).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("DPR output contains NaN or infinity")
    return result


class PRSPatches(Dataset):
    def __init__(self, paths, device):
        self.samples = []
        self.source_dtype = None
        for path in paths:
            mean, dtype = load_mean(path)
            if self.source_dtype is not None and dtype != self.source_dtype:
                raise ValueError("A training run requires the same MRC dtype for all cells")
            self.source_dtype = dtype
            views = [apply_dpr(view, device) for view in make_prs_views(mean, "nearest")]
            if min(views[0].shape) < PATCH_SIZE + 2 * EDGE_MARGIN:
                raise ValueError(f"{path}: DPR image too small for the training patch and margins")
            self.samples.append(views)
            print(f"Prepared four PRS/DPR views: {path}", flush=True)
        self.divisor = DIVISORS[self.source_dtype]

    def __len__(self):
        return len(self.samples) * 4

    def __getitem__(self, index):
        views = self.samples[index // 4]
        pair = VIEW_PAIRS[np.random.randint(len(VIEW_PAIRS))]
        height, width = views[0].shape
        y = random.randint(EDGE_MARGIN, height - PATCH_SIZE - EDGE_MARGIN)
        x = random.randint(EDGE_MARGIN, width - PATCH_SIZE - EDGE_MARGIN)
        turns, flip = AUGMENTATIONS[np.random.randint(len(AUGMENTATIONS))]

        patches = []
        for view in pair:
            patch = views[view][y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            patch = np.rot90(patch, turns)
            if flip:
                patch = np.flipud(patch)
            patch = np.clip(patch / self.divisor, 0, 1)
            patches.append(torch.from_numpy(np.ascontiguousarray(patch[None])))
        return patches


def train(paths, output, device, steps, seed):
    checkpoint = output / f"{steps}_G.pth"
    if checkpoint.exists():
        raise FileExistsError(f"Checkpoint already exists: {checkpoint}. Choose a new output directory.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dataset = PRSPatches(paths, device)
    sampler = RandomSampler(dataset, replacement=True, num_samples=steps * BATCH_SIZE)
    batches = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    model = UNet().to(device)
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_uniform_(layer.weight, mode="fan_in", nonlinearity="relu")
                layer.weight.mul_(0.2)
                if layer.bias is not None:
                    layer.bias.zero_()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[30000, 40000, 50000, 60000], gamma=0.5
    )
    model.train()
    for step, (source, target) in enumerate(batches, start=1):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(source.to(device)), target.to(device))
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite training loss at step {step}")
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"Step {step}/{steps}  loss={loss.item():.8g}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    checkpoint.with_suffix(".json").write_text(json.dumps({
        "training_files": [str(path) for path in paths],
        "source_dtype": dataset.source_dtype,
        "input_divisor": dataset.divisor,
        "dpr_settings": list(DPR_SETTINGS),
        "steps": steps,
        "seed": seed,
    }, indent=2) + "\n", encoding="utf-8")
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temporary)
    temporary.replace(checkpoint)
    print(f"Saved {checkpoint}", flush=True)
    return checkpoint


def tile_starts(length):
    if length < PATCH_SIZE:
        raise ValueError("DPR output is smaller than the inference patch")
    starts = list(range(0, length - PATCH_SIZE + 1, PATCH_SIZE // 2))
    if starts[-1] != length - PATCH_SIZE:
        starts.append(length - PATCH_SIZE)
    return starts


@torch.inference_mode()
def denoise(image, model, device):
    height, width = image.shape
    tensor = torch.from_numpy(image)[None, None].to(device)
    output = np.empty_like(image)
    margin = int(PATCH_SIZE * 0.2)
    for row in tile_starts(height):
        for col in tile_starts(width):
            bottom, right = row + PATCH_SIZE, col + PATCH_SIZE
            patch = model(tensor[:, :, row:bottom, col:right])[0, 0].cpu().numpy()
            y0 = margin if row else 0
            x0 = margin if col else 0
            y1 = PATCH_SIZE - margin if bottom < height else PATCH_SIZE
            x1 = PATCH_SIZE - margin if right < width else PATCH_SIZE
            output[row+y0:row+y1, col+x0:col+x1] = patch[y0:y1, x0:x1]
    if not np.isfinite(output).all():
        raise ValueError("Network output contains NaN or infinity")
    return np.maximum(output, 0)


def infer_many(items, checkpoint, device):
    model = UNet()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    metadata = checkpoint.with_suffix(".json")
    expected_dtype = None
    if metadata.is_file():
        expected_dtype = json.loads(metadata.read_text(encoding="utf-8"))["source_dtype"]
    for path, output in items:
        mean, dtype = load_mean(path)
        if expected_dtype is not None and expected_dtype != dtype:
            raise ValueError(f"{path}: source dtype {dtype} differs from training dtype {expected_dtype}")
        dpr = apply_dpr(mean, device)
        normalized = np.clip(dpr / DIVISORS[dtype], 0, 1)
        result = denoise(normalized, model, device)
        write_tiff(output / "R.tif", normalized)
        write_tiff(output / "E.tif", result)
        print(f"Saved {output / 'E.tif'}", flush=True)


def figure2(args, device):
    structure = STRUCTURES[args.structure]
    root = args.data_root / structure / structure
    filenames = "RawSIMData/RawSIMData_level_02.mrc" if args.structure == "er" else "RawSIMData_level_02.mrc"
    output = args.output / args.structure / "noise02"
    if args.stage == "train":
        files = [root / f"Cell_{cell:03d}" / filenames for cell in (1, 2, 3)]
        train(files, output / "models", device, args.steps, args.seed)
    else:
        items = []
        for path in sorted(root.glob("Cell_*")):
            number = path.name.removeprefix("Cell_")
            source = path / filenames
            if number.isdigit() and int(number) >= 4 and source.is_file():
                items.append((source, output / "results" / path.name))
        if not items:
            raise FileNotFoundError(f"No noise02 test cells (Cell_004 onward) under {root}")
        infer_many(items, output / "models" / f"{args.steps}_G.pth", device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train one model from selected raw MRCs")
    train_parser.add_argument("--input", type=Path, nargs="+", required=True)
    infer_parser = commands.add_parser("infer", help="Reconstruct one raw MRC using trained weights")
    infer_parser.add_argument("--input", type=Path, required=True)
    infer_parser.add_argument("--checkpoint", type=Path, required=True)
    figure_parser = commands.add_parser("figure2", help="Use the original noise02 per-structure split")
    figure_parser.add_argument("stage", choices=("train", "infer"))
    figure_parser.add_argument("--data-root", type=Path, required=True)
    figure_parser.add_argument("--structure", choices=STRUCTURES, required=True)
    for command in (train_parser, infer_parser, figure_parser):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", default="cpu", help="cpu or a CUDA device, e.g. cuda:0")
    for command in (train_parser, figure_parser):
        command.add_argument("--steps", type=int, default=50000)
        command.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if getattr(args, "steps", 1) < 1:
        parser.error("--steps must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check your PyTorch build and GPU driver or use --device cpu.")
    if device.type == "cpu":
        torch.set_num_threads(1)
    if args.command == "train":
        train(args.input, args.output, device, args.steps, args.seed)
    elif args.command == "infer":
        infer_many([(args.input, args.output)], args.checkpoint, device)
    else:
        figure2(args, device)


if __name__ == "__main__":
    main()
