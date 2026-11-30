#!/usr/bin/env python3
"""Self-contained BioSR data preparation and DPR utilities.

This module contains only the MRC, PRS, DPR, normalization, and serialization
functions required by the BioSR training pipelines in this directory.  It has
no runtime dependency on the original BioTISR or Siemens workflow files.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile


SECTIONS_PER_FRAME = 9


@dataclass(frozen=True)
class MrcHeader:
    nx: int
    ny: int
    nz: int
    mode: int
    extended_header_bytes: int
    dtype: np.dtype


def _mrc_header(path: Path) -> MrcHeader:
    """Read the subset of an MRC2014 header needed by this pipeline."""
    with path.open("rb") as stream:
        header = stream.read(1024)
    if len(header) != 1024:
        raise ValueError(f"Truncated MRC header: {path}")

    dimensions = np.frombuffer(header[:16], dtype="<i4")
    nx, ny, nz, mode = (int(value) for value in dimensions)
    extended_header_bytes = int(np.frombuffer(header[92:96], dtype="<i4")[0])
    dtype_by_mode = {
        0: np.dtype("u1"),
        1: np.dtype("<i2"),
        2: np.dtype("<f4"),
        6: np.dtype("<u2"),
    }
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError(f"Invalid MRC dimensions {(nx, ny, nz)} in {path}")
    if mode not in dtype_by_mode:
        raise ValueError(f"Unsupported MRC mode {mode} in {path}")
    return MrcHeader(
        nx=nx,
        ny=ny,
        nz=nz,
        mode=mode,
        extended_header_bytes=extended_header_bytes,
        dtype=dtype_by_mode[mode],
    )


def open_mrc(path: Path) -> tuple[MrcHeader, np.memmap]:
    """Memory-map an MRC stack as [section, row, column]."""
    path = Path(path)
    header = _mrc_header(path)
    offset = 1024 + header.extended_header_bytes
    expected_bytes = offset + header.nx * header.ny * header.nz * header.dtype.itemsize
    if path.stat().st_size < expected_bytes:
        raise ValueError(
            f"MRC payload is shorter than its header declares: {path} "
            f"({path.stat().st_size} < {expected_bytes})"
        )
    data = np.memmap(
        path,
        dtype=header.dtype,
        mode="r",
        offset=offset,
        shape=(header.nz, header.ny, header.nx),
        order="C",
    )
    return header, data


def raw_frame_count(header: MrcHeader) -> int:
    if header.nz % SECTIONS_PER_FRAME:
        raise ValueError(
            f"Raw stack has {header.nz} sections, which is not divisible by "
            f"{SECTIONS_PER_FRAME}."
        )
    return header.nz // SECTIONS_PER_FRAME


def raw_background_minimum(raw_stack: np.ndarray) -> tuple[float, str]:
    """Return the historical background correction used by the shared trainer."""
    minimum = float(np.nanmin(raw_stack))
    if minimum < 0:
        return minimum, "negative_clamp"
    return minimum, f"subtract_min_{minimum:.9g}"


def _resize_by_two(image: np.ndarray, method: str) -> np.ndarray:
    if method == "nearest":
        return np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)
    from scipy.ndimage import zoom

    order = {"bilinear": 1, "bicubic": 3}[method]
    return zoom(
        image,
        zoom=(2.0, 2.0),
        order=order,
        mode="nearest",
        prefilter=order > 1,
    ).astype(np.float32, copy=False)


def make_prs_views(image: np.ndarray, upsampling_mode: str) -> list[np.ndarray]:
    """Create the four registered odd/even pixel-reassignment views."""
    from scipy.ndimage import shift

    source = np.asarray(image, dtype=np.float32)
    if source.ndim != 2 or source.shape[0] % 2 or source.shape[1] % 2:
        raise ValueError(f"PRS requires one even-sized 2-D image; got {source.shape}.")
    definitions = (
        (0, 0, (-0.5, -0.5)),
        (1, 0, (0.5, -0.5)),
        (1, 1, (0.5, 0.5)),
        (0, 1, (-0.5, 0.5)),
    )
    views = []
    for row_start, column_start, shift_yx in definitions:
        phase = source[row_start::2, column_start::2]
        enlarged = _resize_by_two(phase, upsampling_mode)
        views.append(
            shift(
                enlarged,
                shift=shift_yx,
                order=1,
                mode="constant",
                cval=0.0,
                prefilter=False,
            ).astype(np.float32, copy=False)
        )
    return views


def _gaussian_kernel1d(sigma, device, dtype):
    import torch

    radius = max(1, int(math.ceil(4.0 * float(sigma))))
    coordinate = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (coordinate / float(sigma)) ** 2)
    return kernel / kernel.sum(), radius


def _gaussian_filter2d(image, sigma, padding_mode="replicate"):
    import torch.nn.functional as functional

    kernel, radius = _gaussian_kernel1d(sigma, image.device, image.dtype)
    tensor = image[None, None]
    tensor = functional.pad(tensor, (radius, radius, 0, 0), mode=padding_mode)
    tensor = functional.conv2d(tensor, kernel.view(1, 1, 1, -1))
    tensor = functional.pad(tensor, (0, 0, radius, radius), mode=padding_mode)
    tensor = functional.conv2d(tensor, kernel.view(1, 1, -1, 1))
    return tensor[0, 0]


def _local_minimum_filter(image, radius):
    import torch.nn.functional as functional

    tensor = image[None, None]
    tensor = functional.pad(
        tensor, (radius, radius, radius, radius), mode="constant", value=float("inf")
    )
    return -functional.max_pool2d(
        -tensor, kernel_size=2 * radius + 1, stride=1
    )[0, 0]


def _convolve_replicate(image, kernel):
    import torch.nn.functional as functional

    tensor = functional.pad(image[None, None], (1, 1, 1, 1), mode="replicate")
    return functional.conv2d(tensor, kernel[None, None])[0, 0]


def _scatter_reassignment(
    raw_up, displacement_row, displacement_col, pad=10
):
    import torch

    height, width = raw_up.shape
    rows = torch.arange(pad, height - pad, device=raw_up.device)
    cols = torch.arange(pad, width - pad, device=raw_up.device)
    grid_row, grid_col = torch.meshgrid(rows, cols, indexing="ij")

    drow = displacement_row[pad:-pad, pad:-pad]
    dcol = displacement_col[pad:-pad, pad:-pad]
    source = raw_up[pad:-pad, pad:-pad]
    base_row = torch.trunc(drow).to(torch.int64)
    base_col = torch.trunc(dcol).to(torch.int64)
    step_row = torch.sign(drow).to(torch.int64)
    step_col = torch.sign(dcol).to(torch.int64)
    frac_row = torch.abs(drow - torch.trunc(drow))
    frac_col = torch.abs(dcol - torch.trunc(dcol))

    output = torch.zeros_like(raw_up)
    output_flat = output.reshape(-1)
    destinations = (
        (base_row, base_col, (1.0 - frac_row) * (1.0 - frac_col)),
        (base_row + step_row, base_col, frac_row * (1.0 - frac_col)),
        (base_row, base_col + step_col, (1.0 - frac_row) * frac_col),
        (base_row + step_row, base_col + step_col, frac_row * frac_col),
    )
    for row_offset, col_offset, weight in destinations:
        destination_row = torch.clamp(grid_row + row_offset, 0, height - 1)
        destination_col = torch.clamp(grid_col + col_offset, 0, width - 1)
        flat_index = (destination_row * width + destination_col).reshape(-1)
        output_flat.scatter_add_(0, flat_index, (source * weight).reshape(-1))
    return output[pad:-pad, pad:-pad]


def dpr_update_single(raw_image, psf_fwhm, gain, background_radius):
    """Apply the self-contained PyTorch implementation of DPR UpdateSingle."""
    import torch
    import torch.nn.functional as functional

    with torch.no_grad():
        image = raw_image.to(dtype=torch.float32)
        image = image - torch.min(image)
        local_minimum = _local_minimum_filter(
            image, int(math.ceil(background_radius))
        )
        local_contrast = image - local_minimum

        psf_radius = float(psf_fwhm) / 1.6651
        output_size = (
            int(round(5.0 * image.shape[0] / psf_radius)),
            int(round(5.0 * image.shape[1] / psf_radius)),
        )
        local_up = functional.interpolate(
            local_contrast[None, None],
            size=output_size,
            mode="bicubic",
            align_corners=True,
        )[0, 0].clamp_min_(0)
        raw_up = functional.interpolate(
            image[None, None],
            size=output_size,
            mode="bicubic",
            align_corners=True,
        )[0, 0].clamp_min_(0)

        pad = 10
        local_up = functional.pad(
            local_up, (pad, pad, pad, pad), mode="constant", value=0
        )
        raw_up = functional.pad(
            raw_up, (pad, pad, pad, pad), mode="constant", value=0
        )
        normalized = local_up / (_gaussian_filter2d(local_up, 10.0) + 1e-5)
        sobel_col = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=image.device,
        )
        sobel_row = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            device=image.device,
        )
        denominator = normalized + 1e-5
        displacement_col = (0.5 * float(gain) + 1.0) * (
            _convolve_replicate(normalized, sobel_col) / denominator
        )
        displacement_row = (0.5 * float(gain) + 1.0) * (
            _convolve_replicate(normalized, sobel_row) / denominator
        )
        displacement_col = torch.where(
            torch.abs(displacement_col) > 10.0,
            torch.zeros_like(displacement_col),
            displacement_col,
        )
        displacement_row = torch.where(
            torch.abs(displacement_row) > 10.0,
            torch.zeros_like(displacement_row),
            displacement_row,
        )
        output = _scatter_reassignment(
            raw_up, displacement_row, displacement_col, pad=pad
        )
        output = torch.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0)
        return output.clamp_min_(0)


def get_dpr(device_spec: str):
    """Return the local DPR implementation and its requested torch device."""
    import torch

    if str(device_spec).lower() == "cpu":
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable; pass --device cpu for data generation."
            )
        device = torch.device(f"cuda:{device_spec}")
    return torch, dpr_update_single, device


def process_mean_image(
    mean_image: np.ndarray,
    torch_module,
    dpr_function,
    device,
    psf_fwhm: float,
    gain: float,
    background_radius: int,
    percentile: float,
    upsampling_mode: str,
) -> tuple[list[np.ndarray], np.ndarray, float]:
    """Convert a mean SIM image into four DPR views and one direct DPR image."""
    prs_views = make_prs_views(mean_image, upsampling_mode)
    dpr_views = []
    for view in prs_views:
        output = dpr_function(
            torch_module.from_numpy(view).to(device),
            psf_fwhm,
            gain,
            background_radius,
        )
        dpr_views.append(output.float().cpu().numpy())

    direct = dpr_function(
        torch_module.from_numpy(np.asarray(mean_image, dtype=np.float32)).to(device),
        psf_fwhm,
        gain,
        background_radius,
    ).float().cpu().numpy()
    view_mean = np.mean(np.stack(dpr_views, axis=0), axis=0)
    scale = float(np.percentile(view_mean, percentile))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid DPR normalization scale: {scale}")
    normalized_views = [
        np.clip(view / scale, 0, 1).astype(np.float32) for view in dpr_views
    ]
    normalized_direct = np.clip(direct / scale, 0, 1).astype(np.float32)
    return normalized_views, normalized_direct, scale


def process_mean_image_raw_dpr(
    mean_image: np.ndarray,
    torch_module,
    dpr_function,
    device,
    psf_fwhm: float,
    gain: float,
    background_radius: int,
    upsampling_mode: str,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Return raw-scale DPR products without intensity normalization.

    This is deliberately separate from :func:`process_mean_image` so existing
    pipelines retain their historical percentile normalization.
    """
    prs_views = make_prs_views(mean_image, upsampling_mode)
    dpr_views = []
    for view in prs_views:
        output = dpr_function(
            torch_module.from_numpy(np.asarray(view, dtype=np.float32)).to(device),
            psf_fwhm,
            gain,
            background_radius,
        )
        dpr_views.append(output.float().cpu().numpy().astype(np.float32, copy=False))
    direct = dpr_function(
        torch_module.from_numpy(np.asarray(mean_image, dtype=np.float32)).to(device),
        psf_fwhm,
        gain,
        background_radius,
    ).float().cpu().numpy().astype(np.float32, copy=False)
    products = [*dpr_views, direct]
    if any(not np.all(np.isfinite(product)) for product in products):
        raise ValueError("DPR produced NaN or infinity")
    return dpr_views, direct


def write_tiff(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        str(path), np.asarray(image, dtype=np.float32), photometric="minisblack"
    )


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
