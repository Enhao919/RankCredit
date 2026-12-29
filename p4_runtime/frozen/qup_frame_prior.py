"""Fit QUP's camera-conditioned frame evidence using training crops only."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate
import torch


SCHEMA = "qup-camera-frame-likelihood-v1"
CAMERAS = 8
FRAME_BIN = 480
GAUSSIAN_SIGMA = 2.0
BACKGROUND_PSEUDOCOUNT = 1.0
POSITIVE_BACKOFF = 10.0
MIN_IDENTITIES = 8
LOWER_LOG_RATIO = -3.0
UPPER_LOG_RATIO = 4.0
FIT_ROLES = {"fit", "full_train"}
SETTINGS = {
    "cameras": CAMERAS,
    "frame_bin": FRAME_BIN,
    "gaussian_sigma_bins": GAUSSIAN_SIGMA,
    "background_pseudocount_per_bin": BACKGROUND_PSEUDOCOUNT,
    "positive_background_equivalent_identities": POSITIVE_BACKOFF,
    "min_pair_identities": MIN_IDENTITIES,
    "log_ratio_limits": [LOWER_LOG_RATIO, UPPER_LOG_RATIO],
    "timestamp_order": "destination-minus-source",
    "positive_mass": "one_per_identity_per_ordered_camera_pair",
    "background": "different_fit_identities_only",
    "unknown_pair_or_lag": "neutral",
}
_OBSERVATION = re.compile(r"[^_]+_c([1-8])_f([0-9]+)\.jpg")
_FIT_ID = re.compile(r"([0-9]+)_")


def _camera_frames(names):
    observations = [_OBSERVATION.fullmatch(name) for name in names]
    if not observations or any(item is None for item in observations):
        raise ValueError("Expected Duke camera and frame fields in each image basename")
    values = np.asarray([(int(item[1]) - 1, int(item[2])) for item in observations], dtype=np.int64)
    return values.T


def parse_observations(names, expected_cameras=None, *, device="cpu"):
    """Parse the camera and frame suffix alone, with zero-based camera indexes."""
    camera, frame = _camera_frames(names)
    camera = torch.as_tensor(camera.copy(), device=device)
    frame = torch.as_tensor(frame.copy(), device=device)
    if expected_cameras is not None:
        expected = torch.as_tensor(expected_cameras, device=device)
        if not torch.equal(camera, expected):
            raise ValueError("Filename camera suffixes disagree with the locked feature bank")
    return camera, frame


@dataclass
class FramePrior:
    log_ratio: torch.Tensor
    supported: torch.Tensor
    center: int
    binding: dict

    def likelihood(self, source_camera, source_frame, destination_camera, destination_frame):
        """Return a broadcastable signed log likelihood ratio for image pairs."""
        source_batch = torch.div(source_frame, FRAME_BIN, rounding_mode="floor")
        destination_batch = torch.div(destination_frame, FRAME_BIN, rounding_mode="floor")
        lag = destination_batch - source_batch + self.center
        limit = self.log_ratio.shape[-1]
        in_range = (lag >= 0) & (lag < limit)
        known_pair = self.supported[source_camera, destination_camera]
        result = self.log_ratio[source_camera, destination_camera, lag.clamp(0, limit - 1)]
        return result.masked_fill(~(in_range & known_pair), 0.)


def fit_names(names, *, fit_role, scope_sha256, device="cpu"):
    """Fit one locked cohort. The caller owns resolving and verifying its roster."""
    if fit_role not in FIT_ROLES or not re.fullmatch(r"[a-f0-9]{64}", scope_sha256):
        raise ValueError("Frame evidence requires a fit-only role and a bound scope SHA-256")
    names = sorted(names)
    if len(set(names)) != len(names):
        raise ValueError("Frame evidence's fit set contains duplicate crop names")
    cameras, frames = _camera_frames(names)
    identities = [_FIT_ID.match(name) for name in names]
    if any(value is None for value in identities):
        raise ValueError("Fit names must carry their fitting identity labels")
    ids = np.asarray([int(value[1]) for value in identities], dtype=np.int64)
    buckets = frames // FRAME_BIN
    bucket_count = int(buckets.max()) + 1
    center = bucket_count - 1
    width = 2 * bucket_count - 1
    if center < 1:
        raise ValueError("Fitting frames occupy no usable time span")
    ident_values = np.unique(ids)
    positive = np.zeros((CAMERAS, CAMERAS, width), dtype=np.float64)
    same_identity = np.zeros((CAMERAS, CAMERAS, width), dtype=np.int64)
    support = np.zeros((CAMERAS, CAMERAS), dtype=np.int64)
    for identity in ident_values:
        rows = np.flatnonzero(ids == identity)
        frames_by_camera = {cam: buckets[rows[cameras[rows] == cam]] for cam in np.unique(cameras[rows])}
        for src, src_frames in frames_by_camera.items():
            for dst, dst_frames in frames_by_camera.items():
                if src == dst:
                    continue
                lag = dst_frames[None, :] - src_frames[:, None] + center
                counts = np.bincount(lag.ravel(), minlength=width)
                positive[src, dst] += counts / lag.size
                same_identity[src, dst] += counts
                support[src, dst] += 1
    frames_per_camera = [
        np.bincount(buckets[cameras == cam], minlength=bucket_count).astype(np.float64)
        for cam in range(CAMERAS)
    ]
    likelihood = np.zeros_like(positive, dtype=np.float32)
    supported = support >= MIN_IDENTITIES
    for src, dst in zip(*np.where(supported), strict=True):
        total = correlate(frames_per_camera[dst], frames_per_camera[src], method="fft")
        negative = np.rint(total).astype(np.int64) - same_identity[src, dst]
        if (negative < 0).any() or not negative.any():
            raise ValueError("Fit background must contain valid different-identity frame pairs")
        background = gaussian_filter1d(negative.astype(np.float64), GAUSSIAN_SIGMA) + BACKGROUND_PSEUDOCOUNT
        background /= background.sum()
        mass = gaussian_filter1d(positive[src, dst], GAUSSIAN_SIGMA)
        posterior = (mass + POSITIVE_BACKOFF * background) / (mass.sum() + POSITIVE_BACKOFF)
        likelihood[src, dst] = np.log(posterior / background).clip(LOWER_LOG_RATIO, UPPER_LOG_RATIO)
    if not supported.any():
        raise ValueError("No camera pair has enough distinct fitting identities")
    binding = dict(schema=SCHEMA, fit_role=fit_role, scope_sha256=scope_sha256, settings=dict(SETTINGS),
                   fit_images=len(names), fit_identities=len(ident_values),
                   names_sha256=sha256("\n".join(names).encode()).hexdigest(),
                   ordered_pair_identities=support.tolist())
    return FramePrior(torch.as_tensor(likelihood, device=device), torch.as_tensor(supported, device=device),
                      center, binding)


def save_prior(prior, path):
    """Write an atomic weights-only-loadable artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    packet = dict(binding=prior.binding, center=prior.center,
                  log_ratio=prior.log_ratio.cpu(), supported=prior.supported.cpu())
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as stream:
        temporary = Path(stream.name)
    try:
        torch.save(packet, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_prior(path, *, device="cpu"):
    """Load and validate the trained numeric lookup and provenance metadata."""
    packet = torch.load(path, map_location="cpu", weights_only=True)
    binding, center = packet["binding"], packet["center"]
    ratio, supported = packet["log_ratio"], packet["supported"]
    support = torch.as_tensor(binding["ordered_pair_identities"])
    if (binding["schema"] != SCHEMA or binding["settings"] != SETTINGS or binding["fit_role"] not in FIT_ROLES
            or not re.fullmatch(r"[a-f0-9]{64}", binding["scope_sha256"])
            or not re.fullmatch(r"[a-f0-9]{64}", binding["names_sha256"])
            or not isinstance(center, int) or center < 1 or ratio.shape != (CAMERAS, CAMERAS, 2 * center + 1)
            or ratio.dtype != torch.float32 or supported.shape != (CAMERAS, CAMERAS)
            or supported.dtype != torch.bool or not torch.equal(supported, support >= MIN_IDENTITIES)
            or not supported.any() or supported.diagonal().any() or not torch.isfinite(ratio).all()
            or ratio.min() < LOWER_LOG_RATIO or ratio.max() > UPPER_LOG_RATIO
            or ratio[~supported].count_nonzero() > 0
            or not 1 <= binding["fit_identities"] <= binding["fit_images"]):
        raise ValueError("Frame prior values or fitting provenance do not match the frozen schema")
    return FramePrior(ratio.to(device), supported.to(device), center, binding)
