"""O04 camera-conditioned vertical patch sampling."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import random
import re


VARIANT = 'camera_vertical_two_bin_prior'
FILENAME = re.compile(r'(\d{4})_c([1-8])_f\d{7}\.jpg')
SPLIT_SHA = '9ffe8de0eeab451e218c1ee8ff73cc36aaf9e94e2a1bd179aab2c6c2c8255c3a'
SAMPLE = 'O04_camera_position_annotation_sample_v1.json'
SAMPLE_SHA = '31d1a2dc81c8aaa8c1efcd071f6e20997e3d96fc6e5d813697f0aac0ce422785'
REPORTS = {
    'O04_camera_position_pilot_review_v1.json': ('84f1bb18b5e17eb779b8dba5136a9bd3d459f51b10c4cc56044f037765ad0592', 'cases'),
    'O04_camera_position_pilot_review_batch2.json': ('47b4e5fa515284a2ddad66cf28069514b8af5caa08189de572897aced2243dbe', 'cases'),
    'O04_camera_position_development_pilot_v1.json': ('492abf9e5637d91cf373fc4ac28d685aae74da671e904b50376eefbc2fc0bed8', 'observations'),
    'O04_camera_position_pilot_wave3_v1.json': ('af88e7119db5f650d1f38614014328ef0f44aac3197035d9b4ad7b1396d8af61', 'observations'),
    'O04_camera_position_locked_review_complete_v1.json': ('17affe9987c27a67205ab2ba578e843565d7a258dd36120f79de3ebd3f893204', 'last_tranche_observations'),
}
REGIONS = ('upper', 'lower', 'both')
EXPECTED = [(0, 4, 1), (0, 1, 0), (0, 2, 0), (0, 3, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), (0, 3, 0)]
GLOBAL_PSEUDO_CASES = 4


def pinned(path, digest):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f'O04 source changed: {path}')
    return json.loads(payload)


def make_prior(readiness, split_manifest):
    partition = pinned(split_manifest, SPLIT_SHA)
    fit_ids = set(partition['fit']['identities'])
    independent_ids = set(partition['development']['identities']) | set(partition['confirmation']['identities'])
    if len(fit_ids) != 510 or len(independent_ids) != 192 or fit_ids & independent_ids:
        raise ValueError('The original development and confirmation identities must stay outside the prior')
    sample = pinned(readiness / SAMPLE, SAMPLE_SHA)
    roster = {row['case_id']: row for row in sample['samples']}
    if len(roster) != 384 or sample['partition_manifest_sha256'] != SPLIT_SHA:
        raise ValueError('The prior requires the original identity-disjoint 384-crop stratified plan')
    fit = {key: row for key, row in roster.items() if row['role'] == 'fit'}
    if Counter(row['camera'] for row in fit.values()) != dict.fromkeys(range(1, 9), 32):
        raise ValueError('Expected 32 preselected fitting images per camera')
    for row in fit.values():
        match = FILENAME.fullmatch(row['filename'])
        if match is None or (int(match[1]), int(match[2])) != (row['identity'], row['camera']) or row['identity'] not in fit_ids:
            raise ValueError('A prior source is not an original fit-role training crop')
    regions = {camera: Counter() for camera in range(1, 9)}
    seen = set()
    for file, (digest, key) in REPORTS.items():
        report = pinned(readiness / file, digest)
        if report['sample_sha256'] != SAMPLE_SHA:
            raise ValueError(f'Review does not bind the original sample: {file}')
        for observation in report[key]:
            case = observation['case_id']
            row = roster[case]
            if case in seen or observation['camera'] != row['camera'] or observation.get('role', row['role']) != row['role']:
                raise ValueError('Audit cases must be distinct and match the frozen camera and role')
            seen.add(case)
            if case in fit and observation['consensus'] == 'model_consensus_external_candidate':
                if observation['region'] not in REGIONS:
                    raise ValueError('A positive consensus has no supported coarse position')
                regions[row['camera']][observation['region']] += 1
    if seen != set(roster) or [tuple(rows[k] for k in REGIONS) for rows in regions.values()] != EXPECTED:
        raise ValueError('The verified 17 model-consensus fitting positions changed')
    combined = sum(regions.values(), Counter())
    upper_global = (combined['upper'] + .5 * combined['both']) / combined.total()
    posterior = [(rows['upper'] + .5 * rows['both'] + GLOBAL_PSEUDO_CASES * upper_global) /
                 (rows.total() + GLOBAL_PSEUDO_CASES) for rows in regions.values()]
    return dict(task='O04', variant=VARIANT, source_fitting_images=len(fit),
                annotated_candidate_boxes=False, model_assisted_labels=True, camera_zero_based=True,
                fit_only_label_inputs=True, official_test_inputs_used=False,
                candidate_region_counts=[[rows[k] for k in REGIONS] for rows in regions.values()],
                regions=list(REGIONS), pooled_upper_probability=upper_global,
                global_pseudo_cases=GLOBAL_PSEUDO_CASES, camera_upper_probability=posterior,
                rule='Split both evenly; uniform horizontal placement; uniform admissible vertical offsets conditional on the chosen half.',
                sources={SAMPLE: SAMPLE_SHA, **{name: spec[0] for name, spec in REPORTS.items()}},
                split_manifest_sha256=SPLIT_SHA)


def choose_top(plan, height, canvas_height, upper_probability):
    """Keep all paired patch decisions and replace only the vertical coordinate."""
    if not plan.active:
        return plan, -1
    boundary = height // 2 - canvas_height // 2
    max_top = height - canvas_height
    if not 0 < boundary <= max_top or not 0 < upper_probability < 1:
        raise ValueError('Both camera-conditioned vertical bins must be reachable')
    rng = random.Random(f'O04-vertical:{plan.seed}')
    if rng.random() < upper_probability:
        return replace(plan, top=rng.randrange(boundary)), 0
    return replace(plan, top=rng.randrange(boundary, max_top + 1)), 1


class CameraPriorImages:
    def __init__(self, base, probabilities):
        self.base = base
        self.probabilities = probabilities

    def __len__(self):
        return len(self.base)

    def __getitem__(self, key):
        from PIL import Image
        import torch
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as TF
        from research_t01 import CANVAS, plan_patch, render_patch

        index, epoch, draw = key
        samples = self.base.samples
        image, pid, labels, confidence = self.base[key]
        camera = samples[index][2]
        if not 0 <= camera < len(self.probabilities):
            raise ValueError('Expected a native zero-based training camera ID')
        plan = plan_patch(image.shape[-2:], len(samples), index, self.base.seed, epoch, self.base.rank, draw)
        placed, band = choose_top(plan, image.shape[-2], CANVAS[0], self.probabilities[camera])
        donor = None
        if placed.active:
            with Image.open(samples[placed.donor_index][0]) as raw:
                resized = TF.resize(raw.convert('RGB'), image.shape[-2:], interpolation=InterpolationMode.BICUBIC)
                patch = TF.crop(resized, placed.source_top, placed.source_left, *CANVAS)
                donor = TF.normalize(TF.to_tensor(patch), self.base.mean, self.base.std)
        output, patch_stats = render_patch(image, donor, placed, 'hard')
        audit = torch.tensor((camera, band, patch_stats[3], plan.top, placed.top, plan.donor_index,
                              plan.source_top, plan.source_left, plan.left), dtype=torch.int64)
        return output, pid, labels, confidence, audit


class CameraPriorStudy:
    @staticmethod
    def record_epoch(out, batches, epoch, rank):
        import torch

        rows = torch.cat(batches).cpu().numpy()
        active = rows[:, 1] >= 0
        if not active.any() or (rows[active, 2] <= 0).any() or not (rows[~active, 2:] == [0, -1, -1, -1, -1, -1, -1]).all():
            raise RuntimeError('The applied O04 exposure or unchanged inactive path did not match its registered augmentation')
        camera_bins = [[int(((rows[:, 0] == camera) & (rows[:, 1] == band)).sum()) for band in (0, 1)]
                       for camera in range(8)]
        return dict(rows=len(rows), active=int(active.sum()), changed_vertical=int((rows[:, 3] != rows[:, 4]).sum()),
                    changed_pixels=int(rows[:, 2].sum()), by_camera_upper_lower=camera_bins,
                    unchanged_source_and_horizontal_trace_sha256=sha256(rows[:, [0, 5, 6, 7, 8]].tobytes()).hexdigest())
