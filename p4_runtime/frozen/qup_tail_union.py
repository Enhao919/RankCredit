"""Combine candidate admission and camera-balanced score calibration in QUP."""

import torch

import qup_tail_admission as admission
import qup_tail_condition as condition


MAX_DELTA = max(admission.MAX_DELTA, condition.MAX_DELTA)


def prepare(gallery, table, gallery_cameras):
    return admission.prepare(gallery, table[:, :8], gallery_cameras), condition.prepare(gallery, table, gallery_cameras)


@torch.inference_mode()
def apply_tail(graph, context):
    admitted, admission_stats = admission.apply_tail(graph, context[0])
    calibrated, calibration_stats = condition.apply_tail(graph, context[1])
    corroborated = admitted.gt(0.) & calibrated.ge(-.012)
    # Two forms of evidence can support the same gallery item; retain the
    # stronger increment without charging the same reference twice.
    result = torch.where(corroborated, torch.maximum(admitted, calibrated), calibrated)
    return result, {**admission_stats, **calibration_stats,
                    'q33_admissions_supported': int(corroborated.sum()),
                    'q33_admissions_vetoed': int((admitted.gt(0.) & ~corroborated).sum())}
