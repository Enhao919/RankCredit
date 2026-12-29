"""Fit-only data and held-out Occluded-Duke training-domain retrieval episodes."""

from hashlib import sha256
import json
from pathlib import Path
import re

from torch.utils.data import DataLoader

from official_ablation_data import EvalImages, TrainImages
from solider_ablation_data import SOLIDERBatchSampler


SPLIT_NAMES = ("fit", "development", "confirmation")
FILENAME = re.compile(r"^([0-9]+)_c([1-8])(?:[^0-9]|$)")


def read_splits(cfg, manifest_path, *, dataset_root=None):
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    identities = {name: set(manifest[name]["identities"]) for name in SPLIT_NAMES}
    if any(not values or len(values) != len(manifest[name]["identities"]) for name, values in identities.items()):
        raise ValueError("Each training-domain split must contain unique, nonempty identity IDs")
    if sum(map(len, identities.values())) != len(set.union(*identities.values())):
        raise ValueError("Fit, development, and confirmation identities must be disjoint")

    if dataset_root is None:
        dataset_root = Path(cfg.DATASETS.ROOT_DIR) / "Occluded_Duke"
    else:
        dataset_root = Path(dataset_root)
    directory = dataset_root / "bounding_box_train"
    photos = {}
    for path in sorted(directory.glob("*.jpg")):
        if not path.is_file():
            continue
        match = FILENAME.match(path.name)
        if match is None:
            raise ValueError(f"Invalid training image name: {path.name}")
        pid, camera = map(int, match.groups())
        photos[path.name] = (str(path), pid, camera - 1, 1)
    if {row[1] for row in photos.values()} != set.union(*identities.values()):
        raise ValueError("The three splits must partition the original Occluded-Duke training identities")

    episodes = {}
    for name in SPLIT_NAMES:
        query_names, gallery_names = manifest[name]["queries"], manifest[name]["gallery"]
        filenames = query_names + gallery_names
        if not query_names or not gallery_names or len(set(filenames)) != len(filenames):
            raise ValueError(f"Expected distinct, nonempty query/gallery files in {name}")
        if any(filename not in photos or photos[filename][1] not in identities[name] for filename in filenames):
            raise ValueError(f"Some {name} photos are missing or belong to another identity split")
        query, gallery = [photos[file] for file in query_names], [photos[file] for file in gallery_names]
        gallery_cameras = {}
        for _, pid, camera, _ in gallery:
            gallery_cameras.setdefault(pid, set()).add(camera)
        if any(not (gallery_cameras.get(pid, set()) - {camera}) for _, pid, camera, _ in query):
            raise ValueError(f"Some {name} queries have no cross-camera positive")
        episodes[name] = (query, gallery)

    class_ids = {pid: index for index, pid in enumerate(sorted(identities["fit"]))}
    fit = [(path, class_ids[pid], camera, view) for path, pid, camera, view in photos.values() if pid in class_ids]
    split_info = {
        "manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "fit_image_order_sha256": sha256("\n".join(Path(row[0]).name for row in fit).encode()).hexdigest(),
        "fit_training_images": len(fit),
        "identities": {name: len(values) for name, values in identities.items()},
        "retrieval": {name: [len(query), len(gallery)] for name, (query, gallery) in episodes.items()},
    }
    return dataset_root, fit, episodes, len(class_ids), split_info


def make_fit_loader(cfg, rank, world, dataset_root, samples, t02_wrapper=None, *, dataset_wrapper=None,
                    sampler_wrapper=None, minimum_steps_per_epoch=None):
    from datasets.sampler import RandomIdentitySampler

    masks = dataset_root.resolve().parent / "bpbreid_vei8" / "bounding_box_train" if t02_wrapper else None
    images = TrainImages(samples, cfg, rank, masks)
    if t02_wrapper is not None and dataset_wrapper is not None:
        raise ValueError('An experiment must use one training image wrapper')
    wrapper = t02_wrapper if t02_wrapper is not None else dataset_wrapper
    if wrapper is not None:
        images = wrapper(images)
    global_batch = cfg.SOLVER.IMS_PER_BATCH
    sampler = SOLIDERBatchSampler(
        RandomIdentitySampler(samples, global_batch, 4), cfg.SOLVER.SEED, rank, world, global_batch,
        minimum_steps_per_epoch=minimum_steps_per_epoch,
    )
    if sampler_wrapper is not None:
        sampler = sampler_wrapper(sampler)
    loader = DataLoader(images, batch_sampler=sampler, num_workers=cfg.DATALOADER.NUM_WORKERS, pin_memory=True)
    return loader, sampler


def make_holdout_loader(cfg, episode):
    query, gallery = episode
    loader = DataLoader(EvalImages(query + gallery, cfg), batch_size=cfg.TEST.IMS_PER_BATCH,
                        num_workers=cfg.DATALOADER.NUM_WORKERS, shuffle=False, pin_memory=True)
    return loader, len(query), len(gallery)
