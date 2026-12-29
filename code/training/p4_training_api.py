"""PersonViT backbone construction and benchmark-specific training settings."""

from pathlib import Path
import sys

from torch import nn


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT.parents[1]
UPSTREAM = ROOT / 'upstream/transreid_pytorch'
NATIVE = ROOT / 'native'
CONFIG = ROOT / 'config'
TRAINING_DATASETS = ('occluded_duke', 'market', 'msmt17', 'pduke')

for folder in (BUNDLE, UPSTREAM, NATIVE):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from official_ablation_data import EvalImages, OfficialBatchSampler, TrainImages


def make_config(dataset, data_root, pretrained, out, seed=1234, batch=None, workers=None, loss='joint'):
    """Read the bundled author's configuration and apply the frozen run overrides."""
    from config import cfg as published

    if dataset not in TRAINING_DATASETS:
        raise ValueError(f'Use a trained source from {TRAINING_DATASETS}')
    if loss not in ('joint', 'id', 'triplet'):
        raise ValueError('Unsupported identity / Triplet loss configuration')
    cfg = published.clone()
    cfg.merge_from_file(str(UPSTREAM / 'configs/occ_duke/vit_base.yml'))
    cfg.DATASETS.NAMES = 'occ_duke' if dataset == 'occluded_duke' else dataset
    cfg.DATASETS.ROOT_DIR = str(Path(data_root).expanduser().resolve())
    cfg.OUTPUT_DIR = str(Path(out).expanduser().resolve()) if out else ''
    cfg.MODEL.PRETRAIN_PATH = str(Path(pretrained).expanduser().resolve()) if pretrained else ''
    cfg.MODEL.PRETRAIN_HW_RATIO = 2
    cfg.MODEL.DEVICE_ID = '0,1'
    cfg.MODEL.ID_LOSS_WEIGHT = float(loss != 'triplet')
    cfg.MODEL.TRIPLET_LOSS_WEIGHT = float(loss != 'id')
    cfg.SOLVER.BASE_LR = 4e-4
    cfg.SOLVER.SEED = seed
    cfg.SOLVER.IMS_PER_BATCH = batch or (64 if dataset == 'occluded_duke' else 768)
    if workers is not None:
        cfg.DATALOADER.NUM_WORKERS = workers
    cfg.freeze()
    return cfg


def build_encoder(cfg, num_classes, initialize=True):
    """Construct the exact ViT-B/16, 768-D CLS descriptor, BNneck and ID head."""
    from model import make_model
    from official_ablation_model import OriginalPersonViT
    import verify_backbone

    local = cfg.clone()
    local.defrost()
    local.MODEL.PRETRAIN_CHOICE = 'none'
    local.freeze()
    model = make_model(local, num_class=num_classes, camera_num=0, view_num=0)
    if (len(model.base.blocks), model.base.embed_dim, model.base.patch_embed.num_y,
            model.base.patch_embed.num_x) != (12, 768, 16, 8):
        raise ValueError('The checkpoint expects the official 256×128 ViT-B/16')
    model.base.fc = nn.Identity()
    if initialize:
        if not cfg.MODEL.PRETRAIN_PATH:
            raise ValueError('Training needs the official PersonViT/LUPerson checkpoint0260.pth')
        verify_backbone.SOURCE = UPSTREAM / 'model/backbones/vit_pytorch.py'
        initial = verify_backbone.load_backbone(Path(cfg.MODEL.PRETRAIN_PATH))
        model.base.load_state_dict(initial.state_dict(), strict=True)
    return OriginalPersonViT(model)


def _occluded_location(data_root, folder):
    candidates = (data_root, data_root / 'Occluded_Duke', data_root / 'Occluded-Duke')
    for candidate in candidates:
        if (candidate / folder).is_dir():
            return candidate
    raise FileNotFoundError(f'Place Occluded_Duke under {data_root} with {folder}/')


def _occluded_rows(cfg, role):
    from p4_data import occluded_samples

    folder = dict(train='bounding_box_train', query='query', gallery='bounding_box_test')[role]
    root = _occluded_location(Path(cfg.DATASETS.ROOT_DIR), folder)
    return occluded_samples(root, (role,))[role]


def train_roster(cfg, dataset):
    """Return the ordered native training tuples (path, reindexed PID, camera, view)."""
    if dataset == 'occluded_duke':
        return _occluded_rows(cfg, 'train')
    from p4_data import build_manifest

    manifest = build_manifest(dataset, Path(cfg.DATASETS.ROOT_DIR))
    ordered = manifest['train']
    labels = {pid: index for index, pid in enumerate(sorted({row[1] for row in ordered}))}
    return [(path, labels[pid], camera if camera >= 0 else group, 1)
            for path, pid, camera, _, group in ordered]


def eval_roster(cfg, dataset):
    """Return official query-then-gallery rows and the query count."""
    if dataset == 'occluded_duke':
        query = _occluded_rows(cfg, 'query')
        gallery = _occluded_rows(cfg, 'gallery')
        return query + gallery, len(query)
    from p4_data import build_manifest

    manifest = build_manifest(dataset, Path(cfg.DATASETS.ROOT_DIR))
    query, gallery = manifest['query'], manifest['gallery']
    return [(path, pid, camera, group) for path, pid, camera, _, group in query + gallery], len(query)
