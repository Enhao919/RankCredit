"""Build ordered Re-ID splits from local benchmark directories."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
TRAINING = ROOT / 'code' / 'training'
CROP_FOLDERS = {
    'occluded_duke': ('Occluded_Duke', 'Occluded-Duke'),
    'market': ('Market-1501-v15.09.15', 'Market-1501', 'market'),
    'pduke': ('Partial-DukeMTMC-reID', 'pduke'),
    'msmt17': ('MSMT17_V1', 'MSMT17', 'msmt17'),
    'partial_reid': ('Partial-REID', 'partial_reid', 'Partial-REID_Dataset'),
    'occ_reid': ('Occluded-REID', 'occ_reid', 'Occluded_REID'),
    'partial_ilids': ('Partial-iLIDS', 'partial_ilids', 'Partial_iLIDS'),
}
DUKE_FOLDERS = dict(train='bounding_box_train', query='query', gallery='bounding_box_test')
DUKE_NAME = re.compile(r'(\d+)_c([1-8])_f(\d+)\.jpg')
DUKE_SPLIT_SHA256 = {
    'train': '73ac4c2ab2c1c3b5a3e512cad815aa8bb157a13e91165b12fecb81a4bd3a5da2',
    'query': '956314fb22fec9298529e4b4b28af871279b7359e0c99b0cafee30d39a3b62f3',
    'gallery': '091ba192f88fe0573d4d5d500dc79e8b03010e93dd4d31c8a6af1642f525fa8f',
}
DUKE_ROSTER_SHA256 = {
    'train': '60e1b8027d221f3ada3ec4d64a9eea2963c25b2175468b21cd4af54de3160394',
    'query': '2ef150c993aa6549dbd8dc273fef3e5841b0299a075c6239810d3846cad20a6d',
    'gallery': '2ec7772e1f84ff8d21a7267acba73e2eaabff3b2f7b1fd86abe22b66eb342bd4',
}


def native_reader():
    source = TRAINING / 'native' / 'multi_data.py'
    spec = importlib.util.spec_from_file_location('p4_original_multi_data', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dataset_directory(dataset, data_root):
    root = Path(data_root).expanduser().resolve(strict=True)
    for name in CROP_FOLDERS[dataset]:
        candidate = root / name
        if candidate.is_dir():
            return candidate.resolve(strict=True)
    return root


def occluded_samples(root, splits=tuple(DUKE_FOLDERS)):
    """Return (path, identity, camera, view) rows for each Occluded-Duke split."""
    roster_path = root / 'roster.json'
    roster = json.loads(roster_path.read_text(encoding='utf-8')) if roster_path.is_file() else None
    roles = {}
    for role in splits:
        directory = root / DUKE_FOLDERS[role]
        if not directory.is_dir():
            raise FileNotFoundError(f'Missing Occluded-Duke split: {directory}')
        names = sorted(path.name for path in directory.glob('*.jpg') if path.is_file())
        if sha256('\n'.join(names).encode()).hexdigest() != DUKE_SPLIT_SHA256[role]:
            raise ValueError(f'{directory} does not match the published Occluded-Duke {role} split')
        if roster is not None:
            rows = roster[role]
            digest = sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()
            if digest != DUKE_ROSTER_SHA256[role]:
                raise ValueError(f'{roster_path} has a different historical Occluded-Duke {role} order or labels')
        else:
            parsed = {name: tuple(map(int, DUKE_NAME.fullmatch(name).groups())) for name in names}
            people = {pid for pid, _, _ in parsed.values()}
            labels = {pid: index for index, pid in enumerate(sorted(people))}
            rows = []
            for name, (pid, camera, _) in parsed.items():
                rows.append((name, labels[pid] if role == 'train' else pid, camera - 1, 1))
        roles[role] = [(str(directory / name), pid, camera, view) for name, pid, camera, view in rows]
    return roles


def occluded_rows(root):
    roles = {}
    for role, samples in occluded_samples(root).items():
        rows = []
        for path, pid, camera, _ in samples:
            frame = int(DUKE_NAME.fullmatch(Path(path).name)[3])
            rows.append([path, pid, camera, frame, camera])
        roles[role] = rows
    counts = dict(train=len(roles['train']), query=len(roles['query']), gallery=len(roles['gallery']),
                  train_ids=len({row[1] for row in roles['train']}))
    if tuple(counts.values()) != (15618, 2210, 17661, 702):
        raise ValueError('Occluded-Duke roster count differs from the locked protocol')
    return dict(**roles, counts=counts, valid_queries=2210,
                protocol='personvit_single_query_cross_camera', synchronized_frames=True)


def build_manifest(dataset, data_root, output=None):
    root = dataset_directory(dataset, data_root)
    historic = native_reader()
    if dataset == 'occluded_duke':
        manifest = occluded_rows(root)
    else:
        parser = {'market': historic.market_rows, 'msmt17': historic.msmt_rows}.get(dataset)
        roles = ('train', 'query', 'gallery')
        train, query, gallery = [
            list(parser(root, role) if parser else historic.role_rows(dataset, root, role)) for role in roles
        ]
        counts, valid = historic.validate(dataset, train, query, gallery)
        manifest = dict(train=train, query=query, gallery=gallery, valid_queries=valid,
                        counts=dict(zip((*roles, 'train_ids'), counts, strict=True)),
                        protocol=('personvit_single_query_cross_camera'
                                  if dataset in ('market', 'msmt17') else 'published_partial_to_whole'),
                        synchronized_frames=dataset == 'market')
    manifest.update(dataset=dataset, source=dataset if manifest['train'] else 'market', root=str(root))
    if output is not None:
        historic.save(output, manifest)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=CROP_FOLDERS, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = build_manifest(args.dataset, args.data_root, args.output)
    print(json.dumps({key: value for key, value in manifest.items() if key not in DUKE_FOLDERS}, indent=2))
