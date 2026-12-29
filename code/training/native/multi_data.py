"""Build audited train and single-query evaluation manifests from original ReID data."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


MARKET = re.compile(r'(-?\d+)_c([1-6])s(\d+)_(\d+)_\d+\.jpg(?:\.jpg)?', re.I)
# Per-camera sequence lengths published by the st-ReID authors for Market.
MARKET_SEQUENCE_LENGTHS = (
    (72681, 74546, 74881, 74661, 74891, 54346),
    (163691, 164677, 98102),
    (161708, 161769, 104469),
    (72107, 72373, 74810, 74541, 74910, 50616),
    (161095, 161724, 103487),
    (87551, 131268, 95817, 30952),
)
EXPECTED = {
    'market': (12936, 3368, 15913, 751),
    'msmt17': (32621, 11659, 82161, 1041),
    'pduke': (12927, 2163, 9053, 665),
    'occ_reid': (0, 1000, 1000, 0),
    'partial_reid': (0, 300, 300, 0),
    'partial_ilids': (0, 119, 119, 0),
}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as handle:
        json.dump(document, handle, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        handle.write('\n')
    Path(handle.name).replace(path)


def market_rows(root, role):
    directory = root / {'train': 'bounding_box_train', 'query': 'query', 'gallery': 'bounding_box_test'}[role]
    for path in sorted(directory.glob('*.jpg')):
        match = MARKET.fullmatch(path.name)
        if not match:
            raise ValueError(f'Unexpected Market basename {path.name}')
        pid, camera, sequence, frame = map(int, match.groups())
        if pid == -1:
            continue
        lengths = MARKET_SEQUENCE_LENGTHS[camera - 1]
        if not 1 <= sequence <= len(lengths):
            raise ValueError(f'Unknown Market camera/sequence {path.name}')
        absolute_frame = frame + sum(lengths[:sequence - 1])
        yield [str(path), pid, camera - 1, absolute_frame, camera - 1]


def msmt_rows(root, role):
    files = ('train', 'val') if role == 'train' else (role,)
    images = (root / ('train' if role == 'train' else 'test')).resolve(strict=True)
    for kind in files:
        for line in (root / f'list_{kind}.txt').read_text().splitlines():
            relative, label = line.split()
            if Path(relative).is_absolute() or '..' in Path(relative).parts:
                raise ValueError(f'Invalid relative MSMT17 crop path {relative}')
            path = images / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            camera = int(Path(relative).name.split('_')[2])
            if not 1 <= camera <= 15:
                raise ValueError(f'Invalid MSMT17 camera {relative}')
            yield [str(path), int(label), camera - 1, -1, camera - 1]


def role_rows(dataset, root, role):
    if dataset == 'pduke':
        stems = [('train/occluded_body_images', 0), ('train/whole_body_images', 1)] if role == 'train' else [
            (f'test/{"occluded" if role == "query" else "whole"}_body_images', 0 if role == 'query' else 1)]
    elif role == 'train':
        return
    elif dataset == 'partial_ilids':
        stems = [('Probe', 0)] if role == 'query' else [('Gallery', 1)]
    else:
        partial = 'occluded' if dataset == 'occ_reid' else 'partial'
        stems = [(f'{partial}_body_images', 0)] if role == 'query' else [('whole_body_images', 1)]
    for relative, group in stems:
        folder = (root / relative).resolve(strict=True)
        paths = sorted(path for path in folder.rglob('*')
                       if path.is_file() and path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.tif', '.tiff'))
        for path in paths:
            pid = int(path.stem.split('_')[0])
            if dataset == 'pduke' and role != 'train':
                pid += 1000000
            yield [str(path), pid, -1, -1, group]


def validate(dataset, train, query, gallery):
    train_ids = {row[1] for row in train}
    observed = (len(train), len(query), len(gallery), len(train_ids))
    if observed != EXPECTED[dataset]:
        raise ValueError(f'{dataset} split must match publisher counts {EXPECTED[dataset]}; observed {observed}')
    paths = {role: {row[0] for row in rows} for role, rows in (('train', train), ('query', query), ('gallery', gallery))}
    if any(len(paths[role]) != len(rows) for role, rows in (('train', train), ('query', query), ('gallery', gallery))):
        raise ValueError('Duplicate paths in an official split')
    if any(paths[left] & paths[right] for left, right in (('train', 'query'), ('train', 'gallery'), ('query', 'gallery'))):
        raise ValueError('Official splits share files')
    if dataset != 'msmt17' and train_ids & {row[1] for row in query + gallery}:
        raise ValueError('Training identities overlap test labels')
    gallery_cameras = defaultdict(set)
    for _, pid, _, _, metric_camera in gallery:
        gallery_cameras[pid].add(metric_camera)
    valid_queries = sum(bool(gallery_cameras[pid] - {metric_camera}) for _, pid, _, _, metric_camera in query)
    if valid_queries == 0:
        raise ValueError('Official protocol has no valid queries')
    return observed, valid_queries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=tuple(EXPECTED), required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.data.expanduser().resolve(strict=True)
    parse = {'market': market_rows, 'msmt17': msmt_rows}.get(args.dataset)
    if parse is None:
        parse = lambda root, role: role_rows(args.dataset, root, role)
    train, query, gallery = [list(parse(root, role)) for role in ('train', 'query', 'gallery')]
    counts, valid = validate(args.dataset, train, query, gallery)
    source = args.dataset if train else 'market'
    manifest = dict(dataset=args.dataset, source=source, root=str(root), train=train, query=query, gallery=gallery,
                    counts=dict(zip(('train', 'query', 'gallery', 'train_ids'), counts)), valid_queries=valid,
                    protocol='personvit_single_query_cross_camera' if args.dataset in ('market','msmt17') else 'published_partial_to_whole',
                    synchronized_frames=args.dataset == 'market')
    save(args.output, manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key not in ('train', 'query', 'gallery')}))


if __name__ == '__main__':
    main()
