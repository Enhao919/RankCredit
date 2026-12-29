"""Render formal P4 sensitivity or robustness curves using compact metric tables."""
from argparse import ArgumentParser
from collections import defaultdict
from html import escape
from math import ceil
from pathlib import Path
import csv
import json


SENSITIVITY = (
    ('A4 range gain', 'held development', ('gain_050', 'uniform', 'gain_100'), ('.50', '.75', '1.00')),
    ('Candidate count C', 'held development', ('c40', 'uniform', 'c70'), ('40', '50', '70')),
    ('Reference count R', 'held development', ('r4', 'uniform', 'r12'), ('4', '8', '12')),
    ('A4 restart probability', 'held development', ('restart_025', 'uniform', 'restart_075'), ('.25', '.50', '.75')),
    ('Q49 replacements', 'held development', ('time_joint_no_admission', 'uniform', 'admission_2'), ('0', '1', '2')),
    ('Rank utility multiplier', 'official', ('rank_weight_halved', 'P4_strict', 'rank_weight_doubled'), ('0.5×', '1×', '2×')),
)
LABELS = dict(personvit_cls='PersonViT CLS', o04_cls='O04 CLS', p4_strict='Strict P4')
COLORS = ('#0C597A', '#AB4A22', '#38743E')
METRICS = (('rank1', 'Rank-1'), ('mAP', 'mAP'))


def rows(path):
    if path.suffix.lower() != '.csv':
        raise ValueError('Expected a CSV table')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def replay_rows(path, protocol):
    record = json.loads(path.read_text(encoding='utf-8'))
    expected_scope = 'development' if protocol == 'held development' else 'official'
    if record['scope'] != expected_scope:
        raise ValueError(f'Expected {expected_scope} replay results in {path}')
    for name, result in record['results'].items():
        experiment = 'P4_strict' if name == 'F11110' else name
        yield dict(protocol=protocol, experiment=experiment,
                   **{key: 100 * result['score'][key] for key, _ in METRICS})


def sensitivity(records):
    table = {(row['protocol'], row['experiment']): row for row in records}
    panels = []
    for title, protocol, methods, x in SENSITIVITY:
        lines = []
        for metric, label in METRICS:
            values = [float(table[(protocol, method)][metric]) for method in methods]
            delta = [value-values[1] for value in values]
            lines.append((label, delta))
        limit = max(.5, ceil(2*max(abs(y) for _, scores in lines for y in scores))/2)
        panels.append((title, 'Change (pp)', x, (-limit, limit), lines))
    return draw(panels)


def normalized_robustness(path):
    if path.suffix.lower() == '.csv':
        records = rows(path)
        for record in records:
            case = record.get('case') or record.get('scenario') or record.get('condition')
            if case is None:
                case = f"{record['mask_position']}_{int(record['mask_percent']):02d}"
            yield case, record.get('method') or record.get('experiment'), record
    else:
        for case, record in json.loads(path.read_text(encoding='utf-8')).items():
            for method, value in record['results'].items():
                yield case, method, {metric: 100*value['score'][metric] for metric, _ in METRICS}


def robustness(records):
    table = defaultdict(dict)
    for case, name, record in records:
        band, size = case.rsplit('_', 1)
        table[(band, name)][int(size)] = {metric: float(record[metric]) for metric, _ in METRICS}
    panels = []
    levels = [10, 20, 30, 40, 50]
    for metric, label in METRICS:
        for position in ('upper', 'middle', 'lower'):
            lines = [(display, [table[(position, name)][level][metric] for level in levels])
                     for name, display in LABELS.items()]
            panels.append((f'{position.title()} mask', f'{label} (%)', [f'{level}%' for level in levels],
                           (10, 100), lines))
    return draw(panels)


def label(x, y, value, *, anchor='start', size=12):
    return f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size}">{escape(str(value))}</text>'


def draw(panels):
    width, height, panel_width, panel_height = 960, 500, 302, 216
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial, sans-serif" fill="#14262f">',
    ]
    for index, (heading, ylabel, labels, limits, lines) in enumerate(panels):
        left = 58 + panel_width*(index % 3)
        top = 52 + panel_height*(index//3)
        plot_width, plot_height = 236, 140
        bottom = top + plot_height
        low, high = limits
        axis_x = [left + plot_width*i/(len(labels)-1) for i in range(len(labels))]
        y_ticks = [low + (high-low)*i/4 for i in range(5)]
        out.extend((label(left, top-23, ylabel, size=11), label(left+plot_width/2, top-11, heading, anchor='middle', size=14)))
        for tick in y_ticks:
            y = top + plot_height*(high-tick)/(high-low)
            out.extend((f'<path d="M {left} {y:g} h {plot_width}" stroke="#dde3e6"/>',
                        label(left-7, y+4, f'{tick:g}', anchor='end', size=10)))
        out.append(f'<path d="M {left} {top} V {bottom} H {left+plot_width}" stroke="#59666b" fill="none"/>')
        for x, tag in zip(axis_x, labels, strict=True):
            out.append(label(x, bottom+20, tag, anchor='middle', size=11))
        for color, (_, values) in zip(COLORS, lines):
            coordinates = [(x, top + plot_height*(high-y)/(high-low)) for x, y in zip(axis_x, values, strict=True)]
            points = ' '.join(f'{x:.2f},{y:.2f}' for x, y in coordinates)
            out.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2" fill="none"/>')
            out.extend(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.1" fill="{color}"/>' for x, y in coordinates)
    for index, (color, (name, _)) in enumerate(zip(COLORS, panels[0][-1])):
        x = 46 + index*145
        out.extend((f'<path d="M {x} 474 h 22" stroke="{color}" stroke-width="2"/>', label(x+28, 478, name)))
    return '\n'.join((*out, '</g>', '</svg>')) + '\n'


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--sensitivity-csv', type=Path)
    parser.add_argument('--held-json', type=Path, help='Sensitivity replay metrics from the held split')
    parser.add_argument('--official-json', type=Path, help='Rank utility replay metrics from the official split')
    parser.add_argument('--robustness-csv', type=Path)
    parser.add_argument('--robustness-json', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not (args.sensitivity_csv or args.held_json or args.official_json or args.robustness_csv or args.robustness_json):
        parser.error('Choose at least one study to draw')
    if bool(args.held_json) != bool(args.official_json):
        parser.error('Pass both --held-json and --official-json for sensitivity plots')
    if args.sensitivity_csv and args.held_json:
        parser.error('Choose one input for the sensitivity plots')
    if args.robustness_csv and args.robustness_json:
        parser.error('Choose one input for the robustness plots')
    args.out.mkdir(parents=True, exist_ok=True)
    figures = {}
    if args.sensitivity_csv:
        figures['Occluded-Duke_sensitivity'] = sensitivity(rows(args.sensitivity_csv))
    if args.held_json:
        figures['Occluded-Duke_sensitivity'] = sensitivity([
            *replay_rows(args.held_json, 'held development'),
            *replay_rows(args.official_json, 'official'),
        ])
    if args.robustness_csv or args.robustness_json:
        figures['Occluded-Duke_robustness'] = robustness(normalized_robustness(
            args.robustness_csv or args.robustness_json))
    for name, markup in figures.items():
        (args.out / f'{name}.svg').write_text(markup, encoding='utf-8')


if __name__ == '__main__':
    main()
