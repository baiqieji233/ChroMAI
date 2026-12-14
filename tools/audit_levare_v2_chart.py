"""Read chart geometry and optionally test a Levare v2 reader without training."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
import torch

from maichart.composer_v2.checkpoint import inspect_payload, read
from maichart.composer_v2.chart_dialect import normalize_training_chart
from maichart.event_timing import parse_event_chart
from maichart.levare.author_context import PATTERNS, STROKES, Sections
from maichart.levare.group_data import (PARALLEL_INDEX, PARALLEL_WIDTH, PARALLEL_RELATIONS, observations)
from maichart.levare.groups import ConfigurationGroups
from maichart.tempo_clock import TempoClock


NAMES = dict(zip((*PATTERNS, *PARALLEL_RELATIONS),
                 ('相邻键楼梯', '两键交互', '轴交互', '位移交互',
                  '双押同向位移', '双押反向位移', '双线折返', '双押一侧定点')))


def load_reader(path):
    payload = read(path)
    status = inspect_payload(payload)
    if not status['valid']:
        raise ValueError(status['error'])
    config = status['model_config']
    if not config.get('levare_author_context'):
        raise ValueError('请使用含分段成稿记忆的 Levare v2 权重。省略 --checkpoint 可以只检查谱面结构。')
    reader = ConfigurationGroups(config['d_model'], parallel_sweeps=True, author_context=True,
                                 preparation=config.get('levare_preparation', False),
                                 reprise=config.get('levare_reprise', False),
                                 motion_reprise=config.get('levare_motion_reprise', False),
                                 phrasing=config.get('levare_phrasing', False))
    reader.load_state_dict({k.removeprefix('levare_group.'): v for k,v in payload['model_state_dict'].items()
                            if k.startswith('levare_group.')}, strict=True)
    return reader.eval()


def longest_run(mask, seconds):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    if not len(edges):
        return None
    runs = edges.reshape(-1, 2)
    low, high = runs[np.argmax(runs[:, 1] - runs[:, 0])]
    return [round(float(seconds[low]), 4), round(float(seconds[high-1]), 4)]


@torch.inference_mode()
def audit(doc, reader=None):
    original = len(doc.points)
    doc, edits = normalize_training_chart(doc)
    if not doc.points:
        raise ValueError('这个难度没有落音。')
    clock = TempoClock(doc.tempo_changes, doc.audio_first)
    seconds = np.asarray([clock.at(p.beat) for p in doc.points])
    # Geometry and timing depend only on the score. No audio cache, inferred
    # section or selected hand can affect this check. Ignore the journal.
    section = Sections((0., max(float(seconds[-1]), 0.)), (0,), (0.,))
    values = observations(doc.points, clock, parallel_sweeps=True, sections=section)
    facts = values[:, :PARALLEL_WIDTH]
    strokes = values[:, -len(STROKES):]
    observed = {name: strokes[:, i].astype(bool) for i, name in enumerate(PATTERNS)}
    observed.update({name: facts[:, PARALLEL_INDEX[name]].astype(bool) for name in PARALLEL_RELATIONS})
    details = {k: dict(label=NAMES[k], total=int(mask.sum()), longest_match_sec=longest_run(mask, seconds))
               for k,mask in observed.items()}
    if reader is not None:
        data = reader.masked_recognition(torch.from_numpy(facts).float(),
            strokes=torch.from_numpy(strokes).float(), breakdown=True, multilabel=True)
        n = len(reader.review_relations)
        for k, row in details.items():
            i = reader.review_relations.index(k)
            hits, calls = int(data[2+2*n+i]), int(data[2+3*n+i])
            row.update(detected=hits, missed=row['total']-hits, false_positives=calls-hits)
    # These ranges summarize overlapping support. They do not change the
    # writer's controls and are not claims about an actual player's hands.
    supported = observed['adjacent_run'] | observed['paired_sweep'] | observed['counter_sweep'] | observed['anchored_sweep']
    sweeping, separate = strokes[:, 4] > .5, strokes[:, 5] > .5
    readings = dict(continuous=int((supported & sweeping & ~separate).sum()),
                    individual=int((supported & separate & ~sweeping).sum()),
                    either=int((supported & sweeping & separate).sum()),
                    unclear=int((supported & ~sweeping & ~separate).sum()))
    # Half-open real-time window. Subtract a tolerance so a beat exactly
    # one second later cannot be counted twice due to float rounding.
    density = np.searchsorted(seconds, seconds + 1. - 1.e-7) - np.arange(len(seconds))
    peak = int(density.argmax())
    changes = sum(a.bpm != b.bpm for a, b in zip(doc.tempo_changes, doc.tempo_changes[1:]))
    return dict(title=doc.title, difficulty=doc.difficulty, level=doc.level, groups=len(doc.points),
                original_groups=original, normalization=edits, tempo_changes=changes,
                peak_groups_per_sec=int(density[peak]), peak_start_sec=round(float(seconds[peak]), 4),
                relations=details, execution_support=readings)


def main():
    cli = ArgumentParser(description='检查已写谱面中的移动与交互。按可确认关系的落音组计数。')
    cli.add_argument('maidata', type=Path)
    cli.add_argument('--difficulty', type=int, default=5, help='谱面难度槽，MASTER 用 5，Re:MASTER 用 6')
    cli.add_argument('--checkpoint', type=Path, help='可选，使用 CPU 做遮挡标签后的辨认测试')
    cli.add_argument('--json', action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    result = audit(parse_event_chart(args.maidata, args.difficulty),
                   load_reader(args.checkpoint) if args.checkpoint else None)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return
    print(f"{result['title']}  难度槽 {args.difficulty}  共 {result['groups']} 组落音")
    print(f"实际变速 {result['tempo_changes']} 次，最密的 1 秒从 {result['peak_start_sec']:.3f} 秒开始，"
          f"共有 {result['peak_groups_per_sec']} 组落音。")
    edits = result['normalization']
    if any(edits.values()):
        print(f"按训练规则规范化 {edits['normalized_atoms']} 处，略过无头星 {edits['headless_slide']} 处、"
              f"未支持写法 {edits['unsupported']} 处。原谱未改动。")
    print('从足以确认关系的那一组开始计数。同一落音组可以有多种关系。')
    for row in result['relations'].values():
        line = f"{row['label']}  {row['total']} 组"
        if 'detected' in row:
            line += f"  认出 {row['detected']}  漏掉 {row['missed']}  误报 {row['false_positives']}"
        if row['longest_match_sec']:
            a, b = row['longest_match_sec']
            line += f"  最长连续匹配位于 {a:.3f}–{b:.3f} 秒"
        print(line)
    moves = result['execution_support']
    print(f"按节奏和移动估计，偏连扫 {moves['continuous']}，偏逐组按 {moves['individual']}，"
          f"两者均可 {moves['either']}，依据不足 {moves['unclear']}。")
    print('以上核对谱面结构。具体用手、实机手感和模型创作质量要另外评估。')


if __name__ == '__main__':
    main()
