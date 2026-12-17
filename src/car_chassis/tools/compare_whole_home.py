#!/usr/bin/env python3
"""对照同一规划地图下的三次完整清扫。全屋指标取清扫结束，局部掩膜取含回充轨迹。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from home_rooms import report

GROUPS = ('clear', 'boxes', 'repair')
LABELS = ('无箱对照', '仅绕行', '绕行并补扫')
ROOMS = ('书房兼客卧', '次卧', '厨房', '客厅')


def read_trial(root, group):
    directory = root / group
    paths = list(directory.glob('*_boustrophedon/metrics.json'))
    if len(paths) != 1:
        raise ValueError(f'{directory} 应仅有一轮完整实验')
    folder = paths[0].parent
    metrics = json.loads(paths[0].read_text())
    info = metrics['run_info']
    if not info['dynamic_avoidance'] or (group != 'clear' and
                                         info.get('detour_touchup', False) != (group == 'repair')):
        raise ValueError(f'{folder} 动态避障或补扫开关与组别不匹配')
    if metrics['end_reason'] != 'done' or not metrics['returned_to_dock']:
        raise ValueError(f'{folder} 未成功回充，请单独检查')
    boxes = [json.loads(line.split(' ', 1)[1])
             for line in (directory / 'cleaner.log').read_text().splitlines()
             if line.startswith('BOX_RESULT ')]
    if len(boxes) != (0 if group == 'clear' else 4) or any(
            not b['samples'] or 'removed' not in b for b in boxes):
        raise ValueError(f'{folder} 障碍物记录不全')
    with np.load(folder / 'passes.npz') as data:
        grid = dict(data)
    return folder, metrics, boxes, grid


def local_masks(grid, centers):
    """取原箱位周围 1.6 × 1.0 m 的固定地面窗口，互不重叠。"""
    floor = grid['floor']
    res = float(grid['res'])
    x = float(grid['x0']) + (np.arange(floor.shape[1]) + .5) * res
    y = float(grid['y0']) + (np.arange(floor.shape[0])[:, None] + .5) * res
    return [floor & (x >= a-.8) & (x < a+.8) & (y >= b-.5) & (y < b+.5)
            for a, b in centers]


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as out:
        csv.writer(out).writerows(rows)


def compare(root, plot=True):
    trials = [read_trial(root, group) for group in GROUPS]
    folders, metrics, boxes, grids = zip(*trials)
    reference = folders[0]
    grid = grids[0]
    # 房间排序会改变放箱顺序。按箱子所在的房间对齐，仍要求同一对照的触发顺序相同。
    expected = ['trial_study', 'trial_bedroom', 'trial_kitchen', 'trial_living']
    order = [b['name'] for b in boxes[1]]
    if sorted(order) != sorted(expected) or order != [b['name'] for b in boxes[2]]:
        raise ValueError('箱子名称或放箱顺序不一致')
    for events in boxes[1:]:
        events.sort(key=lambda b: expected.index(b['name']))
    centers = [b['center'] for b in boxes[1]]
    if centers != [b['center'] for b in boxes[2]]:
        raise ValueError('两组箱子位置不一致')
    for folder, other in zip(folders[1:], grids[1:]):
        if (folder / 'plan.csv').read_bytes() != (reference / 'plan.csv').read_bytes():
            raise ValueError('规划路径不一致')
        with np.load(folder / 'planning_map.npz') as m, np.load(reference / 'planning_map.npz') as ref:
            if any(not np.array_equal(m[k], ref[k]) for k in ref.files):
                raise ValueError('规划地图不一致')
        if any(not np.array_equal(grid[k], other[k]) for k in ('res', 'floor', 'x0', 'y0')):
            raise ValueError('地面统计栅格不一致')
    rows = [['实验', '清扫秒数', '清扫距离 m', '覆盖 m²', '地面覆盖 %', '可扫覆盖 %', '重复 %',
             '完成补扫次数（绕行后）', '重规划次数', '跳过段数', '静态碰撞', '卡困', '最小静态间隙 cm',
             '最小箱体间隙 cm', '总秒数（含回充）', '回充误差 cm']]
    for label, m, events, folder in zip(LABELS, metrics, boxes, folders):
        report(folder, plot=plot)
        end, info, finish = m['at_clean_end'], m['run_info'], m['at_finish']
        rows.append([label, m['clean_time_s'], end['path_length_m'], end['covered_area_m2'],
                     end['coverage_of_floor_pct'], end['coverage_of_reachable_pct'], end['repeat_rate_pct'],
                     info.get('detour_touchups_completed', 0), info['dynamic_replans'], info['skipped_segments'],
                     finish['collisions'], finish['stuck_events'], round(finish['min_clearance_m']*100, 2),
                     round(100*min(b['min_gap_m'] for b in events), 2) if events else '',
                     m['total_time_s'], round(m['final_dock_dist_m']*100, 2)])
    write_csv(root / '全屋指标.csv', rows)
    masks = local_masks(grid, centers)
    clear, detour, repair = [g['passes'] > 0 for g in grids]
    if (np.sum(masks, axis=0) > 1).any():
        raise ValueError('分析窗口重叠')
    lost = clear & ~detour
    recovered = lost & repair
    diff = [['局部（含回充）', '无箱组扫到但绕行组未扫 m²', '补扫组恢复 m²', '仍缺 m²',
             '恢复比例 %', '相对绕行组净增 m²', '绕行组最小箱体间隙 cm', '补扫组最小箱体间隙 cm']]
    cell_area = float(grid['res'])**2
    for room, zone, b, c in zip(ROOMS, masks, boxes[1], boxes[2]):
        missing = int((lost & zone).sum())
        back = int((recovered & zone).sum())
        net = int((repair & zone).sum()) - int((detour & zone).sum())
        diff.append([room, round(missing*cell_area, 5), round(back*cell_area, 5),
                     round((missing-back)*cell_area, 5), round(100*back/missing, 2) if missing else '',
                     round(net*cell_area, 5), round(b['min_gap_m']*100, 2), round(c['min_gap_m']*100, 2)])
    write_csv(root / '局部漏扫.csv', diff)
    if plot:
        plot_comparison(root, centers, grid, clear, detour, repair, diff)
    return rows, diff


def plot_comparison(root, centers, grid, clear, detour, repair, diff):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle

    ink, muted = '#18344A', '#47637C'
    colors = ['#d3dce1', '#f2f5f6', '#a1cfc9', '#e57837', '#097665']
    labels = ['墙体或家具', '未覆盖', '已覆盖', '相对无箱组缺失', '补扫组恢复']
    with plt.rc_context({'font.sans-serif': ['Noto Sans CJK JP', 'DejaVu Sans']}):
        fig = plt.figure(figsize=(13.2, 7.1), facecolor='white')
        fig.text(.045, .918, '临时障碍移走后，原车道还有多少漏扫？', size=21, weight='bold', color=ink)
        fig.text(.045, .86, '同一住宅和规划路线  /  Gazebo 地面真值  /  每幅图宽 1.6 m、高 1.0 m，含回充', size=11, color=muted)
        fig.text(.032, .615, '仅绕行', size=12, weight='bold', color=ink)
        fig.text(.032, .335, '追加补扫', size=12, weight='bold', color=ink)
        res = float(grid['res'])
        for i, ((x, y), values) in enumerate(zip(centers, diff[1:])):
            left = .112+i*.22
            fig.text(left+.1, .783, values[0], ha='center', weight='bold', color=ink, size=13)
            for row, covered in enumerate((detour, repair)):
                data = np.where(grid['floor'], np.where(covered, 2, 1), 0)
                data[clear & ~covered] = 3
                if row:
                    data[clear & ~detour & repair] = 4
                ax = fig.add_axes([left, .505-row*.28, .2, .243])
                h, w = data.shape
                x0, y0 = float(grid['x0']), float(grid['y0'])
                ax.imshow(data, extent=(x0, x0+w*res, y0, y0+h*res), origin='lower',
                          interpolation='nearest', cmap=ListedColormap(colors), vmin=0, vmax=4)
                ax.add_patch(Rectangle((x-.125, y-.125), .25, .25, ec=ink, lw=1.3,
                                       ls='--', fill=False))
                ax.set(xlim=(x-.8, x+.8), ylim=(y-.5, y+.5))
                ax.axis('off')
            fig.text(left+.1, .175, f'恢复 {values[2]:.3f} / {values[1]:.3f} m²',
                     ha='center', color=ink, size=10.5)
        legend = [Patch(fc=c, label=l) for c, l in zip(colors, labels)]
        legend.append(Patch(fill=False, ec=ink, ls='--', label='原箱位'))
        fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.51, .05), ncol=6,
                   frameon=False, fontsize=11, labelcolor=ink)
        fig.savefig(root / '局部补扫对比.png', dpi=130)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='含 clear、boxes 和 repair 的实验目录')
    args = parser.parse_args()
    for table in compare(args.root):
        for row in table:
            print(*row)
