#!/usr/bin/env python3
"""从 home.sdf 的 passes.npz 计算分区覆盖。统计截止仿真结束，含回充路程。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from build_home import DOCK

# 房间以隔墙中线和开放区域的分界线划分。顺序与俯视图从上到下、从左到右一致。
ROOMS = (
    ('主卧', 0, 0, 2.95, 4.30),
    ('次卧', 2.95, 0, 5.90, 3.10),
    ('书房兼客卧', 5.90, 0, 8.90, 3.10),
    ('客厅', 8.90, .85, 12.50, 4.30),
    ('走廊', 2.95, 3.10, 8.90, 4.30),
    ('主卫', 1.45, 4.30, 3.86, 6.15),
    ('公卫', 3.86, 4.30, 5.95, 6.15),
    ('餐区', 5.95, 4.30, 8.90, 5.95),
    ('玄关', 8.90, 4.30, 11.00, 7.05),
    ('储物间', 11.00, 4.48, 12.50, 7.05),
    ('家务区', 4.55, 6.15, 5.95, 8.45),
    ('厨房', 5.95, 5.95, 8.90, 8.45),
)


def room_masks(grid):
    floor = grid['floor']
    r = float(grid['res'])
    x = float(grid['x0']) + (np.arange(floor.shape[1]) + .5) * r + DOCK[0]
    y = DOCK[1] - float(grid['y0']) - (np.arange(floor.shape[0])[:, None] + .5) * r
    masks = {}
    for name, x1, y1, x2, y2 in ROOMS:
        masks[name] = floor & (x >= x1) & (x < x2) & (y >= y1) & (y < y2)
    masks['客厅'] |= floor & (x >= 11.) & (y >= 4.30) & (y < 4.48)
    if not np.array_equal(sum(masks.values()), floor):
        raise ValueError('分区和地面不吻合，请检查场景版本及充电点')
    return masks


def report(folder, plot=False):
    metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    if Path(metrics['world_file']).name != 'home.sdf':
        raise ValueError('仅支持 home.sdf 住宅场景')
    with np.load(folder / 'passes.npz') as grid:
        masks = room_masks(grid)
        passes = grid['passes']
        reach = grid['reach']
        r = float(grid['res'])
    rows = []
    for name, mask in masks.items():
        area = int(mask.sum()) * r**2
        covered = int((passes[mask] > 0).sum()) * r**2
        rows.append([name, round(area, 3), round(covered, 3), round(area-covered, 3),
                     round(100*covered/area, 2) if area else None,
                     round(int((mask & reach & (passes == 0)).sum()) * r**2, 3)])
    with (folder / 'room_coverage.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['分区（含回充）', '地面面积 m²', '已覆盖 m²', '未覆盖 m²', '覆盖率 %', '其中几何可扫但未覆盖 m²'])
        writer.writerows(rows)
    if plot:
        plot_rooms(folder, metrics['at_finish'], rows)
    return rows


def plot_rooms(folder, summary, rows):
    """以同一组栅格绘制实测结果，颜色区分几何死角与可能补扫的区域。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    with np.load(folder / 'passes.npz') as grid:
        r = float(grid['res'])
        u = float(grid['x0']) + DOCK[0]
        v = DOCK[1] - float(grid['y0'])
        floor, reach, passes = (grid[k] for k in ('floor', 'reach', 'passes'))
    h, w = floor.shape
    colors = ['#f6f6f2', '#cbd1d7', '#f39b61', '#82cbb9', '#247e77']
    labels = ['墙体、家具及室外', '几何不可扫', '可扫未扫', '覆盖一次', '多次覆盖']
    data = np.where(floor, np.where(reach, 2, 1), 0)
    data[floor & (passes == 1)] = 3
    data[floor & (passes > 1)] = 4

    ink, muted = '#163343', '#536978'
    with plt.rc_context({'font.sans-serif': ['Noto Sans CJK JP', 'DejaVu Sans']}):
        fig = plt.figure(figsize=(15, 8), facecolor='white')
        fig.text(.04, .91, '三卧住宅   /   分区清扫结果', weight='bold', size=22, color=ink)
        fig.text(.04, .855, f"地面覆盖率 {summary['coverage_of_floor_pct']:.2f}%     "
                 f"已覆盖 {summary['covered_area_m2']:.2f} / {summary['floor_area_m2']:.2f} m²"
                 "     统计含回充，不含建图", size=12, color=muted)
        ax = fig.add_axes([.04, .133, .545, .68])
        ax.imshow(data, extent=(u, u+w*r, v, v-h*r), cmap=ListedColormap(colors),
                  origin='lower', vmin=0, vmax=4, interpolation='nearest')
        ax.set(xlim=(-.25, 12.75), ylim=(8.7, -.25))
        ax.axis('off')
        for i, (_, x1, y1, x2, y2) in enumerate(ROOMS, 1):
            ax.text((x1+x2)/2, (y1+y2)/2, str(i), ha='center', va='center',
                    color='white', size=10, weight='bold',
                    bbox=dict(boxstyle='circle,pad=.35', fc=ink, ec='white', lw=1))
        ax.plot(*DOCK, marker='*', color='#ffcf4d', mec=ink, ms=16)
        ax.legend(handles=[Patch(facecolor=c, edgecolor='#dadada', label=l)
                           for c, l in zip(colors, labels)], ncol=5, frameon=False,
                  loc='upper center', bbox_to_anchor=(.5, -.03), handlelength=1.1,
                  columnspacing=1.2, fontsize=10)
        table = fig.add_axes([.61, .13, .36, .68])
        table.axis('off')
        table.set(xlim=(0, 1), ylim=(13, 0))
        for i, values in enumerate([['分区', '地面 m²', '覆盖率', '可扫未扫 m²']] + [
                [f'{j:02}   {row[0]}', f'{row[1]:.2f}', f'{row[4]:.1f}%', f'{row[5]:.2f}']
                for j, row in enumerate(rows, 1)]):
            table.axhspan(i, i+1, color=ink if not i else ('#f3f6f6' if i % 2 else 'white'))
            for col, (x, value) in enumerate(zip([.03, .51, .72, .97], values)):
                table.text(x, i+.5, value, va='center', ha='right' if col else 'left',
                           color=ink if i else 'white', size=11)
        fig.text(.61, .073, '星标为回充点。几何可扫区域中也可能存在通道过窄的情况。', size=10, color=muted)
        fig.savefig(folder / 'room_coverage.png', dpi=125)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='包含 metrics.json 和 passes.npz 的住宅实验目录')
    parser.add_argument('--plot', action='store_true', help='另存分区覆盖图')
    args = parser.parse_args()
    for row in report(args.run, args.plot):
        print(*row)
