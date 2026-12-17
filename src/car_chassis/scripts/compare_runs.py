#!/usr/bin/env python3
"""
对比几次清扫的结果：读各次的 metrics.json + timeseries.csv，打印指标对照表，并画"覆盖率随时间"图。

用法：
  compare_runs.py <结果目录1> <结果目录2> ... [-o 输出前缀]
  例：compare_runs.py ~/sweeplab-ros2/cleaning_runs/*_boustrophedon ~/sweeplab-ros2/cleaning_runs/*_random_bounce
输出：<前缀>.csv（指标对照表）、<前缀>.png（覆盖率曲线）。不依赖 ROS。
"""
import argparse
import csv
import json
import os

LABEL = {'boustrophedon': '弓字形（SLAM 地图规划）', 'random_bounce': '随机碰撞（无地图）'}
# 参考调色板的前两个分类色（蓝、橙），图里每条线还有端点文字标注，不只靠颜色区分
COLORS = ['#257de0', '#f47230', '#00b894']


def load(d):
    with open(os.path.join(d, 'metrics.json'), encoding='utf-8') as f:
        m = json.load(f)
    ts = []
    with open(os.path.join(d, 'timeseries.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['phase'] == 'cleaning':
                ts.append((float(r['t_s']), float(r['coverage_floor_pct'])))
    # timeseries 每 5 s 一行，补上清扫结束那一刻的值，曲线终点与 metrics.json 一致
    ts.append((float(m['clean_time_s']), float(m['at_clean_end']['coverage_of_floor_pct'])))
    return m, ts


def row(d, m):
    c = m['at_clean_end']
    t = m['time_to_coverage_s']
    return {'run': os.path.basename(os.path.normpath(d)), 'strategy': m['strategy'],
            'clean_time_min': round(m['clean_time_s'] / 60, 1),
            'coverage_pct': c['coverage_of_floor_pct'],
            'coverage_reachable_pct': c['coverage_of_reachable_pct'],
            'repeat_rate_pct': c['repeat_rate_pct'], 'mean_passes': c['mean_passes'],
            'path_m': c['path_length_m'], 'collisions': c['collisions'],
            'near_misses': c.get('near_misses', ''),
            'contact_time_s': c['contact_time_s'], 'stuck_events': c['stuck_events'],
            'returned_to_dock': m['returned_to_dock'],
            't80_min': round(t['80%'] / 60, 1) if t.get('80%') is not None else '',
            't90_min': round(t['90%'] / 60, 1) if t.get('90%') is not None else ''}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('-o', '--out', default='compare')
    a = ap.parse_args()
    data = [(d, *load(d)) for d in a.runs]
    rows = [row(d, m) for d, m, _ in data]
    with open(a.out + '.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for fam in ('Noto Sans CJK SC', 'Noto Sans CJK JP', 'Droid Sans Fallback'):
        if fam in names:
            plt.rcParams['font.family'] = fam
            break
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, (d, m, ts) in enumerate(data):
        if not ts:
            continue
        col = COLORS[k % len(COLORS)]
        x = [t / 60 for t, _ in ts]
        y = [c for _, c in ts]
        name = LABEL.get(m['strategy'], m['strategy'])
        ax.plot(x, y, color=col, lw=2, label=name)
        ax.annotate(f'{y[-1]:.1f}%', (x[-1], y[-1]), xytext=(4, 0), textcoords='offset points',
                    va='center', fontsize=9, color='#191919')
    ax.set_xlabel('清扫时间（分钟）')
    ax.set_ylabel('覆盖率（% 地面面积）')
    ax.set_ylim(0, 100)
    ax.set_xlim(left=0)
    ax.grid(True, color='#e6e6e6', lw=0.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc='lower right')
    ax.set_title('覆盖率随时间变化（Gazebo 10×10 m 测试房间，单次运行）', fontsize=11)
    fig.text(0.01, -0.02, '覆盖 = 车身投影扫过的地面；仿真规划效果，不等于真实家庭清洁率',
             fontsize=8, color='#666666')
    fig.savefig(a.out + '.png', dpi=130, bbox_inches='tight')
    print('saved', a.out + '.png', a.out + '.csv')


if __name__ == '__main__':
    main()
