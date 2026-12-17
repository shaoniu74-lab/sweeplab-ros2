#!/usr/bin/env python3
"""比较相同静态地图、相同箱位下的两版住宅规划。地面分区与边带使用含回充的真值。"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from compare_whole_home import GROUPS, LABELS, read_trial, write_csv
from home_rooms import room_masks


def edge_mask(grid):
    """到非地面格中心不超过 20 cm 的地面，包括墙和落地家具边缘。"""
    floor = grid['floor']
    dist = cv2.distanceTransform(floor.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return floor & (dist * float(grid['res']) <= .20)


def compare(baseline, current):
    totals = [['场景', '版本', '地面覆盖率 %', '几何可扫覆盖率 %', '重复率 %', '面积 m²', '时间 s',
               '路程 m', '含回充边带已扫 m²', '含回充边带覆盖率 %', '含回充静态碰撞', '回充误差 cm']]
    rooms = [['场景', '分区（含回充）', '原覆盖 %', '新覆盖 %', '净增 m²', '边带净增 m²',
              '原重复面积 m²', '新重复面积 m²']]
    for group, label in zip(GROUPS, LABELS):
        old, new = [read_trial(path, group) for path in (baseline, current)]
        with np.load(old[0]/'planning_map.npz') as a, np.load(new[0]/'planning_map.npz') as b:
            if any(not np.array_equal(a[k], b[k]) for k in a.files):
                raise ValueError('输入地图不同')
        if any(not np.array_equal(old[3][k], new[3][k]) for k in ('floor', 'reach', 'x0', 'y0', 'res')):
            raise ValueError('地面栅格不同')
        if {b['name']: b['center'] for b in old[2]} != {b['name']: b['center'] for b in new[2]}:
            raise ValueError('放箱位置不同')
        grid = old[3]
        edge = edge_mask(grid)
        area = float(grid['res'])**2
        for version, (_, m, _, g) in zip(('原版', '分区与沿墙'), (old, new)):
            s = m['at_clean_end']
            border = int((g['passes'][edge] > 0).sum())
            totals.append([label, version, s['coverage_of_floor_pct'], s['coverage_of_reachable_pct'],
                           s['repeat_rate_pct'], s['covered_area_m2'], m['clean_time_s'], s['path_length_m'],
                           round(border*area, 4), round(100*border/edge.sum(), 2),
                           m['at_finish']['collisions'], round(m['final_dock_dist_m']*100, 2)])
        visits = [old[3]['passes'], new[3]['passes']]
        for name, mask in room_masks(grid).items():
            cov = [(v[mask] > 0).sum() for v in visits]
            side = [(v[mask & edge] > 0).sum() for v in visits]
            rooms.append([label, name, *(round(100*k/mask.sum(), 2) for k in cov),
                          round((cov[1]-cov[0])*area, 4), round((side[1]-side[0])*area, 4),
                          *(round((v[mask] > 1).sum()*area, 4) for v in visits)])
        if group == 'repair':
            diagnose(current, new, room_masks(grid))
            draw(current, grid['floor'], visits, totals[-2:])
    write_csv(current/'规划版本对照.csv', totals)
    write_csv(current/'分区变化.csv', rooms)
    return totals, rooms


def mapped_floor(trial):
    """按保存的规划图重建可清扫范围，投到真值格心。仅适用于圆车和默认二倍细分。"""
    from coverage_cleaner import body_kernel, cspace_free, nearest_free, obstacle_mask
    from coverage_cleaner import corner_free, corner_mask, planning_origin
    path, metrics, _, grid = trial
    settings = metrics['settings']
    dock = settings['dock']
    body = settings['body_shape']
    if body['shape'] != 'circle':
        raise ValueError('只支持圆形扫地机')
    with np.load(path/'planning_map.npz') as m:
        ox, oy, res = (float(m[k]) for k in ('ox', 'oy', 'res'))
        data = m['data']
        obstacles = obstacle_mask(data).repeat(2, 0).repeat(2, 1)
    start = (2*int(np.floor((dock[1]-oy)/res))+1, 2*int(np.floor((dock[0]-ox)/res))+1)
    res /= 2
    margin = metrics['run_info']['plan_margin_m']
    corners = metrics['run_info'].get('corner_grid', False)
    if corners:
        free = corner_free(corner_mask(obstacles), res, body['radius'] + margin)
    else:
        free = cspace_free(obstacles, *body_kernel(res, 0, body, margin))
    start = nearest_free(free, start)
    if start is None:
        raise ValueError('规划图未找到回充点')
    _, components = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    disk, _ = body_kernel(res, 0, body, 0, touch=False)
    footprint = cv2.dilate((components == components[start]).astype(np.uint8), disk) > 0
    # 保存地图与仿真世界在这一组使用同一原点和朝向。按各自栅格原点换算。
    h, w = grid['floor'].shape
    scale = float(grid['res'])
    x = float(grid['x0']) + (np.arange(w)+.5)*scale
    y = float(grid['y0']) + (np.arange(h)+.5)*scale

    def project(mask, x0, y0, step):
        i, j = np.floor((y-y0)/step).astype(int), np.floor((x-x0)/step).astype(int)
        a, b = (i >= 0) & (i < mask.shape[0]), (j >= 0) & (j < mask.shape[1])
        result = np.zeros((h, w), bool)
        result[np.ix_(a, b)] = mask[np.ix_(i[a], j[b])]
        return result

    # 未知区始终按原始 SLAM 格心投影，与规划车心选格角还是格心无关。
    px, py = planning_origin(ox, oy, res, corners)
    return project(footprint, px, py, res), project(data < 0, ox, oy, 2*res)


def diagnose(folder, trial, masks):
    """用已知住宅几何离线分解漏扫面积。真值信息不传给规划器。"""
    import sys
    package = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(package/'scripts'))
    from coverage_metrics import rasterize, world_shapes
    from coverage_cleaner import body_kernel, cspace_free

    _, metrics, _, grid = trial
    r = float(grid['res'])
    settings = metrics['settings']
    body = settings['body_shape']
    dock = settings['dock']
    margin = metrics['run_info']['plan_margin_m']
    floor = grid['floor']
    x0, y0 = map(float, (grid['x0'], grid['y0']))
    shapes = [s for s in world_shapes(package/'worlds/home.sdf') if s['z0'] < settings['robot_height_m']]
    occupied = rasterize(shapes, x0, y0, r, *floor.shape)
    free = cspace_free(occupied, *body_kernel(r, 0, body, margin))
    _, components = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    start = components[int((dock[1]-y0)/r), int((dock[0]-x0)/r)]
    if not start:
        raise ValueError('真值地图中回充点不可达')
    disk, _ = body_kernel(r, 0, body, 0, touch=False)
    connected = cv2.dilate((components == start).astype(np.uint8), disk).astype(bool) & floor
    missed = floor & (grid['passes'] == 0)
    parts = [missed & ~grid['reach'], missed & grid['reach'] & ~connected, missed & connected]
    if not np.array_equal(sum(parts), missed):
        raise ValueError('漏扫分区不完整')
    mapped, unknown = mapped_floor(trial)
    outside = parts[2] & ~mapped
    inside = parts[2] & mapped
    result = [['含回充分区', '地面 m²', '未覆盖 m²', '机身几何不可扫 m²',
               '几何可扫但加余量或连通约束后不可扫 m²', '保留余量且连通仍未扫 m²',
               '其中不在规划图可扫范围内 m²', '其中在规划图可扫范围内 m²',
               '规划图可扫范围外的漏扫中标为未知 m²']]
    for name, region in [('全屋', floor), *masks.items()]:
        result.append([name, *(round(np.count_nonzero(region & m)*r**2, 4)
                                for m in (floor, missed, *parts, outside, inside, outside & unknown))])
    write_csv(folder/'剩余漏扫分解.csv', result)
    draw_missed(folder, floor, [floor & ~missed, *parts[:2], outside & ~unknown, outside & unknown, inside], r)


def draw_missed(folder, floor, groups, res):
    """在同一户型上标出漏扫地面各自受哪一层约束。"""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    colors = ['#ffffff', '#c4e2de', '#cbd1d8', '#8397ab', '#df9b42', '#c0453f', '#5945a2']
    labels = ['已清扫', '机身几何不可扫', '余量或连通性受限', '规划范围外的其他地面',
              '规划范围外的未知地面', '规划范围内仍漏扫']
    if not np.array_equal(sum(groups), floor):
        raise ValueError('漏扫图与地面不一致')
    data = np.select(groups, np.arange(1, len(groups)+1))
    i, j = np.nonzero(floor)
    ink = '#18344a'
    with plt.rc_context({'font.sans-serif': ['Noto Sans CJK JP', 'DejaVu Sans']}):
        fig = plt.figure(figsize=(13, 7.2), facecolor='white')
        fig.text(.045, .90, '三卧住宅  /  剩余漏扫分布', fontsize=21, weight='bold', color=ink)
        fig.text(.045, .837, '绕行并补扫，含回充。红色、橙色和紫色区域在仿真中保留 5 cm 余量后仍可扫。', fontsize=12, color=ink)
        ax = fig.add_axes([.03, .06, .61, .72])
        ax.imshow(data[i.min():i.max()+1, j.min():j.max()+1], cmap=ListedColormap(colors),
                  origin='lower', interpolation='nearest', vmin=0, vmax=len(groups))
        ax.set_axis_off()
        for idx, (label, group, color) in enumerate(zip(labels, groups, colors[1:])):
            y = .70 - .088*idx
            fig.add_artist(Rectangle((.67, y-.012), .015, .026, facecolor=color, transform=fig.transFigure))
            fig.text(.698, y, label, color=ink, va='center', fontsize=12)
            fig.text(.955, y, f'{group.sum()*res**2:.2f} m²', color=ink, va='center', ha='right', fontsize=12)
        fig.text(.67, .12, '白色为墙体、家具或户型外部。', color='#47637c', fontsize=11)
        fig.savefig(folder/'剩余漏扫分布.png', dpi=120)
        plt.close(fig)


def draw(folder, floor, visits, rows):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    ink, muted = '#18344A', '#47637C'
    colors = ['#d2dce1', '#f4f6f5', '#68beb0', '#eaa557']
    legend = ['墙体、家具或室外', '未覆盖', '覆盖一次', '多次覆盖']
    ii, jj = np.nonzero(floor)
    crop = np.s_[max(0, ii.min()-6):ii.max()+7, max(0, jj.min()-6):jj.max()+7]
    with plt.rc_context({'font.sans-serif': ['Noto Sans CJK JP', 'DejaVu Sans']}):
        fig = plt.figure(figsize=(14, 7.6), facecolor='white')
        fig.text(.04, .91, '三卧住宅  /  动态避障与补扫', fontsize=22, color=ink, weight='bold')
        fig.text(.04, .851, '同一地图、四处临时放箱。数值截至清扫结束，图中另含回充轨迹。', fontsize=12, color=muted)
        for i, (row, v) in enumerate(zip(rows, visits)):
            x = .04 + .47*i
            ax = fig.add_axes([x, .172, .45, .54])
            data = np.where(floor, 1+np.minimum(v, 2), 0)
            ax.imshow(data[crop], cmap=ListedColormap(colors), origin='lower',
                      interpolation='nearest', vmin=0, vmax=3)
            ax.axis('off')
            fig.text(x, .752, row[1], fontsize=15, weight='bold', color=ink)
            fig.text(x+.45, .752, f'地面覆盖 {row[2]:.2f}%    重复 {row[4]:.2f}%    {row[6]/60:.1f} 分钟',
                     ha='right', fontsize=12, color=ink)
        fig.legend(handles=[Patch(fc=c, label=l) for c, l in zip(colors, legend)], ncol=4,
                   frameon=False, loc='lower center', bbox_to_anchor=(.5, .045), labelcolor=ink, fontsize=12)
        fig.savefig(folder/'全屋覆盖对照.png', dpi=125)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('current', type=Path)
    args = parser.parse_args()
    for row in compare(args.baseline, args.current)[0]:
        print(*row)
