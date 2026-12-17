#!/usr/bin/env python3
"""
清扫效果统计节点：只看 Gazebo 真值，不看 SLAM 地图，所以对任何清扫策略（弓字形、随机碰撞）都适用。

指标（课程第 34 章列的那几项）：
  覆盖率   已清扫面积 / 地面面积。地面 = world 文件里所有贴地障碍以外、与充电座连通的区域。
           另给一个"理论可扫面积"：这辆 0.60×0.44 m 的长方形车，在任意朝向下车身能压到的
           地面（墙角里车身伸不进去的那一块不算）。两个分母都报。
  重复率   被扫过两次及以上的面积 / 已清扫面积。某格离开车身超过 pass_gap 秒后再被压到，算新一遍；
           车停着不动不算重复。
  用时     从开始清扫到清扫结束（开始回充）；另报加上回充的总时间。
  碰撞     车身矩形与障碍几何（box / cylinder）的最小距离 <= contact_tol（默认 2 mm，
           给物理引擎的接触穿透留一点余量）记为接触；从不接触变成接触记一次碰撞，并累计接触时长。
           用真值位姿和 world 几何直接算，不靠传感器。
  擦边     最小距离 < near_tol（默认 2 cm）但没接触，同样按"进入一次"计数。家用扫地机靠前方
           碰撞板感知，轻碰是正常工作方式；激光导航机型一般要求不碰，所以两个数分开报。
  卡困     stuck_time 秒内平移不到 5 cm、转角不到 0.3 rad 记一次。
  回充     结束时车心离充电座 <= dock_tol。
  SLAM 定位误差  仿真里 odom 就是真值（相对出生点），而 SLAM 的 map 帧也从出生点开始，所以
           SLAM 发布的 map -> odom 修正量本身就是它的定位误差：误差 = |T(map←odom)·p − p|，
           p 是车在 odom（= 世界）里的位置。每个轨迹点记一次，报均值、95 分位、最大值。
           没有 /map 的运行（随机碰撞）这一项为空。

清扫模型：车身投影扫过的地面视为已清扫。车型由参数 robot 选（与 coverage_cleaner.py 的 ROBOT_BODIES 相同）：
  car_chassis：清扫矩形 = URDF 碰撞盒 x∈[-0.275, 0.325]、y∈±0.22；
  vacuum：清扫圆 = 机身圆，半径 0.175 m（参数 clean_radius 可改小，模拟主刷比机身窄）。
真实扫地机的主刷比车身窄，所以这里的覆盖率是"路线把车身送到了哪里"，偏乐观；这是规划效果，
不是真实家庭的清洁率（课程第 34 章原话）。

接口：订阅 /cleaning_state（std_msgs/String，内容是 JSON，state = cleaning / returning / done / failed），
      收到 cleaning 开始统计，done 或 failed 时写结果。输出目录 output_dir/<时间>_<策略>/：
      metrics.json、timeseries.csv、trajectory.csv、coverage.png；弓字形还有 planning_map.npz
      （规划器冻结的 /coverage_planning_map）和 plan.csv（/coverage_plan 规划路线点）。
      运行中发布 /coverage_grid（OccupancyGrid，frame 默认 odom）给 RViz：
      0 = 未扫（透明），110 = 扫过 1 遍（绿），60 = 2 遍，98 = 3 遍及以上（红）。
"""
import csv
import json
import math
import os
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

BODY_X_MIN, BODY_X_MAX, BODY_HALF_W = -0.275, 0.325, 0.22   # car_chassis 的车身矩形（旧接口）


def _bodies():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
    from coverage_cleaner import ROBOT_BODIES
    return ROBOT_BODIES


def as_body(b):
    """车身/清扫形状统一成 dict：接受旧的 (x_min, x_max, half_w) 元组或 ROBOT_BODIES 里的 dict。"""
    if isinstance(b, dict):
        return b
    return {'shape': 'rect', 'x_min': b[0], 'x_max': b[1], 'half_w': b[2]}


# ---------------------------------------------------------------------------
# world 几何
# ---------------------------------------------------------------------------
def _pose(text):
    v = [float(t) for t in (text or '').split()]
    return (v + [0.0] * 6)[:6]


def _compose(a, b):
    """二维位姿复合（忽略 roll/pitch），返回 (x, y, z, yaw)。"""
    x, y, z, yaw = a
    bx, by, bz, byaw = b
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + c * bx - s * by, y + s * bx + c * by, z + bz, yaw + byaw)


def world_shapes(sdf_path, skip=('ground_plane',), robot_name='car_chassis'):
    """读 world 文件里各模型的碰撞体，返回 box / cylinder 列表（世界坐标，含高度范围）。"""
    world = ET.parse(sdf_path).getroot().find('world')
    shapes = []
    for model in world.findall('model'):
        name = model.get('name')
        if name in skip or name == robot_name:
            continue
        mp = _pose(model.findtext('pose'))
        mp = (mp[0], mp[1], mp[2], mp[5])
        for link in model.findall('link'):
            lp = _pose(link.findtext('pose'))
            lpose = _compose(mp, (lp[0], lp[1], lp[2], lp[5]))
            for col in link.findall('collision'):
                cp = _pose(col.findtext('pose'))
                x, y, z, yaw = _compose(lpose, (cp[0], cp[1], cp[2], cp[5]))
                geom = col.find('geometry')
                box = geom.find('box')
                cyl = geom.find('cylinder')
                if box is not None:
                    sx, sy, sz = (float(t) for t in box.findtext('size').split())
                    shapes.append({'type': 'box', 'name': name, 'x': x, 'y': y, 'yaw': yaw,
                                   'sx': sx, 'sy': sy, 'z0': z - sz / 2, 'z1': z + sz / 2})
                elif cyl is not None:
                    r = float(cyl.findtext('radius'))
                    length = float(cyl.findtext('length'))
                    shapes.append({'type': 'cyl', 'name': name, 'x': x, 'y': y, 'r': r,
                                   'z0': z - length / 2, 'z1': z + length / 2})
    return shapes


def _box_corners(x, y, yaw, x0, x1, hw0, hw1):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(x0, hw0), (x1, hw0), (x1, hw1), (x0, hw1)]
    return np.array([(x + c * px - s * py, y + s * px + c * py) for px, py in pts])


def shape_polygon(sh):
    return _box_corners(sh['x'], sh['y'], sh['yaw'], -sh['sx'] / 2, sh['sx'] / 2,
                        -sh['sy'] / 2, sh['sy'] / 2)


def shape_radius(sh):
    return sh['r'] if sh['type'] == 'cyl' else math.hypot(sh['sx'], sh['sy']) / 2


def rasterize(shapes, x0, y0, res, H, W):
    """各形状覆盖的格子（按格心判断）。"""
    mask = np.zeros((H, W), dtype=bool)
    for sh in shapes:
        R = shape_radius(sh)
        j0 = max(0, int((sh['x'] - R - x0) / res) - 1)
        j1 = min(W, int((sh['x'] + R - x0) / res) + 2)
        i0 = max(0, int((sh['y'] - R - y0) / res) - 1)
        i1 = min(H, int((sh['y'] + R - y0) / res) + 2)
        if j0 >= j1 or i0 >= i1:
            continue
        jj, ii = np.meshgrid(np.arange(j0, j1), np.arange(i0, i1))
        cx = x0 + (jj + 0.5) * res - sh['x']
        cy = y0 + (ii + 0.5) * res - sh['y']
        if sh['type'] == 'cyl':
            inside = cx * cx + cy * cy <= sh['r'] ** 2
        else:
            c, s = math.cos(sh['yaw']), math.sin(sh['yaw'])
            bx = c * cx + s * cy
            by = -s * cx + c * cy
            inside = (np.abs(bx) <= sh['sx'] / 2) & (np.abs(by) <= sh['sy'] / 2)
        mask[i0:i1, j0:j1] |= inside
    return mask


# ---------------------------------------------------------------------------
# 车身与障碍的距离
# ---------------------------------------------------------------------------
def _overlap(P, Q):
    for poly in (P, Q):
        n = len(poly)
        for k in range(n):
            e = poly[(k + 1) % n] - poly[k]
            axis = np.array([-e[1], e[0]])
            a, b = P @ axis, Q @ axis
            if a.max() < b.min() or b.max() < a.min():
                return False
    return True


def _seg_dist(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, float(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12))))
    return float(np.linalg.norm(p - (a + t * ab)))


def poly_dist(P, Q):
    if _overlap(P, Q):
        return 0.0
    d = math.inf
    for A, B in ((P, Q), (Q, P)):
        for p in A:
            for k in range(len(B)):
                d = min(d, _seg_dist(p, B[k], B[(k + 1) % len(B)]))
    return d


def _point_poly_dist(p, Q):
    """点到凸多边形的距离，点在多边形内为 0。"""
    if _overlap(np.array([p, p + 1e-9, p + [0, 1e-9]]), Q):
        return 0.0
    return min(_seg_dist(p, Q[k], Q[(k + 1) % len(Q)]) for k in range(len(Q)))


def body_clearance(x, y, yaw, sh, body):
    body = as_body(body)
    if body['shape'] == 'circle':
        r = body['radius']
        if sh['type'] == 'cyl':
            return math.hypot(sh['x'] - x, sh['y'] - y) - r - sh['r']
        return _point_poly_dist(np.array([x, y]), shape_polygon(sh)) - r
    xmin, xmax, hw = body['x_min'], body['x_max'], body['half_w']
    if sh['type'] == 'cyl':
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = sh['x'] - x, sh['y'] - y
        px, py = c * dx + s * dy, -s * dx + c * dy
        ex = max(xmin - px, 0.0, px - xmax)
        ey = max(abs(py) - hw, 0.0)
        return math.hypot(ex, ey) - sh['r']
    return poly_dist(_box_corners(x, y, yaw, xmin, xmax, -hw, hw), shape_polygon(sh))


# ---------------------------------------------------------------------------
# 统计核心（纯 numpy，可离线用轨迹复算）
# ---------------------------------------------------------------------------
class CoverageModel:
    def __init__(self, shapes, dock, res=0.025, clean=None,
                 body=(BODY_X_MIN, BODY_X_MAX, BODY_HALF_W), robot_height=0.25,
                 pass_gap=3.0, contact_tol=0.002, near_tol=0.02, stuck_time=10.0, reach_headings=16):
        self.shapes = shapes
        self.res = res
        self.body = as_body(body)
        self.clean = as_body(clean) if clean is not None else self.body
        self.pass_gap = pass_gap
        self.contact_tol = contact_tol
        self.near_tol = near_tol
        self.stuck_time = stuck_time
        xs, ys = [], []
        for sh in shapes:
            R = shape_radius(sh)
            xs += [sh['x'] - R, sh['x'] + R]
            ys += [sh['y'] - R, sh['y'] + R]
        xs += [dock[0] - 1, dock[0] + 1]
        ys += [dock[1] - 1, dock[1] + 1]
        self.x0, self.y0 = min(xs) - 0.5, min(ys) - 0.5
        self.W = int(math.ceil((max(xs) + 0.5 - self.x0) / res))
        self.H = int(math.ceil((max(ys) + 0.5 - self.y0) / res))
        floor_block = rasterize([s for s in shapes if s['z0'] < 0.02], self.x0, self.y0, res,
                                self.H, self.W)
        self.collide = [s for s in shapes if s['z0'] < robot_height]
        collide_mask = rasterize(self.collide, self.x0, self.y0, res, self.H, self.W)
        _, lab = cv2.connectedComponents((~floor_block).astype(np.uint8), connectivity=4)
        di, dj = self.cell(*dock)
        self.floor = lab == lab[di, dj]
        self.reach = self._reachable(collide_mask, reach_headings) & self.floor
        self.passes = np.zeros((self.H, self.W), dtype=np.int32)
        self.last_seen = np.full((self.H, self.W), -1e9)
        self.first_t = np.full((self.H, self.W), np.nan)
        c = self.clean
        R = c['radius'] if c['shape'] == 'circle' else math.hypot(
            max(abs(c['x_min']), abs(c['x_max'])), c['half_w'])
        K = int(math.ceil(R / res)) + 1
        jj, ii = np.meshgrid(np.arange(-K, K + 1), np.arange(-K, K + 1))
        self.off_i, self.off_j = ii.ravel(), jj.ravel()
        self.in_contact = {}
        self.collisions = []
        self.in_near = {}
        self.near_misses = []
        self.contact_time = 0.0
        self.min_clearance = math.inf
        self.stuck = []
        self._anchor = None
        self._stuck_flag = False
        self.path_len = 0.0
        self._last = None

    def cell(self, x, y):
        return (int(math.floor((y - self.y0) / self.res)), int(math.floor((x - self.x0) / self.res)))

    def _reachable(self, collide, n):
        """理论可扫面积：任意朝向下，车身不碰障碍时车身投影能压到的格子（不考虑能不能开过去）。"""
        import sys
        sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
        from coverage_cleaner import body_kernel, cspace_free
        out = np.zeros_like(collide)
        yaws = [0.0] if self.body['shape'] == 'circle' else np.linspace(0, 2 * math.pi, n,
                                                                        endpoint=False)
        for yaw in yaws:
            k, K = body_kernel(self.res, yaw, self.body, 0.0)               # 避障：格子碰到车身就不行
            kc, Kc = body_kernel(self.res, yaw, self.body, 0.0, touch=False)  # 覆盖：格心在车身内
            F = cspace_free(collide, k, K)
            out |= cv2.dilate(F.astype(np.uint8), np.ascontiguousarray(kc[::-1, ::-1]),
                              anchor=(Kc, Kc)) > 0
        return out

    def update(self, t, x, y, yaw):
        """处理一个位姿样本：标记清扫格子、碰撞、卡困、里程。"""
        if self._last is not None:
            self.path_len += math.hypot(x - self._last[1], y - self._last[2])
        self._last = (t, x, y, yaw)
        ci, cj = self.cell(x, y)
        ii = ci + self.off_i
        jj = cj + self.off_j
        cx = self.x0 + (jj + 0.5) * self.res - x
        cy = self.y0 + (ii + 0.5) * self.res - y
        cl = self.clean
        if cl['shape'] == 'circle':
            inside = cx * cx + cy * cy <= cl['radius'] ** 2
        else:
            c, s = math.cos(yaw), math.sin(yaw)
            bx = c * cx + s * cy
            by = -s * cx + c * cy
            inside = (bx >= cl['x_min']) & (bx <= cl['x_max']) & (np.abs(by) <= cl['half_w'])
        m = inside & (ii >= 0) & (ii < self.H) & (jj >= 0) & (jj < self.W)
        ii, jj = ii[m], jj[m]
        new = t - self.last_seen[ii, jj] > self.pass_gap
        self.passes[ii[new], jj[new]] += 1
        first = np.isnan(self.first_t[ii, jj])
        self.first_t[ii[first], jj[first]] = t
        self.last_seen[ii, jj] = t
        # 碰撞
        for k, sh in enumerate(self.collide):
            if math.hypot(sh['x'] - x, sh['y'] - y) > shape_radius(sh) + 0.5:
                if k in self.in_contact:
                    self.contact_time += t - self.in_contact.pop(k)
                self.in_near.pop(k, None)
                continue
            d = body_clearance(x, y, yaw, sh, self.body)
            self.min_clearance = min(self.min_clearance, d)
            if d < self.near_tol and d > self.contact_tol:
                if k not in self.in_near:
                    self.in_near[k] = t
                    self.near_misses.append({'t': round(t, 2), 'x': round(x, 3), 'y': round(y, 3),
                                             'obstacle': sh['name'], 'clearance': round(d, 4)})
            elif d >= self.near_tol:
                self.in_near.pop(k, None)
            if d <= self.contact_tol:
                if k not in self.in_contact:
                    self.in_contact[k] = t
                    self.collisions.append({'t': round(t, 2), 'x': round(x, 3), 'y': round(y, 3),
                                            'obstacle': sh['name'], 'clearance': round(d, 4)})
            elif k in self.in_contact:
                self.contact_time += t - self.in_contact.pop(k)
        # 卡困
        if self._anchor is None:
            self._anchor = (t, x, y, yaw)
        else:
            at, ax, ay, ayaw = self._anchor
            dyaw = abs((yaw - ayaw + math.pi) % (2 * math.pi) - math.pi)
            if math.hypot(x - ax, y - ay) > 0.05 or dyaw > 0.3:
                self._anchor = (t, x, y, yaw)
                self._stuck_flag = False
            elif t - at > self.stuck_time and not self._stuck_flag:
                self._stuck_flag = True
                self.stuck.append({'t': round(at, 2), 'x': round(x, 3), 'y': round(y, 3)})

    def close_contacts(self, t):
        for k, t0 in list(self.in_contact.items()):
            self.contact_time += t - t0
        self.in_contact = {}

    def summary(self):
        a = self.res ** 2
        covered = (self.passes > 0) & self.floor
        floor = float(self.floor.sum()) * a
        reach = float(self.reach.sum()) * a
        cov = float(covered.sum()) * a
        cov_r = float((covered & self.reach).sum()) * a
        rep = float(((self.passes >= 2) & self.floor).sum()) * a
        mean_p = float(self.passes[covered].mean()) if covered.any() else 0.0
        return {'floor_area_m2': round(floor, 3), 'reachable_area_m2': round(reach, 3),
                'covered_area_m2': round(cov, 3),
                'coverage_of_floor_pct': round(100 * cov / floor, 2) if floor else 0.0,
                'coverage_of_reachable_pct': round(100 * cov_r / reach, 2) if reach else 0.0,
                'repeat_area_m2': round(rep, 3),
                'repeat_rate_pct': round(100 * rep / cov, 2) if cov else 0.0,
                'mean_passes': round(mean_p, 3),
                'collisions': len(self.collisions),
                'contact_time_s': round(self.contact_time, 2),
                'near_misses': len(self.near_misses),
                'min_clearance_m': round(self.min_clearance, 4) if math.isfinite(self.min_clearance) else None,
                'stuck_events': len(self.stuck),
                'path_length_m': round(self.path_len, 2)}

    def time_to(self, frac_of_floor):
        """覆盖率第一次达到 frac 的时刻（相对清扫开始前由调用方换算），没达到返回 None。"""
        ft = self.first_t[self.floor]
        ft = np.sort(ft[~np.isnan(ft)])
        need = int(math.ceil(frac_of_floor * float(self.floor.sum())))
        if need <= 0 or len(ft) < need:
            return None
        return float(ft[need - 1])


def render_png(model, traj, dock, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    names = {f.name for f in font_manager.fontManager.ttflist}
    for fam in ('Noto Sans CJK SC', 'Noto Sans CJK JP', 'Droid Sans Fallback', 'AR PL UMing CN'):
        if fam in names:
            plt.rcParams['font.family'] = fam
            break
    plt.rcParams['axes.unicode_minus'] = False
    H, W = model.H, model.W
    img = np.ones((H, W, 3)) * 0.25                       # 非地面（障碍/墙外）
    img[model.floor] = (1.0, 1.0, 1.0)
    img[model.floor & ~model.reach] = (0.85, 0.85, 0.85)   # 车身伸不进去的地面
    missed = model.floor & model.reach & (model.passes == 0)
    img[missed] = (0.90, 0.25, 0.20)
    p = model.passes
    img[model.floor & (p == 1)] = (0.62, 0.85, 0.55)
    img[model.floor & (p == 2)] = (0.25, 0.65, 0.35)
    img[model.floor & (p >= 3)] = (0.05, 0.40, 0.20)
    ext = [model.x0, model.x0 + W * model.res, model.y0, model.y0 + H * model.res]
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    ax.imshow(img, origin='lower', extent=ext, interpolation='nearest')
    if traj:
        T = np.array([(float(r[1]), float(r[2])) for r in traj])   # 轨迹点后面几列可能是空字符串
        ax.plot(T[:, 0], T[:, 1], '-', color=(0.1, 0.3, 0.9), lw=0.6, alpha=0.6)
    ax.plot(dock[0], dock[1], marker='*', color='gold', mec='k', ms=16, ls='none')
    for c in model.collisions:
        ax.plot(c['x'], c['y'], 'x', color='k', ms=7, mew=2)
    ax.legend(handles=[Patch(color=(0.62, 0.85, 0.55), label='扫过 1 遍'),
                       Patch(color=(0.25, 0.65, 0.35), label='2 遍'),
                       Patch(color=(0.05, 0.40, 0.20), label='3 遍及以上'),
                       Patch(color=(0.90, 0.25, 0.20), label='漏扫（车身够得着）'),
                       Patch(color=(0.85, 0.85, 0.85), label='车身伸不进去'),
                       Patch(color=(0.25, 0.25, 0.25), label='障碍/墙'),
                       Line2D([], [], color=(0.1, 0.3, 0.9), lw=1, label='车心轨迹'),
                       Line2D([], [], marker='x', color='k', mew=2, ls='none', label='碰撞时车心位置'),
                       Line2D([], [], marker='*', color='gold', mec='k', ms=11, ls='none', label='充电座')],
              loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=9, frameon=False)
    rows = np.flatnonzero(model.floor.any(axis=1))
    cols = np.flatnonzero(model.floor.any(axis=0))
    pad = 0.3
    ax.set_xlim(model.x0 + cols[0] * model.res - pad, model.x0 + (cols[-1] + 1) * model.res + pad)
    ax.set_ylim(model.y0 + rows[0] * model.res - pad, model.y0 + (rows[-1] + 1) * model.res + pad)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title(title, fontsize=11)
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# ROS 节点
# ---------------------------------------------------------------------------
def main():
    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from gazebo_msgs.msg import ModelStates
    from nav_msgs.msg import OccupancyGrid, Path
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.time import Time
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformListener

    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)

    class CoverageMetrics(Node):
        def __init__(self):
            super().__init__('coverage_metrics')
            p = self.declare_parameter
            p('world_file', os.path.join(get_package_share_directory('car_chassis'),
                                         'worlds', 'car_world.sdf'))
            p('robot', 'car_chassis')          # 车型：car_chassis / vacuum（车身形状见 coverage_cleaner.py）
            p('model_name', '')                # Gazebo 实体名，空 = 与 robot 相同
            p('dock_x', 0.0)
            p('dock_y', 0.0)
            p('dock_tol', 0.3)
            p('resolution', 0.025)
            p('clean_x_min', BODY_X_MIN)       # 只对长方形车有效
            p('clean_x_max', BODY_X_MAX)
            p('clean_half_width', BODY_HALF_W)
            p('clean_radius', 0.0)             # 只对圆车有效；0 = 与车身半径相同
            p('robot_height', 0.10 if self.get_parameter('robot').value == 'vacuum' else 0.25)
            p('pass_gap', 3.0)
            p('contact_tol', 0.002)
            p('near_tol', 0.02)
            p('stuck_time', 10.0)
            p('max_duration', 3600.0)
            p('output_dir', os.path.expanduser('~/sweeplab-ros2/cleaning_runs'))
            p('grid_frame', 'odom')
            g = lambda n: self.get_parameter(n).value  # noqa: E731
            self.robot = g('robot')
            bodies = _bodies()
            if self.robot not in bodies:
                raise RuntimeError(f'robot 只能是 {"/".join(bodies)}，收到 {self.robot}')
            body = bodies[self.robot]
            self.model_name = g('model_name') or self.robot
            if body['shape'] == 'circle':
                r = float(g('clean_radius')) or body['radius']
                clean = {'shape': 'circle', 'radius': r}
            else:
                clean = {'shape': 'rect', 'x_min': float(g('clean_x_min')),
                         'x_max': float(g('clean_x_max')), 'half_w': float(g('clean_half_width'))}
            self.dock = (float(g('dock_x')), float(g('dock_y')))
            self.dock_tol = float(g('dock_tol'))
            self.max_duration = float(g('max_duration'))
            self.out_root = os.path.expanduser(g('output_dir'))
            self.grid_frame = g('grid_frame')
            self.world_file = g('world_file')
            self.cfg = dict(res=float(g('resolution')),
                            clean=clean, body=body,
                            robot_height=float(g('robot_height')),
                            pass_gap=float(g('pass_gap')), contact_tol=float(g('contact_tol')),
                            near_tol=float(g('near_tol')),
                            stuck_time=float(g('stuck_time')))
            t0 = time.time()
            self.shapes = world_shapes(self.world_file, robot_name=self.model_name)
            self.model = CoverageModel(self.shapes, self.dock, **self.cfg)
            s = self.model.summary()
            self.get_logger().info(
                f'读入 {len(self.shapes)} 个碰撞体；地面 {s["floor_area_m2"]:.2f} m²，'
                f'这辆车理论可扫 {s["reachable_area_m2"]:.2f} m²（{time.time() - t0:.1f}s）')
            self.state = 'idle'
            self.info = {}
            self.t_start = None
            self.t_clean_end = None
            self.cov_at_clean_end = None
            self.pose = None
            self._last_sample = None
            self.series = []
            self.traj = []
            self._next_series = 0.0
            self.grid_pub = self.create_publisher(OccupancyGrid, '/coverage_grid', latched)
            self.report_pub = self.create_publisher(String, '/cleaning_report', latched)
            self.create_subscription(ModelStates, '/model_states', self._states_cb, 10)
            self.create_subscription(String, '/cleaning_state', self._state_cb, latched)
            # 记录与路线配对的地图快照，避免规划后回充途中 SLAM 持续更新。
            self.plan_map = None
            self.plan_path = None
            self.create_subscription(OccupancyGrid, '/coverage_planning_map', self._map_cb, latched)
            self.create_subscription(Path, '/coverage_plan', self._plan_cb, latched)
            self.create_timer(1.0, self._grid_tick)
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.slam_err = []       # 清扫阶段每个轨迹点的 SLAM 定位误差（米）
            self.slam_err_all = []   # 含回充

        def _slam_error(self, x, y):
            """map -> odom 修正量在车当前位置造成的位移（米），拿不到 TF 返回 None。"""
            try:
                t = self.tf_buffer.lookup_transform('map', 'odom', Time())
            except Exception:
                return None
            q = t.transform.rotation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            c, s_ = math.cos(yaw), math.sin(yaw)
            ex = c * x - s_ * y + t.transform.translation.x - x
            ey = s_ * x + c * y + t.transform.translation.y - y
            return math.hypot(ex, ey)

        def _now(self):
            return self.get_clock().now().nanoseconds / 1e9

        def _map_cb(self, msg):
            self.plan_map = msg

        def _plan_cb(self, msg):
            self.plan_path = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]

        def _state_cb(self, msg):
            try:
                d = json.loads(msg.data)
            except ValueError:
                d = {'state': msg.data}
            st = d.get('state')
            self.info.update({k: v for k, v in d.items() if k not in ('state', 'time')})
            now = self._now()
            if st == 'cleaning' and self.state == 'idle':
                self.state = 'cleaning'
                self.t_start = now
                self._next_series = 0.0
                self.get_logger().info(f'开始统计（策略 {self.info.get("strategy", "?")}）')
            elif st == 'returning' and self.state == 'cleaning':
                self.state = 'returning'
                self.t_clean_end = now
                self.cov_at_clean_end = self.model.summary()
                self.get_logger().info(
                    f'清扫结束，覆盖率 {self.cov_at_clean_end["coverage_of_floor_pct"]:.1f}%，开始回充')
            elif st == 'failed' and self.state != 'finished':
                if self.state == 'idle':
                    self.t_start = now
                self._finish(now, d.get('failure_reason', 'failed'))
            elif st == 'done' and self.state in ('cleaning', 'returning'):
                self._finish(now, 'done')

        def _states_cb(self, msg):
            try:
                k = msg.name.index(self.model_name)
            except ValueError:
                return
            pz = msg.pose[k]
            q = pz.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            self.pose = (pz.position.x, pz.position.y, yaw)
            if self.state not in ('cleaning', 'returning'):
                return
            now = self._now()
            rel = now - self.t_start
            x, y, _ = self.pose
            if self._last_sample is not None:
                lt, lx, ly, lyaw = self._last_sample
                dyaw = abs((yaw - lyaw + math.pi) % (2 * math.pi) - math.pi)
                if math.hypot(x - lx, y - ly) < 0.02 and dyaw < 0.03 and now - lt < 0.25:
                    return
            self._last_sample = (now, x, y, yaw)
            self.model.update(rel, x, y, yaw)
            err = self._slam_error(x, y)
            if err is not None:
                self.slam_err_all.append(err)
                if self.state == 'cleaning':
                    self.slam_err.append(err)
            self.traj.append((round(rel, 2), round(x, 3), round(y, 3), round(yaw, 3),
                              round(err, 4) if err is not None else ''))
            if rel >= self._next_series:
                self._next_series = rel + 5.0
                s = self.model.summary()
                self.series.append((round(rel, 1), s['covered_area_m2'], s['coverage_of_floor_pct'],
                                    s['coverage_of_reachable_pct'], s['repeat_rate_pct'],
                                    s['path_length_m'], s['collisions'], self.state))
            if rel > self.max_duration:
                self._finish(now, 'timeout')

        def _grid_tick(self):
            if self.state == 'idle':
                return
            m = self.model
            g = OccupancyGrid()
            g.header.frame_id = self.grid_frame
            g.header.stamp = self.get_clock().now().to_msg()
            g.info.resolution = m.res
            g.info.width, g.info.height = m.W, m.H
            g.info.origin.position.x, g.info.origin.position.y = m.x0, m.y0
            g.info.origin.orientation.w = 1.0
            v = np.zeros((m.H, m.W), dtype=np.int8)
            v[m.passes == 1] = 110
            v[m.passes == 2] = 60
            v[m.passes >= 3] = 98
            v[~m.floor] = 0
            g.data = v.ravel().tolist()
            self.grid_pub.publish(g)

        def _err_stats(self):
            out = {}
            for name, v in (('cleaning', self.slam_err), ('whole_run', self.slam_err_all)):
                if v:
                    a = np.asarray(v)
                    out[name] = {'mean': round(float(a.mean()), 4),
                                 'p95': round(float(np.percentile(a, 95)), 4),
                                 'max': round(float(a.max()), 4), 'samples': int(len(a))}
            return out or None

        def _finish(self, now, why):
            m = self.model
            rel = now - self.t_start
            m.close_contacts(rel)
            s = m.summary()
            dock_d = None
            if self.pose is not None:
                dock_d = math.hypot(self.pose[0] - self.dock[0], self.pose[1] - self.dock[1])
            clean_end = (self.t_clean_end - self.t_start) if self.t_clean_end else rel
            ce = self.cov_at_clean_end or s
            floor_n = float(m.floor.sum())
            report = {
                'strategy': self.info.get('strategy', 'unknown'),
                'end_reason': why,
                'world_file': self.world_file,
                'clean_time_s': round(clean_end, 1),
                'total_time_s': round(rel, 1),
                'at_clean_end': ce,
                'at_finish': s,
                'returned_to_dock': (why == 'done' and dock_d is not None and dock_d <= self.dock_tol
                                     and self.t_clean_end is not None),
                'final_dock_dist_m': round(dock_d, 3) if dock_d is not None else None,
                'slam_localization_error_m': self._err_stats(),
                'time_to_coverage_s': {f'{int(f * 100)}%': (round(t, 1) if t is not None else None)
                                       for f in (0.5, 0.8, 0.9, 0.95)
                                       for t in [m.time_to(f)]},
                'collision_events': m.collisions[:100],
                'near_miss_events': m.near_misses[:200],
                'stuck_events': m.stuck[:100],
                'settings': {'robot': self.robot, 'model_name': self.model_name,
                             'resolution_m': m.res, 'clean_shape': m.clean,
                             'body_shape': m.body, 'robot_height_m': self.cfg['robot_height'],
                             'pass_gap_s': m.pass_gap,
                             'contact_tol_m': m.contact_tol, 'near_tol_m': m.near_tol,
                             'stuck_time_s': m.stuck_time,
                             'dock': list(self.dock), 'dock_tol_m': self.dock_tol,
                             'floor_cells': int(floor_n)},
                'run_info': self.info,
            }
            stamp = time.strftime('%Y%m%d_%H%M%S')
            out = os.path.join(self.out_root, f'{stamp}_{report["strategy"]}')
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, 'metrics.json'), 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            with open(os.path.join(out, 'timeseries.csv'), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['t_s', 'covered_m2', 'coverage_floor_pct', 'coverage_reachable_pct',
                            'repeat_rate_pct', 'path_m', 'collisions', 'phase'])
                w.writerows(self.series)
            with open(os.path.join(out, 'trajectory.csv'), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['t_s', 'x', 'y', 'yaw', 'slam_err_m'])
                w.writerows(self.traj)
            np.savez_compressed(os.path.join(out, 'passes.npz'), passes=m.passes, floor=m.floor,
                                reach=m.reach, res=m.res, x0=m.x0, y0=m.y0)
            if self.plan_map is not None:
                pm = self.plan_map
                np.savez_compressed(
                    os.path.join(out, 'planning_map.npz'),
                    data=np.asarray(pm.data, dtype=np.int8).reshape(pm.info.height, pm.info.width),
                    res=pm.info.resolution, ox=pm.info.origin.position.x, oy=pm.info.origin.position.y)
            if self.plan_path:
                with open(os.path.join(out, 'plan.csv'), 'w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['x', 'y'])
                    w.writerows([(round(x, 3), round(y, 3)) for x, y in self.plan_path])
            title = (f'{report["strategy"]}：覆盖率 {ce["coverage_of_floor_pct"]:.1f}%（地面）/ '
                     f'{ce["coverage_of_reachable_pct"]:.1f}%（可扫），重复率 {ce["repeat_rate_pct"]:.1f}%，'
                     f'用时 {clean_end / 60:.1f} min，碰撞 {ce["collisions"]} 次，擦边 {ce["near_misses"]} 次')
            try:
                render_png(m, self.traj, self.dock, os.path.join(out, 'coverage.png'), title)
            except Exception as e:  # 画图失败不影响数据
                self.get_logger().warn(f'画图失败：{e}')
            self.state = 'finished'
            self.report_pub.publish(String(data=json.dumps(report, ensure_ascii=False)))
            self.get_logger().info(f'统计完成（{why}）：{title}；结果在 {out}')

    rclpy.init()
    node = CoverageMetrics()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
