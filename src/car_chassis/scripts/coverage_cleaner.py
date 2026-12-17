#!/usr/bin/env python3
"""
覆盖清扫节点：建图结束后，在 SLAM 地图上规划弓字形（牛耕式，boustrophedon）路线并执行，最后回到充电座。

流程（slam_cleaning.launch.py 里与 frontier 探索、SLAM Toolbox、Nav2 一起启动）：
  1. 等建图结束：frontier_explorer 在 /exploration_done 上报告探索完成后开始；同时发
     /exploration_stop，确保它此后不再派车（否则车一离开，墙根残差 frontier 又会把车拉走）。
     兜底：收不到报告时，导航连续 explore_idle_time 秒空闲、地图也不再变大，也开始。
     这个时间要比 frontier 的退避冷却（90 s）和停滞判据（120 s）都长——12-11 第二次实跑用 20 s，
     在冷却期误判建图结束，地图缺了西北角一块。
  2. 取当时的 /map 规划：
     - 障碍 = 占据格 + 未知格；未知格里只有几格大、且不挨着占据格的小碎点（激光束之间漏扫的缝）
       当作空闲，否则每个碎点都会在可行区域里挖出一个车身大小的洞。
     - 两种车型（参数 robot）：
       car_chassis：0.60×0.44 m 长方形麦轮车。车头朝向在整个清扫过程中保持不变（麦轮可以前进、
         后退、横移）。原地转身时车角扫出半径 0.39 m 的圆，车身离墙 0.05 m 时根本转不了身，所以
         不在墙边掉头，而是到头后横移一个车道、倒着开回来。
       vacuum：直径 0.35 m 的圆形两轮差速扫地机（2026-12-11 新增）。圆车原地转身不改变占地，
         在哪儿都能转，所以每段路线先原地转向、再向前开；车道到头转 90° 开到下一条车道、再转 90°，
         和真实扫地机一样。不能横移。
     - 车心可达区域（C 空间）= 障碍按车身形状（加 plan_margin 余量）膨胀后的补集；长方形车按
       固定朝向膨胀，圆车与朝向无关。圆车分区模式以细格角点作为候选车心，复核斜线净距。
     - 牛耕式单元分解（BCD）：沿扫描线逐列找车心可达的区间，区间一分为二或二合为一的地方切开，
       得到若干单元；每个单元内部按车道间距（车宽 − 重叠量）排车道，相邻车道反向首尾相接。
     - 单元间用可通行路网计算转场和回充代价。圆车默认按空间分区优化单元顺序和进出方向，
       再按漏扫连通块插入短车道、合并重复段并沿边补足缺口。比较两个方向的覆盖率和耗时。
  3. 执行：自带的跟线控制器（不走 Nav2）。每段沿直线走，速度梯形加减速，每个拐点停稳再走下一段。
     位姿取 TF map -> base_footprint。
     - 长方形麦轮车：朝向固定，横向误差用横移速度修正、朝向误差用角速度修正。
     - 圆形差速车：每段开始先原地转到这段的方向，再向前开；横向误差用 Stanley 法修正
       （目标朝向 = 线段方向 + atan(−k·横向误差 / 速度)）。
     圆车用扫描时刻的 TF 将雷达点叠加到临时障碍层，遇阻停车，必要时绕行。
     无法绕行时跳过受阻清扫目标，回充目标不能跳过，超时报 failed。
  4. 清扫开始/回充/结束时在 /cleaning_state（JSON 字符串，transient_local）上广播状态，
     coverage_metrics.py 据此开始和结束统计。

Nav2 负责探索。清扫阶段用独立控制器跟踪规划线段，转向和停止条件与探索导航分开设置。
规划余量按冻结地图计算，实际间隙还受建图和轨迹跟踪误差影响。

坐标：map 帧。SLAM 用的是仿真真值里程计，map 与 Gazebo 世界坐标基本重合（出生点在原点）。
"""
from functools import partial
import heapq
import json
import math

import cv2
import numpy as np

# 车身形状（base_footprint 坐标系，不含余量）。
#   car_chassis：URDF base_link 碰撞盒（与 nav2_params.yaml 的 footprint 一致）。
#   vacuum：vacuum.urdf 机身圆柱（nav2_params_vacuum.yaml 的 robot_radius 0.185 = 0.175 + 1 cm）。
ROBOT_BODIES = {
    'car_chassis': {'shape': 'rect', 'x_min': -0.275, 'x_max': 0.325, 'half_w': 0.22,
                    'holonomic': True},
    'vacuum': {'shape': 'circle', 'radius': 0.175, 'holonomic': False},
}
BODY_X_MIN = ROBOT_BODIES['car_chassis']['x_min']   # 旧名字，保留给离线脚本
BODY_X_MAX = ROBOT_BODIES['car_chassis']['x_max']
BODY_HALF_W = ROBOT_BODIES['car_chassis']['half_w']


def body_half_width(body):
    """车身横向半宽（车道间距 = 2 × 半宽 − 重叠）。"""
    return body['radius'] if body['shape'] == 'circle' else body['half_w']


def body_turn_radius(body):
    """原地转身时车身扫过的圆的半径。"""
    if body['shape'] == 'circle':
        return body['radius']
    return max(math.hypot(x, body['half_w']) for x in (body['x_min'], body['x_max']))


# ---------------------------------------------------------------------------
# 规划（纯函数，不依赖 ROS，可离线测试）
# ---------------------------------------------------------------------------
def obstacle_mask(data, speck_cells=12):
    """OccupancyGrid 数据（HxW int8）-> 障碍布尔图。占据(>=65) 和未知(-1) 算障碍，
    但面积 <= speck_cells、且四周一圈格子里空闲多于占据的小块未知当作空闲（激光束之间的漏扫缝）。
    墙体内部的未知格四周是占据格，不受影响。"""
    occ = data >= 65
    free = data == 0
    unk = data < 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(unk.astype(np.uint8), connectivity=4)
    out = occ | unk
    H, W = data.shape
    ring_k = np.ones((3, 3), np.uint8)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] > speck_cells:
            continue
        x, y, w, h = st[k, 0], st[k, 1], st[k, 2], st[k, 3]
        x0, y0, x1, y1 = max(0, x - 1), max(0, y - 1), min(W, x + w + 1), min(H, y + h + 1)
        comp = lab[y0:y1, x0:x1] == k
        ring = (cv2.dilate(comp.astype(np.uint8), ring_k) > 0) & ~comp
        n_free = int((ring & free[y0:y1, x0:x1]).sum())
        n_occ = int((ring & occ[y0:y1, x0:x1]).sum())
        if n_free > n_occ:
            out[y0:y1, x0:x1][comp] = False
    return out


def footprint_kernel(res, yaw, x_min, x_max, half_w, margin, touch=True):
    """车身矩形（向外扩 margin）在朝向 yaw 下覆盖的格子偏移，返回 (kernel, K)，
    kernel[K+di, K+dj] = 1 表示车心格偏移 (行 di, 列 dj) 的格子在车身内。
    touch=True：格子任何部分碰到车身就算（规划避障用，保守）；False：格心在车身内才算（估覆盖用）。"""
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(x_min - margin, -half_w - margin), (x_max + margin, -half_w - margin),
               (x_max + margin, half_w + margin), (x_min - margin, half_w + margin)]
    radius = max(math.hypot(px, py) for px, py in corners)
    K = int(math.ceil(radius / res)) + 1
    jj, ii = np.meshgrid(np.arange(-K, K + 1), np.arange(-K, K + 1))
    dx, dy = jj * res, ii * res
    bx = c * dx + s * dy
    by = -s * dx + c * dy
    h = res / 2.0 if touch else 0.0
    inside = ((bx >= x_min - margin - h) & (bx <= x_max + margin + h)
              & (np.abs(by) <= half_w + margin + h))
    return inside.astype(np.uint8), K


def body_kernel(res, yaw, body, margin, touch=True):
    """按车型取车身核（见 footprint_kernel）。圆车与 yaw 无关。"""
    if body['shape'] == 'rect':
        return footprint_kernel(res, yaw, body['x_min'], body['x_max'], body['half_w'], margin,
                                touch=touch)
    R = body['radius'] + margin
    K = int(math.ceil(R / res)) + 1
    jj, ii = np.meshgrid(np.arange(-K, K + 1), np.arange(-K, K + 1))
    dx, dy = np.abs(jj) * res, np.abs(ii) * res
    if touch:   # 格子（边长 res）离车心最近的点在圆内就算
        h = res / 2.0
        dx, dy = np.maximum(dx - h, 0.0), np.maximum(dy - h, 0.0)
        return (dx * dx + dy * dy < R * R - 1e-12).astype(np.uint8), K   # 只是贴边不算碰到
    # 格心在圆内（含圆周）就算；半径 0.175 正好是 7 个 2.5 cm 格，留 1e-9 容差免得浮点误差把圆周上的格心排除
    return (dx * dx + dy * dy <= R * R + 1e-9).astype(np.uint8), K


def cspace_free(obst, kernel, K):
    """固定朝向下车心可以待的格子（地图外一律当障碍）。"""
    blocked = cv2.dilate(obst.astype(np.uint8), kernel, anchor=(K, K),
                         borderType=cv2.BORDER_CONSTANT, borderValue=1)
    return blocked == 0


def _runs(col):
    """一维布尔数组里连续 True 的区间 [(i0, i1)]，闭区间。"""
    padded = np.concatenate(([False], col, [False])).astype(np.int8)
    d = np.diff(padded)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def bcd_cells(F, jump_cells=6):
    """牛耕式单元分解：逐列扫描（列 = 扫描线位置），区间沿行方向（= 车道方向）。
    某列的区间若只与上一列的一个区间相交、且那个区间也只与它相交，就延续同一单元；
    否则（分叉、合并、新出现）开新单元。区间某一端相对上一列突然跳变超过 jump_cells 格
    （比如扫描线越过内墙的端头，车道一下子从 8 m 变成 2 m）也切开，否则车道之间的连接段会
    斜穿整个房间。返回 [{'j0': 起始列, 'ivs': [(i0, i1), ...]}]。"""
    cells = []
    active = []   # [(区间, 单元编号)]，上一列
    for j in range(F.shape[1]):
        ivs = _runs(F[:, j])
        prev_over = [[] for _ in ivs]
        next_over = [[] for _ in active]
        for a, (a_iv, _) in enumerate(active):
            for b, b_iv in enumerate(ivs):
                if a_iv[0] <= b_iv[1] and b_iv[0] <= a_iv[1]:
                    prev_over[b].append(a)
                    next_over[a].append(b)
        new_active = []
        for b, b_iv in enumerate(ivs):
            p = prev_over[b]
            a_iv = active[p[0]][0] if len(p) == 1 else None
            if (a_iv is not None and len(next_over[p[0]]) == 1
                    and abs(b_iv[0] - a_iv[0]) <= jump_cells and abs(b_iv[1] - a_iv[1]) <= jump_cells):
                ci = active[p[0]][1]
            else:
                ci = len(cells)
                cells.append({'j0': j, 'ivs': [], 'left': [active[a][1] for a in p]})
            cells[ci]['ivs'].append(b_iv)
            new_active.append((b_iv, ci))
        active = new_active
    return cells


class GridGraph:
    """可达格子上的 8 邻域路网（对角步要求两个直角邻格也可达，不切角），
    用 scipy 的 C 实现做 Dijkstra。"""

    def __init__(self, F):
        from scipy.sparse import coo_matrix
        self.F = F
        H, W = F.shape
        self.H, self.W = H, W
        self.idx = -np.ones(F.shape, dtype=np.int64)
        self.idx[F] = np.arange(int(F.sum()))
        self.cells = np.argwhere(F)          # 节点编号 -> (i, j)
        rows, cols, wts = [], [], []
        for di, dj, w in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2))):
            a = np.zeros_like(F)
            i0, i1 = 0, H - di
            j0, j1 = max(0, -dj), W - max(0, dj)
            a[i0:i1, j0:j1] = F[i0:i1, j0:j1] & F[i0 + di:i1 + di, j0 + dj:j1 + dj]
            if di and dj:
                a[i0:i1, j0:j1] &= F[i0 + di:i1 + di, j0:j1] & F[i0:i1, j0 + dj:j1 + dj]
            ii, jj = np.nonzero(a)
            rows.append(self.idx[ii, jj])
            cols.append(self.idx[ii + di, jj + dj])
            wts.append(np.full(len(ii), w))
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        w = np.concatenate(wts)
        n = len(self.cells)
        self.graph = coo_matrix((np.concatenate([w, w]), (np.concatenate([r, c]), np.concatenate([c, r]))),
                                shape=(n, n)).tocsr()

    def dijkstra(self, cell):
        from scipy.sparse.csgraph import dijkstra
        src = self.idx[cell]
        dist, pred = dijkstra(self.graph, directed=False, indices=src, return_predecessors=True)
        return dist, pred

    def dist_to(self, dist, cell):
        k = self.idx[cell]
        return float(dist[k]) if k >= 0 else math.inf

    def path(self, pred, target):
        k = self.idx[target]
        if k < 0:
            return None
        out = []
        while k >= 0:
            out.append(tuple(self.cells[k]))
            k = pred[k]
        out.reverse()
        return out


def line_free(F, a, b):
    """格子 a 到 b 的直线上每个采样点都在可达区域里。"""
    (i0, j0), (i1, j1) = a, b
    n = int(max(abs(i1 - i0), abs(j1 - j0)) * 3) + 1
    ii = np.rint(np.linspace(i0, i1, n + 1)).astype(int)
    jj = np.rint(np.linspace(j0, j1, n + 1)).astype(int)
    if (ii < 0).any() or (jj < 0).any() or (ii >= F.shape[0]).any() or (jj >= F.shape[1]).any():
        return False
    return bool(F[ii, jj].all())


def segment_clear(obst, a, b, radius):
    """格点圆车专用。两端已验证，轴向段最近距离在整数格点取得。
    斜线可能在两采样点之间擦过障碍角，按角点在线段上的投影精确复核。
    radius 以细格为单位。车心若要穿进占用方格，必先接近其角点。
    """
    if a[0] == b[0] or a[1] == b[1]:
        return True
    pad = math.ceil(radius)
    lo = np.maximum(np.minimum(a, b) - pad, 0)
    hi = np.maximum(a, b) + pad + 1
    rel = np.argwhere(obst[lo[0]:hi[0], lo[1]:hi[1]]) + lo - a
    d = np.subtract(b, a)
    t = np.clip((rel @ d) / (d @ d), 0., 1.)
    return bool((((rel - t[:, None] * d)**2).sum(axis=1) >= radius**2 - 1e-8).all())


def simplify(F, path, check=None):
    """直线化简：从当前点开始，跳到能直线看见的最远点。"""
    if len(path) <= 2:
        return list(path)
    out = [path[0]]
    k = 0
    while k < len(path) - 1:
        far = k + 1
        for m in range(len(path) - 1, k, -1):
            if line_free(F, path[k], path[m]) and (check is None or check(path[k], path[m])):
                far = m
                break
        out.append(path[far])
        k = far
    return out


def nearest_free(F, cell, max_r=40):
    """离 cell 最近的可达格（cell 自己可达就返回自己），找不到返回 None。"""
    i, j = cell
    H, W = F.shape
    if 0 <= i < H and 0 <= j < W and F[i, j]:
        return (i, j)
    for r in range(1, max_r + 1):
        best = None
        for di in range(-r, r + 1):
            for dj in (-r, r) if abs(di) != r else range(-r, r + 1):
                a, b = i + di, j + dj
                if 0 <= a < H and 0 <= b < W and F[a, b]:
                    d = di * di + dj * dj
                    if best is None or d < best[0]:
                        best = (d, (a, b))
        if best is not None:
            return best[1]
    return None


def corner_mask(obst):
    """细格的四个角都标障碍。边框补一行一列，地图外同样不可通行。"""
    blocked = np.pad(obst.astype(np.uint8), ((0, 1), (0, 1)), constant_values=1)
    return cv2.dilate(blocked, np.ones((2, 2), np.uint8), anchor=(1, 1),
                      borderType=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)


def corner_free(blocked, res, radius):
    """车心与障碍同在格点，最近障碍距离等于到原障碍方格的最短距离。"""
    dist = cv2.distanceTransform((~blocked).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return dist * res >= radius - 1e-7


def plan_axis(obst, res, axis, start_cell, spacing, margin, lane_snap=0.10, jump=0.30,
              touchup_area=0.2, body=None, room_planning=True):
    """按一个扫描方向规划。axis='y'：车道沿 y（车头朝 +y），扫描线沿 x 推进；
    axis='x'：车道沿 x（车头朝 +x）。返回 dict，路径点是 (行, 列) 格子坐标（原图坐标系）。
    lane_snap：车道可以在 ±lane_snap 米内挪到区间最长的那一列——墙面上一两格的毛刺会让
    恰好落在那一列的车道变短，挪开一两格就能走满全长。"""
    body = body or ROBOT_BODIES['car_chassis']
    heading = math.pi / 2 if axis == 'y' else 0.0
    corners = room_planning and body['shape'] == 'circle'
    if corners:
        obst = corner_mask(obst)
        F_full = corner_free(obst, res, body['radius'] + margin)
    else:
        F_full = cspace_free(obst, *body_kernel(res, heading, body, margin))
    start = nearest_free(F_full, start_cell)
    if start is None:
        return None
    n, lab = cv2.connectedComponents(F_full.astype(np.uint8), connectivity=4)
    F = lab == lab[start]
    # 车道沿行方向（y）时直接用；沿 x 时转置，规划完再把坐标换回来
    G = F if axis == 'y' else F.T
    swap = (lambda c: c) if axis == 'y' else (lambda c: (c[1], c[0]))
    cells = bcd_cells(G, jump_cells=int(round(jump / res)))
    s_cells = spacing / res
    snap = int(round(lane_snap / res))
    tol = max(1, int(round(0.05 / res)))   # 两条车道差不到 5 cm 就不重复加
    # 相邻车道最大间距 = 车宽 − 1 cm。车道在 ±lane_snap 内挪到区间最长的列时不能超过它，
    # 否则两条车道之间留一条没扫到的缝（12-11 离线：圆车在两个圆柱所在的列各留一条全高的缝）。
    max_gap = int((2 * body_half_width(body) - 0.01) / res)

    def blocked_frac(col, iv):
        if col < 0 or col >= G.shape[1]:
            return 1.0
        seg = G[iv[0]:iv[1] + 1, col]
        return 1.0 - float(seg.mean()) if len(seg) else 1.0

    # 车道列：单元边界分"真"（旁边是墙/障碍）和"假"（扫描线跳变切出来的，旁边是另一个单元）。
    # 真边界上一定放一条贴边车道；假边界不放，而是接着左邻单元最后一条车道按间距往后排，
    # 否则两个单元在交界处各放一条，车道挤在一起重复扫。
    # 已知局限：边界只有一段挨墙（如内墙端头外的单元）时按挨墙比例整体判真/假，判成假时挨墙那段
    # 没有贴墙车道。12-11 第四次实跑内墙 B 东侧因此漏了一条楔形（约 0.4 m²）。离线在三张地图上
    # 试过两种补法（挨墙段长就整体判真；只给挨墙段补短车道），覆盖率 +0.3~1.1 个百分点、重复率
    # +7~14 个百分点（短车道打乱往复顺序，连接段穿过已扫区），没有采用。
    last_lane = {}
    raw = []   # 每个单元的车道 [(列, i0, i1)]，G 坐标
    for ci, c in enumerate(cells):
        j0 = c['j0']
        j1 = j0 + len(c['ivs']) - 1
        left_real = blocked_frac(j0 - 1, c['ivs'][0]) >= 0.5
        right_real = blocked_frac(j1 + 1, c['ivs'][-1]) >= 0.5
        prev = [last_lane[k] for k in c.get('left', []) if k in last_lane]
        if left_real or not prev:
            first = j0
        else:
            # 左邻有时只在远端排过车道。继承列不能落在本单元以外，否则会负索引到另一列。
            first = max(j0, int(round(max(prev) + s_cells)))
        cols = []
        if first <= j1:
            if right_real and j1 - first > tol:
                nl = int(math.ceil((j1 - first) / s_cells)) + 1
                cols = sorted(set(int(round(v)) for v in np.linspace(first, j1, nl)))
            else:
                cols = [min(j1, int(round(v))) for v in np.arange(first, j1 + 1, s_cells)]
                if right_real and j1 - cols[-1] > tol:
                    cols.append(j1)
        elif right_real and j1 - max(prev) > tol:
            cols = [j1]   # 比一个车道间距还窄、右边贴墙：在墙边补一条，别留缝
        lanes = []
        used = set()
        last = max(prev) if (prev and not left_real) else None   # 左边最近一条车道的列
        for n_col, col in enumerate(cols):
            # 贴墙的第一条/最后一条车道不挪：挪进去就在墙边留一条缝
            edge = (n_col == 0 and left_real) or (n_col == len(cols) - 1 and right_real)
            lo, hi = (col, col) if edge else (max(j0, col - snap), min(j1, col + snap))
            if last is not None and not edge:
                hi = min(hi, last + max_gap)
            cand = [k for k in range(lo, hi + 1) if k not in used] or [min(col, max(lo, hi))]
            best = max(cand, key=lambda k: (c['ivs'][k - j0][1] - c['ivs'][k - j0][0],
                                            -abs(k - col)))
            if edge and last is not None and best - last > max_gap:
                # 贴墙车道离前一条太远：中间补一条
                mid = max(j0, min(j1, last + max_gap))
                if mid not in used and mid < best:
                    used.add(mid)
                    lanes.append((mid,) + tuple(c['ivs'][mid - j0]))
            used.add(best)
            i0, i1 = c['ivs'][best - j0]
            lanes.append((best, i0, i1))
            last = best
        if lanes:
            last_lane[ci] = lanes[-1][0]
        elif prev:
            last_lane[ci] = max(prev)   # 没排车道的窄单元：把左邻的车道位置传下去
        raw.append(lanes)
    keep = [ci for ci, lanes in enumerate(raw) if lanes]
    cells = [cells[ci] for ci in keep]
    lanes_per_cell = [[(swap((i0, col)), swap((i1, col))) for (col, i0, i1) in raw[ci]]
                      for ci in keep]   # (低端, 高端)，原图 (行, 列)

    graph = GridGraph(F)
    order = order_cells(graph, lanes_per_cell, start, res if corners else None)
    actions = []   # [('clean'|'transit', [格子...])]
    pos = start
    for ci, rev, end in order:
        lanes = lanes_per_cell[ci][::-1] if rev else lanes_per_cell[ci]
        entry = lanes[0][end]
        if entry != pos:
            _, pred = graph.dijkstra(pos)
            p = graph.path(pred, entry)
            if not p:
                continue
            if len(p) > 1:
                actions.append(('transit', simplify(F, p)))
        pts = []
        e = end
        for k, lane in enumerate(lanes):
            a, b = lane[e], lane[1 - e]
            if pts and pts[-1] != a:
                if not line_free(F, pts[-1], a):
                    _, pr = graph.dijkstra(pts[-1])
                    link = graph.path(pr, a)
                    if link is None:
                        continue
                    pts.extend(simplify(F, link)[1:-1])
            pts.extend([a, b] if a != b else [a])
            e = 1 - e
        actions.append(('clean', pts))
        pos = pts[-1]
    plan = {'axis': axis, 'heading': heading, 'F': F, 'graph': graph, 'start': start,
            'cells': cells, 'actions': actions, 'body': body, 'obst': obst,
            'corner_grid': corners}
    add_touchups(plan, obst, res, min_area=touchup_area)
    if corners:
        plan['segment_clear'] = partial(segment_clear, obst, radius=(body['radius'] + margin) / res)
        plan['before_edges'] = plan['predicted_cells']
        original = plan['actions']
        polish_route(plan, res)
        _check_route_clearance(plan, res)
        # 按修正后的扫带复核总收益。回退时，原始转场的斜线也要检查。
        if not plan['before_edges'] <= plan['predicted_cells'] <= plan['coverable_cells']:
            plan['actions'] = original
            plan['edge_waypoints'] = 0
            _check_route_clearance(plan, res)
    return plan


def _check_route_clearance(plan, res):
    """长斜线距障碍过近时，沿可行图重新连接两端，保留现有车道顺序。"""
    graph, free, clear = plan['graph'], plan['F'], plan['segment_clear']
    actions = []
    for kind, points in plan['actions']:
        fixed = [points[0]]
        for a, b in zip(points, points[1:]):
            if clear(a, b):
                fixed.append(b)
            else:
                _, pred = graph.dijkstra(a)
                fixed.extend(simplify(free, graph.path(pred, b), clear)[1:])
        actions.append((kind, fixed))
    plan['actions'] = actions
    plan['predicted_cells'] = int(predicted_cover(plan, free.shape, res).sum())


def predicted_cover(plan, shape, res):
    """按规划路线估算会扫到的格子：车心走过的线，用车身形状膨胀（长方形车按固定朝向）。"""
    k0, K0 = body_kernel(res, plan['heading'], plan['body'], 0.0, touch=False)
    trace = np.zeros(shape, dtype=np.uint8)
    pos = plan['start']
    for _, pts in plan['actions']:
        for p in pts:
            cv2.line(trace, (int(pos[1]), int(pos[0])), (int(p[1]), int(p[0])), 1, 1)
            pos = p
    trace[plan['start']] = 1
    return cv2.dilate(trace, np.ascontiguousarray(k0[::-1, ::-1]), anchor=(K0, K0)) > 0


def _best_strip(component, F, disk):
    """选取能扫到最多漏扫格的横向或纵向车道，平局取短。中段按矩形计数，两端按半圆计数。"""
    best = None
    r = disk.shape[0] // 2
    y = np.arange(-r, r + 1)[:, None]
    for transpose in (False, True):
        mask = (component.T if transpose else component).astype(np.float32)
        free = F.T if transpose else F
        # 对车心在 (i,j) 的一条竖向车道，前后端的半圆不计直径，避免重计。

        def count(region):
            counts = cv2.filter2D(mask, -1, region.astype(np.float32),
                                  borderType=cv2.BORDER_CONSTANT)
            return np.rint(counts).astype(int)

        before, after = count(disk & (y < 0)), count(disk & (y > 0))
        mid = count(disk & (y == 0))
        useful = (before + mid + after > 0) & free
        for j in np.flatnonzero(useful.any(axis=0)):
            for lo, hi in _runs(free[:, j]):
                indices = np.flatnonzero(useful[lo:hi + 1, j]) + lo
                if not len(indices):
                    continue
                a, b = indices[0], indices[-1]
                gain = before[a, j] + mid[a:b + 1, j].sum() + after[b, j]
                # 内收两端，直到再缩短就会少扫格子。
                while a < b and before[a, j] + mid[a, j] == before[a + 1, j]:
                    a += 1
                while b > a and after[b, j] + mid[b, j] == after[b - 1, j]:
                    b -= 1
                score = (gain, a - b)
                if best is None or score > best[0]:
                    best = score, ((j, a), (j, b)) if transpose else ((a, j), (b, j))
    return best[1] if best else None


def _insert_strip(plan, ends, replace_transit=True):
    """在主路线附近插入一条短车道。比较两个方向和转场位置，保留原清扫段。"""
    graph, F = plan['graph'], plan['F']
    routes = {pt: graph.dijkstra(pt) for pt in set(ends)}

    def distance(pt, other):
        return graph.dist_to(routes[pt][0], other)

    def link(pt, other):
        if line_free(F, pt, other):
            return [pt, other] if pt != other else [pt]
        return simplify(F, graph.path(routes[pt][1], other))

    actions = plan['actions']
    best = None
    for entry, exit_ in (ends, ends[::-1]):
        for k, (kind, pts) in enumerate(actions):
            # 替换一段转场，或在原路线上绕一小圈再接回；也允许在最后直接补扫。
            for i, a in enumerate(pts):
                replace = replace_transit and kind == 'transit' and i + 1 < len(pts)
                b = pts[i + 1] if replace else a
                at_end = k == len(actions) - 1 and i == len(pts) - 1
                cost = distance(entry, a)
                if not at_end:
                    cost += distance(exit_, b) - math.dist(a, b)
                if best is None or cost < best[0]:
                    best = (cost, k, i, replace, at_end, entry, exit_)
    _, k, i, replace, at_end, entry, exit_ = best
    kind, pts = actions[k]
    j = i + int(replace)
    route = link(entry, pts[i])[::-1]
    if entry != exit_:
        route.append(exit_)
    if not at_end:
        route.extend(link(exit_, pts[j])[1:])
    new = [(kind, pts[:i + 1]), ('touchup', route), (kind, pts[j:])]
    actions[k:k + 1] = [(tag, ps) for tag, ps in new if len(ps) > 1]


def _repair_strips(plan, coverable, covered, res, min_area, limit, disk):
    """面积门槛针对可扫但未扫的连通块。每次补一条直线，重新评估实际收益。"""
    F = plan['F']
    radius = disk.shape[0] // 2
    plan['touchup_strips'] = 0
    plan['touchup_points'] = 0
    for _ in range(limit):
        missed = (coverable & ~covered).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(missed, connectivity=8)
        if n <= 1:
            break
        k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        x, y, w, h, area = stats[k]
        if area * res * res < min_area:
            break
        i, j = max(0, y - radius), max(0, x - radius)
        crop = np.s_[i:y+h+radius, j:x+w+radius]
        strip = _best_strip(labels[crop] == k, F[crop], disk)
        if strip is None or plan['touchup_points'] + len(set(strip)) > limit:
            break
        old = plan['actions'].copy()
        ends = [(a + i, b + j) for a, b in strip]
        # 有时原转场本身正好覆盖另一片空地。如果改道得不偿失，保留该转场再试。
        for replace_transit in (True, False):
            _insert_strip(plan, ends, replace_transit)
            updated = predicted_cover(plan, F.shape, res)
            if (coverable & updated).sum() > (coverable & covered).sum():
                break
            plan['actions'] = old.copy()
        else:
            break
        covered = updated
        plan['touchup_points'] += len(set(strip))
        plan['touchup_strips'] += 1
    plan['predicted_cells'] = int((coverable & covered).sum())


def add_touchups(plan, obst, res, min_area=0.2, max_points=40):
    """圆车按漏扫连通块面积筛选，沿途插入补扫车道。原麦轮车保留旧策略，
    按单点新增面积筛选，按路网距离就近串起来，追加在主路线后面。
    max_points 限制补扫目标点总数，一条直线占两个端点，转场不计入。
    """
    F, graph = plan['F'], plan['graph']
    k0, K0 = body_kernel(res, plan['heading'], plan['body'], 0.0, touch=False)
    k0r = np.ascontiguousarray(k0[::-1, ::-1])
    coverable = (cv2.dilate(F.astype(np.uint8), k0r, anchor=(K0, K0)) > 0) & ~obst
    covered = predicted_cover(plan, F.shape, res)
    plan['coverable_cells'] = int(coverable.sum())
    plan['predicted_main_cells'] = int((coverable & covered).sum())
    if plan['body']['shape'] == 'circle':
        _repair_strips(plan, coverable, covered, res, min_area, max_points, k0)
        return
    U = (coverable & ~covered).astype(np.float32)
    kf = k0.astype(np.float32)
    min_cells = min_area / (res * res)
    points = []
    for _ in range(max_points):
        counts = cv2.filter2D(U, -1, kf, anchor=(K0, K0), borderType=cv2.BORDER_CONSTANT)
        counts[~F] = 0
        k = int(np.argmax(counts))
        if counts.flat[k] < min_cells:
            break
        c = np.unravel_index(k, F.shape)
        points.append((int(c[0]), int(c[1])))
        i0, j0 = c[0] - K0, c[1] - K0
        sub = U[max(0, i0):i0 + 2 * K0 + 1, max(0, j0):j0 + 2 * K0 + 1]
        ks = k0[max(0, -i0):max(0, -i0) + sub.shape[0], max(0, -j0):max(0, -j0) + sub.shape[1]]
        sub[ks > 0] = 0
    # 就近串起来
    pos = plan['actions'][-1][1][-1] if plan['actions'] else plan['start']
    todo = list(points)
    while todo:
        dist, pred = graph.dijkstra(pos)
        ds = [graph.dist_to(dist, p) for p in todo]
        n = int(np.argmin(ds))
        if not math.isfinite(ds[n]):
            break
        p = todo.pop(n)
        path = graph.path(pred, p)
        if path and len(path) > 1:
            plan['actions'].append(('touchup', simplify(F, path)))
            pos = p
    plan['touchup_points'] = len(points)
    plan['predicted_cells'] = int((coverable & predicted_cover(plan, F.shape, res)).sum())


def _follow_edge(wall):
    """只合并共线段。即使只有一格的台阶，抹平后长边也可能少扫一条带。"""
    line = [wall[0]]
    for a, b, c in zip(wall, wall[1:], wall[2:]):
        if (b[0]-a[0], b[1]-a[1]) != (c[0]-b[0], c[1]-b[1]):
            line.append(b)
    line.append(wall[-1])
    return line


def _aisle_return(free, points, res):
    """窄通道同端进出时，尝试改成沿两侧走一个来回。只根据局部可行域生成候选。"""
    pts = np.asarray(points)
    span = np.ptp(pts, axis=0)
    axis = int(span.argmax())
    if span[axis]*res < .8 or span[1-axis]*res > .32:
        return None
    u, v = pts[:, axis], pts[:, 1-axis]
    left, right = int(u.min()), int(u.max())
    if min(max(u[0], u[-1])-left, right-min(u[0], u[-1]))*res > .4:
        return None
    g = free if axis == 0 else free.T
    lo, hi = int(v.min()), int(v.max())
    strip = g[left:right+1, lo:hi+1]
    if not strip.any(axis=1).all():
        return None
    # 同一截面遇到墙或家具分隔时拒绝合并。
    low = strip.argmax(axis=1)
    high = hi-lo-strip[:, ::-1].argmax(axis=1)
    if not np.array_equal(high-low+1, strip.sum(axis=1)):
        return None
    edges = []
    for edge in (low, high):
        wall = [(left+k, lo+int(y)) for k, y in enumerate(edge)]
        if axis == 1:
            wall = [(y, x) for x, y in wall]
        if u[0]-left > right-u[0]:
            wall.reverse()
        edges.append(_follow_edge(wall))
    if v[0] > v[-1]:
        edges.reverse()
    alt = [points[0]]
    for pt in edges[0] + edges[1][::-1] + [points[-1]]:
        if pt != alt[-1]:
            alt.append(pt)
    if len(alt) >= len(points) or not all(line_free(free, a, b) for a, b in zip(alt, alt[1:])):
        return None
    extra = sum(map(math.dist, alt, alt[1:])) - sum(map(math.dist, points, points[1:]))
    return alt if extra*res <= .02 else None


def polish_route(plan, res):
    """圆车局部优化。按清扫带计数删掉回头路，只在确有漏扫的位置贴边走。"""
    free = plan['F']
    disk, k = body_kernel(res, 0., plan['body'], 0., touch=False)
    counts = np.zeros(free.size, np.int32)
    height, width = free.shape

    def band(a, b):
        y, x = max(0, min(a[0], b[0])-k), max(0, min(a[1], b[1])-k)
        end_y = min(height, max(a[0], b[0])+k+1)
        end_x = min(width, max(a[1], b[1])+k+1)
        mask = np.zeros((end_y-y, end_x-x), np.uint8)
        cv2.line(mask, (a[1]-x, a[0]-y), (b[1]-x, b[0]-y), 1)
        dy, dx = np.nonzero(cv2.dilate(mask, disk))
        return (dy+y)*width + dx+x

    route = [plan['start']]
    tags, bands = [], []
    for tag, pts in plan['actions']:
        for pt in pts:
            if pt != route[-1]:
                hit = band(route[-1], pt)
                counts[hit] += 1
                route.append(pt)
                tags.append(tag)
                bands.append(hit)
    if not tags:
        return

    def shortcuts():
        i = 0
        while i < len(route)-2:
            old = 0.
            best = None
            for j in range(i+1, min(len(route), i+9)):
                old += math.dist(route[j-1], route[j])
                counts[bands[j-1]] -= 1
                saving = (old-math.dist(route[i], route[j]))*res
                if j <= i+1 or not line_free(free, route[i], route[j]):
                    continue
                # 允许合并相邻共线段。其余近路必须确实省路，且不得切掉明显的独有清扫带。
                if saving < .012 and old > math.dist(route[i], route[j]) + 1e-6:
                    continue
                direct = band(route[i], route[j])
                counts[direct] += 1
                lost = sum(np.count_nonzero(counts[b] == 0) for b in bands[i:j])
                counts[direct] -= 1
                # 每少停一次允许再让出 10 cm²，总计至多 90 cm²。
                if lost * res**2 <= min(.009, .018*saving + .001*(j-i-1)):
                    best = j, direct
            for b in bands[i:j]:
                counts[b] += 1
            if best:
                j, direct = best
                for b in bands[i:j]:
                    counts[b] -= 1
                counts[direct] += 1
                tag = 'clean' if 'clean' in tags[i:j] else tags[i]
                tags[i:j] = [tag]
                bands[i:j] = [direct]
                del route[i+1:j]
            else:
                i += 1

    shortcuts()
    # 只检查车心可行区的轮廓。用原车道两端连接一小段边界，避免全屋再绕一圈。
    border = free & ~cv2.erode(free.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    gain = cv2.filter2D((counts==0).reshape(free.shape).astype(np.float32), -1,
                        disk.astype(np.float32), borderType=cv2.BORDER_CONSTANT)
    accepted = 0
    gain[~border] = 0
    # 预筛最多 130 个相距至少 11 cm 的边界点。真正插入时按最新计数复核收益。
    for _ in range(130):
        center = np.unravel_index(np.argmax(gain), gain.shape)
        if gain[center]*res**2 < .007:
            break
        rad = max(1, int(round(.11/res)))
        cv2.circle(gain, center[::-1], rad, 0., -1)
        hit = band(center, center)
        if (counts[hit]==0).sum()*res**2 < .007:
            continue
        candidates = []
        for i, (a, b) in enumerate(zip(route, route[1:])):
            extra = (math.dist(a, center)+math.dist(center, b)-math.dist(a, b))*res
            if extra < 1.4:
                candidates.append((extra, i))
        best = None
        for extra, i in sorted(candidates)[:12]:
            a, b = route[i:i+2]
            if not line_free(free, a, center) or not line_free(free, center, b):
                continue
            new = [band(a, center), band(center, b)]
            old = bands[i]
            counts[old] -= 1
            add = 0
            for z in new:
                add += np.count_nonzero(counts[z] == 0)
                counts[z] += 1
            loss = np.count_nonzero(counts[old] == 0)
            for z in new:
                counts[z] -= 1
            add -= np.count_nonzero(counts[old] == 0)
            counts[old] += 1
            # add 已经是净增格数，再扣一次被改道丢掉的独有格，优先保护原车道。
            score = (add-loss)*res**2 - .027*extra
            if score > .009 and (best is None or score > best[0]):
                best = score, i, new
        if best:
            _, i, new = best
            counts[bands[i]] -= 1
            for z in new:
                counts[z] += 1
            bands[i:i+1] = new
            route.insert(i+1, center)
            tags[i:i+1] = [tags[i]]*2
            accepted += 1
    shortcuts()

    # 把狭长死胡同里的横向锯齿换成靠两侧的往返。入口和出口、连通性与实际扫带都要复核。
    i = 0
    while i < len(route)-5:
        for j in range(min(len(route)-1, i+30), i+4, -1):
            if math.dist(route[i], route[j])*res > .48:
                continue
            alt = _aisle_return(free, route[i:j+1], res)
            if not alt:
                continue
            old = bands[i:j]
            new = [band(a, b) for a, b in zip(alt, alt[1:])]
            # 去重后再数新增和丢失的格子，避免转弯重叠被多次计算。
            gain = np.count_nonzero(counts[np.unique(np.concatenate(new))] == 0)
            for z in old:
                counts[z] -= 1
            for z in new:
                counts[z] += 1
            loss = np.count_nonzero(counts[np.unique(np.concatenate(old))] == 0)
            if loss*res**2 <= .025 and (loss-gain)*res**2 <= .003:
                route[i:j+1] = alt
                bands[i:j] = new
                tags[i:j] = ['clean']*len(new)
                break
            for z in new:
                counts[z] -= 1
            for z in old:
                counts[z] += 1
        i += 1

    # 两条车道交叉或折返时，反向走中间一段，缩短两条连接线的总长。
    # 只改变端点之间的连接，内部清扫带不变。每次接纳后重新计算候选。
    for _ in range(24):
        coords = np.array(route, dtype=float)
        lengths = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        i, j = np.triu_indices(len(tags), 2)
        savings = (lengths[i] + lengths[j] - np.linalg.norm(coords[i]-coords[j], axis=1)
                   - np.linalg.norm(coords[i+1]-coords[j+1], axis=1))*res
        ok = np.flatnonzero(savings > .07)
        for t in ok[np.argsort(-savings[ok])]:
            a, b = i[t], j[t]
            if not (line_free(free, route[a], route[b]) and line_free(free, route[a+1], route[b+1])):
                continue
            left, right = band(route[a], route[b]), band(route[a+1], route[b+1])
            counts[bands[a]] -= 1
            counts[bands[b]] -= 1
            counts[left] += 1
            counts[right] += 1
            lost = sum(np.count_nonzero(counts[z] == 0) for z in (bands[a], bands[b]))
            if lost * res**2 <= min(.005, .01*savings[t]):
                route[a+1:b+1] = route[a+1:b+1][::-1]
                tags[a+1:b] = tags[a+1:b][::-1]
                bands[a+1:b] = bands[a+1:b][::-1]
                bands[a], bands[b] = left, right
                break
            counts[left] -= 1
            counts[right] -= 1
            counts[bands[a]] += 1
            counts[bands[b]] += 1
        else:
            break
    shortcuts()
    actions = []
    for i, tag in enumerate(tags):
        if not actions or actions[-1][0] != tag:
            actions.append((tag, [route[i]]))
        actions[-1][1].append(route[i+1])
    plan['actions'] = actions
    plan['edge_waypoints'] = accepted
    plan['predicted_cells'] = int(np.count_nonzero(counts))


def room_regions(graph, res):
    """在车心可行区内收出房间核心，按路网距离分配门口及窄通道。"""
    from scipy.sparse.csgraph import dijkstra
    free = graph.F
    dt = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (dt * res >= .27).astype(np.uint8), connectivity=4)
    keep = stats[:, cv2.CC_STAT_AREA] * res**2 >= .05
    keep[0] = False
    core = labels[free]
    seeds = np.flatnonzero(keep[core])
    regions = np.zeros(free.shape, dtype=np.int32)
    if len(seeds):
        _, _, nearest = dijkstra(graph.graph, indices=seeds, min_only=True,
                                 return_predecessors=True)
        ok = nearest >= 0
        out = np.zeros(len(core), np.int32)
        out[ok] = core[nearest[ok]]
        regions[free] = out
    return regions


def refine_order(order, costs, reverse):
    """固定顺序下动态规划选入口和出口，再按 2-opt 反转一段访问顺序。包含回充。"""
    # 每个单元的 4 种扫法连续编号。最后一个编号是充电座。
    dock = len(costs) - 1
    seq = np.array(order, dtype=int)
    if len(seq) < 2:
        return list(seq)
    for _ in range(40):
        modes = (seq[:, None] // 4) * 4 + np.arange(4)
        prev = []
        dist = costs[dock, modes[0]]
        for a, b in zip(modes, modes[1:]):
            alt = dist[:, None] + costs[a[:, None], b]
            prev.append(alt.argmin(axis=0))
            dist = alt.min(axis=0)
        k = int(np.argmin(dist + costs[modes[-1], dock]))
        seq[-1] = modes[-1, k]
        for i in range(len(prev)-1, -1, -1):
            k = prev[i][k]
            seq[i] = modes[i, k]
        # 反向行驶交换入口出口，内部的转场代价不变。
        left = np.r_[dock, seq[:-1]]
        right = np.r_[seq[1:], dock]
        change = (costs[left[:, None], reverse[seq]] + costs[reverse[seq][:, None], right]
                  - costs[left, seq][:, None] - costs[seq, right])
        change[np.tril_indices(len(seq))] = np.inf
        i, j = np.unravel_index(np.argmin(change), change.shape)
        if change[i, j] >= -1e-6:
            break
        seq[i:j+1] = reverse[seq[i:j+1][::-1]]
    return list(seq)


def order_cells(graph, lanes_per_cell, start, res=None):
    """单元访问顺序：每个单元有 4 种进法（从第一条或最后一条车道进，从低端或高端进），
    进法定了出口也就定了（车道数奇偶决定从哪头出）。目标 = 从充电座出发、扫完所有单元、
    再回充电座的总转场距离。传入分辨率时考虑分区和进出方向，否则沿用多起点贪心排序。"""
    from scipy.sparse.csgraph import dijkstra
    opts = {}   # (ci, rev, end) -> (入口格, 出口格)
    for ci, lanes in enumerate(lanes_per_cell):
        for rev in (False, True):
            ls = lanes[::-1] if rev else lanes
            for end in (0, 1):
                exit_end = end if len(ls) % 2 == 0 else 1 - end
                opts[(ci, rev, end)] = (ls[0][end], ls[-1][exit_end])
    pts = sorted({start} | {p for io in opts.values() for p in io})
    node = [int(graph.idx[p]) for p in pts]
    # 只保留端点之间的距离。分批计算，避免数百个起点各存一份全图。
    D = np.empty((len(pts), len(pts)))
    for begin in range(0, len(node), 32):
        batch = node[begin:begin+32]
        D[begin:begin+len(batch)] = dijkstra(graph.graph, directed=False, indices=batch)[:, node]
    row = {p: k for k, p in enumerate(pts)}

    if res is not None and lanes_per_cell:
        keys = list(opts)
        regions = room_regions(graph, res)
        # 长车道可能穿过门口，用它的中点分配单元。房间切换只加软代价，允许穿越走廊。
        rooms = []
        for lanes in lanes_per_cell:
            a, b = lanes[len(lanes)//2]
            rooms.append(regions[(a[0]+b[0])//2, (a[1]+b[1])//2])
        room = np.r_[np.repeat(rooms, 4), regions[start]]
        entry = [row[opts[key][0]] for key in keys] + [row[start]]
        exit_ = [row[opts[key][1]] for key in keys] + [row[start]]
        travel = D[np.ix_(exit_, entry)] * res
        del D
        switch = room[:, None] != room
        reverse = np.array([4*i + 2*(not rev) + (end ^ (len(lanes_per_cell[i]) % 2))
                            for i, rev, end in keys])
        dock = len(keys)
        best = None
        costs = travel + .40 * switch
        for penalty in (0., .40):
            dist = travel + penalty * switch
            # 批量从不同首单元出发，构造候选顺序，精排一小组。
            trials = np.arange(dock)
            paths = [trials]
            totals = dist[dock, trials].copy()
            used = np.zeros((dock, len(rooms)), bool)
            for _ in range(len(rooms)-1):
                used[np.arange(dock), trials // 4] = True
                options = dist[trials, :-1].reshape(dock, -1, 4)
                options[used] = np.inf
                nxt = options.reshape(dock, -1).argmin(axis=1)
                totals += dist[trials, nxt]
                paths.append(nxt)
                trials = nxt
            totals += dist[trials, dock]
            candidates = np.stack(paths, axis=1)
            for idx in np.argsort(totals)[:8]:
                seq = refine_order(candidates[idx], dist, reverse)
                score = costs[[dock]+seq, seq+[dock]].sum()
                if best is None or score < best[0]:
                    best = score, seq
        return [keys[i] for i in best[1]]

    def d(a, b):
        return float(D[row[a], row[b]])

    n = len(lanes_per_cell)
    best = None
    for first in opts:
        order = [first]
        done = {first[0]}
        pos = opts[first][1]
        total = d(start, opts[first][0])
        while len(done) < n:
            cand = min((o for o in opts if o[0] not in done), key=lambda o: d(pos, opts[o][0]))
            total += d(pos, opts[cand][0])
            order.append(cand)
            done.add(cand[0])
            pos = opts[cand][1]
        total += d(pos, start)
        if best is None or total < best[0]:
            best = (total, order)
    return best[1] if best else []


def plan_length(plan, res):
    total, vertices = 0.0, 0
    for _, pts in plan['actions']:
        for a, b in zip(pts[:-1], pts[1:]):
            total += math.hypot(a[0] - b[0], a[1] - b[1]) * res
        vertices += len(pts)
    return total, vertices


def planning_origin(ox, oy, res, corner_grid):
    """格点车心对应原地图的格角。平移半格后沿用格心的坐标换算，原始占据图不动。"""
    shift = res / 2 if corner_grid else 0.
    return ox - shift, oy - shift


def plan_coverage(data, res, start_cell, spacing, margin, axis='auto', speed=0.3, stop_cost=1.5,
                  upsample=2, touchup_area=0.2, body=None, room_planning=True):
    """两个方向都规划。圆车每多覆盖 1 个百分点，允许约 10% 的额外耗时。
    upsample：规划前把地图每格切成 upsample×upsample 小格。车身膨胀是按格算的，5 cm 格子下
    "车身碰到格子任何部分就算"会额外让出最多半格，贴墙车道离墙就远了；2.5 cm 下让出的减半。
    圆车分区模式用细格角点作车心，避免多退半格。调用方用 planning_origin 取得细格坐标原点。"""
    obst = obstacle_mask(data)
    if upsample > 1:
        obst = np.repeat(np.repeat(obst, upsample, axis=0), upsample, axis=1)
        res = res / upsample
        start_cell = (start_cell[0] * upsample + upsample // 2,
                      start_cell[1] * upsample + upsample // 2)
    axes = ['x', 'y'] if axis == 'auto' else [axis]
    best = None
    for ax in axes:
        p = plan_axis(obst, res, ax, start_cell, spacing, margin, touchup_area=touchup_area,
                      body=body, room_planning=room_planning)
        if p is None:
            continue
        length, vertices = plan_length(p, res)
        p['length'] = length
        p['vertices'] = vertices
        p['est_time'] = length / speed + vertices * stop_cost
        # 圆车两个方向的可扫区相同。以时间衡量绕路和重复行驶的代价，
        # 每漏扫 1 个百分点加收预计用时的 10%，避免只因少排了车道就胜出。
        missed = 1 - p['predicted_cells'] / max(1, p['coverable_cells'])
        penalty = 10.0 * missed if p['body']['shape'] == 'circle' else 0.0
        p['score'] = p['est_time'] * (1 + penalty)
        if best is None or p['score'] < best['score']:
            best = p
    if best is not None:
        best['res'] = res
    return best


# ---------------------------------------------------------------------------
# ROS 节点
# ---------------------------------------------------------------------------
class LiveObstacles:
    """把近期雷达端点叠加在冻结的覆盖图上。原图限定可行区域，临时层只能缩小它。"""

    def __init__(self, plan, origin, margin, memory=30.0):
        self.base = plan['F']
        self.segment_clear = plan.get('segment_clear')
        self.origin = origin
        self.res = plan['res']
        self.radius = plan['body']['radius']
        self.memory = memory
        self.seen = np.full(self.base.shape, -np.inf)
        self.stamp = -math.inf
        self.points = np.empty((0, 2))
        self.kernel = body_kernel(self.res, 0., plan['body'], max(.04, margin))
        # 只对新增障碍使用完整规划余量。已建图墙面在 SLAM 中会有几厘米抖动，
        # 仍用所有原始命中点做近距离检查，避免把真实障碍当作地图误差。
        self.known = cv2.distanceTransform((~plan['obst']).astype(np.uint8),
                                           cv2.DIST_L2, 5) * self.res <= .06
        self.close_kernel = body_kernel(self.res, 0., plan['body'], .015)

    def observe(self, stamp, sensor_pose, scan):
        if stamp <= self.stamp:
            return
        r = np.asarray(scan.ranges)
        idx = np.flatnonzero(np.isfinite(r) & (r >= scan.range_min) & (r <= scan.range_max))
        if not len(idx):
            return
        x, y, yaw = sensor_pose
        theta = yaw + scan.angle_min + idx * scan.angle_increment
        rays = np.column_stack((np.cos(theta), np.sin(theta)))
        sensor = np.array([x, y])
        # 沿真实有效的光束清除已穿过的旧障碍，保留被近处物体挡住的背面。
        # 不能把点云投影产生的空角度（+inf）当成通行证据。
        limit = 3.5
        lengths = np.minimum(r[idx], limit) - 2*self.res
        src = np.floor((sensor - self.origin) / self.res).astype(np.int32)
        ends = sensor + rays * lengths[:, None]
        dst = np.floor((ends - self.origin) / self.res).astype(np.int32)
        lines = np.stack((np.broadcast_to(src, dst.shape), dst), axis=1)
        cv2.polylines(self.seen, list(lines), False, -math.inf, 1)
        near = r[idx] <= limit
        self.points = sensor + rays[near] * r[idx[near], None]
        self.stamp = stamp
        j, i = np.floor((self.points - self.origin) / self.res).astype(int).T
        h, w = self.base.shape
        ok = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        self.seen[i[ok], j[ok]] = stamp

    def obstructed(self, pose, target, horizon):
        """检测圆形机身沿下一段扫过的区域。背后障碍不应阻止车辆远离。"""
        delta = np.subtract(target, pose[:2], dtype=float)
        length = np.linalg.norm(delta)
        if length < .001:
            return False
        delta /= length
        rel = self.points - pose[:2]
        along = rel @ delta
        offset = rel - np.clip(along, 0., min(horizon, length))[:, None] * delta
        return bool(np.any((along > 0.) & ((offset**2).sum(axis=1) < (self.radius + .018)**2)))

    def wall_target(self, pose, target):
        """定位偏差可能让车道端点过于靠近已知家具。小幅向内收，不能越过未知障碍。"""
        # 长车道可能在距终点 70 cm 之前就触发避障。提前看已观测到的墙面，
        # 留出刹停距离和转向空间。沿途仍逐帧检查雷达，保持原避障阈值。
        if not len(self.points) or math.dist(pose[:2], target) > 1.80:
            return None
        dist2 = ((self.points - target)**2).sum(axis=1)
        k = int(np.argmin(dist2))
        if dist2[k] >= (self.radius + .040)**2:
            return None
        j, i = np.floor((self.points[k] - self.origin) / self.res).astype(int)
        h, w = self.base.shape
        if not (0 <= i < h and 0 <= j < w):
            return None
        src = tuple(np.floor((np.array(pose[:2])-self.origin)/self.res).astype(int)[::-1])
        ref = np.floor((np.array(target)-self.origin)/self.res).astype(int)[::-1]
        if not self.known[i, j]:
            # 墙角激光端点与栅格墙面可能相差数厘米。只有目标紧贴可行区边界、
            # 且命中点距已知带至多两格时才尝试内收。临时障碍层保持原样。
            y, x = ref
            if not (1 <= y < h-1 and 1 <= x < w-1 and self.base[y, x]):
                return None
            if self.base[y-1:y+2, x-1:x+2].all():
                return None
            radius = min(2, int(.055 / self.res))
            if not self.known[max(0, i-radius):i+radius+1, max(0, j-radius):j+radius+1].any():
                return None
        candidates = []
        for di in range(-2, 3):
            for dj in range(-2, 3):
                step = math.hypot(di, dj)*self.res
                if not 0 < step <= .055:
                    continue
                dest = tuple(ref + (di, dj))
                xy = (target[0]+dj*self.res, target[1]+di*self.res)
                if (((self.points-xy)**2).sum(axis=1).min() >= (self.radius+.04)**2
                        and line_free(self.base, src, dest)
                        and (self.segment_clear is None or self.segment_clear(src, dest))
                        and not self.obstructed(pose, xy, .55)):
                    candidates.append((step, math.dist(pose[:2], xy), xy))
        return min(candidates)[2] if candidates else None

    def free_masks(self, now):
        novel = (self.seen >= now - self.memory) & ~self.known
        safe = cspace_free(novel | (self.seen >= now - 1.), *self.close_kernel)
        free = self.base & safe & cspace_free(novel, *self.kernel)
        return free, safe

    def route(self, now, start, end):
        """重算当前连通分量。禁止把被障碍覆盖的终点投影到障碍另一侧。"""
        free, safe = self.free_masks(now)
        h, w = free.shape
        for i, j in (start, end):
            if not (0 <= i < h and 0 <= j < w):
                return None
        if not free[end] or not safe[start]:
            return None
        # 量化和跟线误差可能使当前位置落在 5 cm 规划余量内。最多用两格恢复余量，
        # 这一步仍须保持机身和雷达净空，不能移动目标或穿越障碍。
        a = nearest_free(free, start, max_r=2)
        if a is None or not line_free(safe, start, a):
            return None
        graph = GridGraph(free)
        dist, pred = graph.dijkstra(a)
        if not math.isfinite(graph.dist_to(dist, end)):
            return None
        path = simplify(free, graph.path(pred, end), self.segment_clear)
        return path if a == start else [start] + path


class DetourCoverage:
    """用地图位姿记录清扫足迹。只沿本次绕开的车道补扫，不把转场当作待扫车道。"""

    def __init__(self, plan):
        self.res = plan['res']
        self.disk, self.k = body_kernel(self.res, 0., plan['body'], 0., touch=False)
        self.swept = np.zeros_like(plan['F'], dtype=bool)

    def visit(self, cell):
        i, j = cell
        h, w = self.swept.shape
        k = self.k
        i0, i1 = max(0, i-k), min(h, i+k+1)
        j0, j1 = max(0, j-k), min(w, j+k+1)
        if i0 < i1 and j0 < j1:
            self.swept[i0:i1, j0:j1] |= self.disk[i0-i+k:i1-i+k, j0-j+k:j1-j+k] != 0

    def missed(self, start, goal):
        trace = np.zeros(self.swept.shape, dtype=np.uint8)
        cv2.line(trace, start[::-1], goal[::-1], 1)
        return (cv2.dilate(trace, self.disk) != 0) & ~self.swept


def repeats_blocked_approach(route, blocked):
    """同一目标绕行时，不重新驶入刚刚走不通的路段。允许反向退出。"""
    for old_start, old_end in blocked:
        old = np.subtract(old_end, old_start, dtype=float)
        length = np.linalg.norm(old)
        if length < .05:
            continue
        # 比较原来停车点前方的一小段，允许栅格量化和定位抖动。
        sample = old_start + old * min(.18 / length, .8)
        for start, end in zip(route, route[1:]):
            new = np.subtract(end, start, dtype=float)
            size = np.linalg.norm(new)
            if size < .01 or new @ old < .8 * size * length:
                continue
            ratio = np.clip((sample - start) @ new / size**2, 0., 1.)
            if np.linalg.norm(sample - (start + ratio*new)) < .10:
                return True
    return False


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def cleaner_class():
    import rclpy
    from action_msgs.msg import GoalStatusArray
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import OccupancyGrid, Path
    from rclpy.clock import Clock, ClockType
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.time import Time
    from std_msgs.msg import Empty, String
    from tf2_ros import Buffer, TransformListener, TransformException
    from sensor_msgs.msg import LaserScan
    from rclpy.qos import qos_profile_sensor_data

    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)

    class CoverageCleaner(Node):
        def __init__(self):
            super().__init__('coverage_cleaner')
            p = self.declare_parameter
            p('robot', 'car_chassis')     # 车型：car_chassis（长方形麦轮车）/ vacuum（圆形差速扫地机）
            p('map_topic', '/map')
            p('map_frame', 'map')
            p('robot_frame', 'base_footprint')
            p('freeze_map_to_odom', False)  # 仅真值里程计仿真入口启用
            p('dock_x', 0.0)              # 充电座 = 出生点
            p('dock_y', 0.0)
            p('wait_for_exploration', True)
            p('explore_idle_time', 180.0)  # 兜底：没有在飞 goal 且地图不涨这么久（仿真秒）= 建图结束
            p('explore_start_timeout', 240.0)  # 这么久一个 goal 都没见到，就直接用现有地图开始
            p('lane_overlap', 0.04)       # 相邻车道重叠（米）；车道间距 = 车宽 − 重叠
            p('plan_margin', 0.05)        # 车身与障碍格之间至少留的距离（米），要大于地图误差 + 跟线误差
            p('stroke_axis', 'auto')      # auto / x / y
            p('room_planning', True)
            p('touchup_min_area', 0.2)    # 漏扫块至少这么大（m²）才专门绕回去补
            p('clean_speed', 0.30)        # 清扫速度（米/秒），家用扫地机常见 0.25~0.3
            p('transit_speed', 0.35)
            p('accel', 0.5)
            p('decel', 0.3)
            p('k_cross', 2.0)
            p('k_yaw', 2.0)
            p('max_wz', 0.5)              # 长方形车的角速度上限
            p('max_wz_diff', 1.0)         # 圆车的角速度上限（原地转向和跟线）
            p('k_stanley', 1.5)           # 圆车跟线：横向误差增益
            p('max_steer', 0.25)          # 圆车跟线：横向纠偏最多让车头偏离线段方向这么多（rad）
            p('goal_tol', 0.01)           # 到点判定（米）；也是拐角处最多切掉的距离
            p('stuck_time', 6.0)
            p('return_to_dock_first', True)   # 建图结束先回充电座，清扫从充电座出发（与对照组同起点）
            p('control_rate', 20.0)
            p('blocked_timeout', 10.0)    # 扫地机等待障碍离开的最长秒数
            p('dynamic_avoidance', True)
            p('detour_touchup', True)
            g = lambda n: self.get_parameter(n).value  # noqa: E731
            self.robot = str(g('robot'))
            if self.robot not in ROBOT_BODIES:
                raise RuntimeError(f'robot 只能是 {"/".join(ROBOT_BODIES)}，收到 {self.robot}')
            self.body = ROBOT_BODIES[self.robot]
            self.holonomic = self.body['holonomic']
            self.map_frame = g('map_frame')
            self.robot_frame = g('robot_frame')
            self.freeze_map_to_odom = (bool(g('freeze_map_to_odom')) and self.robot == 'vacuum'
                                       and self.map_frame == 'map')
            self.map_from_odom = None
            self.plan_tf_wait = None
            self.dock = (float(g('dock_x')), float(g('dock_y')))
            self.wait_explore = bool(g('wait_for_exploration'))
            self.idle_time = float(g('explore_idle_time'))
            self.start_timeout = float(g('explore_start_timeout'))
            self.spacing = 2 * body_half_width(self.body) - float(g('lane_overlap'))
            self.margin = float(g('plan_margin'))
            self.axis = str(g('stroke_axis'))
            self.room_planning = self.robot == 'vacuum' and bool(g('room_planning'))
            self.touchup_area = float(g('touchup_min_area'))
            self.clean_speed = float(g('clean_speed'))
            self.transit_speed = float(g('transit_speed'))
            self.accel = float(g('accel'))
            self.decel = float(g('decel'))
            self.k_cross = float(g('k_cross'))
            self.k_yaw = float(g('k_yaw'))
            self.max_wz = float(g('max_wz'))
            self.max_wz_diff = float(g('max_wz_diff'))
            self.k_stanley = float(g('k_stanley'))
            self.max_steer = float(g('max_steer'))
            self.goal_tol = float(g('goal_tol'))
            self.stuck_time = float(g('stuck_time'))
            self.dock_first = bool(g('return_to_dock_first'))
            self.dt = 1.0 / float(g('control_rate'))
            self.dynamic = self.robot == 'vacuum' and bool(g('dynamic_avoidance'))
            self.detour_touchup = self.dynamic and bool(g('detour_touchup'))
            self.footprint = None
            self.deferred_lane = None
            self.last_blocked_position = None
            self.blocked_targets = 0
            self.blocked_timeout = float(g('blocked_timeout'))
            if not math.isfinite(self.blocked_timeout) or self.blocked_timeout < .5:
                raise ValueError('blocked_timeout 必须是大于等于 0.5 秒的有限数值')
            self.live = self.pending_scan = self.sensor_lost_at = None
            if self.dynamic:
                self.create_subscription(LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data)
                self.event_pub = self.create_publisher(String, '/cleaning_obstacle_event', 10)

            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
            self.state_pub = self.create_publisher(String, '/cleaning_state', latched)
            self.plan_map_pub = self.create_publisher(OccupancyGrid, '/coverage_planning_map', latched)
            self.plan_pub = self.create_publisher(Path, '/coverage_plan', latched)
            self.detour_pub = self.create_publisher(Path, '/coverage_detour', latched)
            self.showing_detour = False
            self.stop_pub = self.create_publisher(Empty, '/exploration_stop', 10)
            self.create_subscription(OccupancyGrid, g('map_topic'), self._map_cb, latched)
            self.create_subscription(GoalStatusArray, '/navigate_to_pose/_action/status',
                                     self._status_cb, 10)
            self.create_subscription(String, '/exploration_done', self._done_cb, latched)
            self.explore_done = None
            self.map = None
            self.map_free = 0
            self.goal_seen = False
            self.goal_active = False
            self.t_last_active = None
            self.t_last_growth = None
            self.t_start = None
            self.phase = 'wait_explore' if self.wait_explore else 'plan'
            self.t_phase = None
            self.queue = []        # 待执行动作 [{'type': 'move'/'rotate', ...}]
            self.act = None
            self.info = {'dynamic_avoidance': self.dynamic, 'obstacle_stops': 0,
                         'dynamic_replans': 0, 'detour_touchup': self.detour_touchup,
                         'detour_touchups': 0, 'detour_touchups_completed': 0}
            self.stuck_events = 0
            self.skipped = 0
            self._v_along = 0.0
            self._prog_pose = None
            self._prog_time = None
            self._last_log = 0.0
            # 控制用稳态时钟（/clock 只有 10 Hz，仿真时钟定时器跑不到 20 Hz）
            self.create_timer(self.dt, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
            self.get_logger().info(
                f'覆盖清扫节点启动：车型 {self.robot}（{"全向" if self.holonomic else "差速"}），'
                f'车道间距 {self.spacing:.2f} m，余量 {self.margin:.2f} m，清扫速度 {self.clean_speed:.2f} m/s')

        # ---- 回调 ----
        def _now(self):
            return self.get_clock().now().nanoseconds / 1e9

        def _map_cb(self, msg):
            self.map = msg
            free = int((np.asarray(msg.data, dtype=np.int8) == 0).sum())
            if free > self.map_free + 100:
                self.map_free = free
                self.t_last_growth = self._now()

        def _done_cb(self, msg):
            if self.explore_done is None:
                self.explore_done = msg.data or '探索完成'
                self.get_logger().info(f'frontier_explorer 报告探索完成：{self.explore_done}')

        def _status_cb(self, msg):
            # 状态列表里会留着已结束 goal 的记录；只要有一个还在 ACCEPTED/EXECUTING/CANCELING 就算在飞
            active = any(s.status in (1, 2, 3) for s in msg.status_list)
            if active:
                self.goal_seen = True
                self.t_last_active = self._now()
            elif self.goal_active:
                self.t_last_active = self._now()   # 刚结束：从这一刻开始算空闲
            self.goal_active = active

        def _publish_state(self, state, **extra):
            self.info.update(extra)
            d = {'state': state, 'strategy': 'boustrophedon', 'robot': self.robot,
                 'time': self._now()}
            d.update(self.info)
            self.state_pub.publish(String(data=json.dumps(d, ensure_ascii=False)))
            self.get_logger().info(f'清扫状态 -> {state}')

        @staticmethod
        def _planar(t):
            q = t.transform.rotation
            yaw = math.atan2(2.0 * (q.w*q.z + q.x*q.y), 1.0 - 2.0 * (q.y*q.y + q.z*q.z))
            return t.transform.translation.x, t.transform.translation.y, yaw

        def _tracking_pose(self, frame, stamp):
            # 仿真真值 odom 无漂移。与路线一起固定地图坐标关系，车体和雷达仍各取实时 TF。
            target = 'odom' if self.map_from_odom is not None else self.map_frame
            tf = self.tf_buffer.lookup_transform(target, frame, stamp)
            x, y, yaw = self._planar(tf)
            if self.map_from_odom is None:
                return x, y, yaw
            if stamp.nanoseconds == 0:
                age = self._now() - Time.from_msg(tf.header.stamp).nanoseconds / 1e9
                if not -.2 <= age <= .5:
                    raise TransformException(f'里程计位姿时间差 {age:.3f} s')
            dx, dy, theta = self.map_from_odom
            c, s = math.cos(theta), math.sin(theta)
            return dx + c*x - s*y, dy + s*x + c*y, _wrap(theta + yaw)

        def _pose(self):
            try:
                return self._tracking_pose(self.robot_frame, Time())
            except TransformException as error:
                self.get_logger().warn(f'无法读取车体位姿 {error}', throttle_duration_sec=2.)
                return None

        def _stop(self):
            self.cmd_pub.publish(Twist())
            self._v_along = 0.0

        # ---- 地图/坐标 ----
        def _grid(self):
            m = self.map
            data = np.asarray(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
            return data, m.info.resolution, m.info.origin.position.x, m.info.origin.position.y

        def _cell(self, x, y):
            res, ox, oy = self.res, self.ox, self.oy
            return (int(math.floor((y - oy) / res)), int(math.floor((x - ox) / res)))

        def _xy(self, c):
            return (self.ox + (c[1] + 0.5) * self.res, self.oy + (c[0] + 0.5) * self.res)

        # ---- 主循环 ----
        def _tick(self):
            now = self._now()
            if self.t_start is None:
                if now <= 0.0:
                    return
                self.t_start = now
            if self.phase == 'wait_explore':
                self._wait_explore(now)
            elif self.phase == 'stopping':
                if not self.goal_active and now - self.t_phase > 3.0:
                    self.phase = 'plan'
            elif self.phase == 'plan':
                self._plan_all()
            elif self.phase in ('run', 'clean', 'return'):
                self._execute(now)

        def _wait_explore(self, now):
            if self.map is None:
                return
            idle_since = max(self.t_last_active or self.t_start, self.t_last_growth or self.t_start)
            if self.explore_done is not None:
                reason = f'frontier_explorer 报告：{self.explore_done}'
            elif self.goal_seen and not self.goal_active and now - idle_since > self.idle_time:
                reason = f'没收到探索完成报告，但 {self.idle_time:.0f}s 没有导航目标、地图不再变大'
            elif not self.goal_seen and now - self.t_start > self.start_timeout:
                reason = f'{self.start_timeout:.0f}s 内没有探索目标，直接用现有地图'
            else:
                return
            self.get_logger().info(f'判定建图结束（{reason}），通知 frontier_explorer 停止派车')
            self.info['explore_end_sim_time'] = round(now, 1)
            self.info['explore_end_reason'] = reason
            for _ in range(3):
                self.stop_pub.publish(Empty())
            self.phase = 'stopping'
            self.t_phase = now

        def _plan_all(self):
            if self.map is None:
                return
            if self.freeze_map_to_odom:
                # 同一时间戳下锁定地图和位姿关系。等待期间不使用旧变换代替缺失数据。
                try:
                    stamp = Time.from_msg(self.map.header.stamp)
                    if not stamp.nanoseconds:
                        raise TransformException('地图缺少时间戳')
                    tf = self.tf_buffer.lookup_transform(self.map_frame, 'odom', stamp)
                    self.map_from_odom = self._planar(tf)
                    pose = self._tracking_pose(self.robot_frame, Time())
                except TransformException as error:
                    self.map_from_odom = None
                    self._stop()
                    if self.plan_tf_wait is None:
                        self.plan_tf_wait = self._now()
                    self.get_logger().warn(f'等待规划坐标变换 {error}', throttle_duration_sec=2.)
                    if self._now() - self.plan_tf_wait >= self.blocked_timeout:
                        self._failure('pose_unavailable')
                    return
                self.info['map_from_odom'] = list(self.map_from_odom)
                self.get_logger().info(f'规划图固定到仿真里程计 {self.map_from_odom}')
            else:
                pose = self._pose()
                if pose is None:
                    return
            data, self.res, self.ox, self.oy = self._grid()
            dock_cell = self._cell(*self.dock)
            plan = plan_coverage(data, self.res, dock_cell, self.spacing, self.margin,
                                 axis=self.axis, speed=self.clean_speed,
                                 touchup_area=self.touchup_area, body=self.body,
                                 room_planning=self.room_planning)
            if plan is None:
                self.get_logger().error('规划失败：充电座附近没有车身放得下的位置')
                self._failure('plan_failed', pose)
                return
            self.plan = plan
            self.info['corner_grid'] = plan['corner_grid']
            self.ox, self.oy = planning_origin(self.ox, self.oy, plan['res'], plan['corner_grid'])
            if self.dynamic:
                self.live = LiveObstacles(plan, (self.ox, self.oy), self.margin)
            self.res = plan['res']
            # 长方形车整个清扫保持车道方向的朝向；圆车每段朝向线段方向（heading=None 表示"朝前开"）
            self.heading = plan['heading'] if self.holonomic else None
            self.get_logger().info(
                f'规划完成：车道沿 {plan["axis"]}，{len(plan["cells"])} 个单元，补扫目标点 {plan["touchup_points"]} 个，'
                f'路线 {plan["length"]:.1f} m、拐点 {plan["vertices"]} 个，预计 {plan["est_time"] / 60:.1f} 分钟；'
                f'按地图估算可覆盖 {100.0 * plan["predicted_cells"] / max(1, plan["coverable_cells"]):.1f}%')
            self.info.update({'stroke_axis': plan['axis'], 'bcd_cells': len(plan['cells']),
                              'touchup_points': plan['touchup_points'],
                              'planned_length_m': round(plan['length'], 2),
                              'planned_vertices': plan['vertices'],
                              'planned_est_time_s': round(plan['est_time'], 1),
                              'map_predicted_cover_pct': round(
                                  100.0 * plan['predicted_cells'] / max(1, plan['coverable_cells']), 2),
                              'lane_spacing_m': round(self.spacing, 3),
                              'plan_margin_m': self.margin, 'clean_speed': self.clean_speed})
            if self.body['shape'] == 'circle':
                before_edges = plan.get('before_edges', plan['predicted_cells'])
                self.info.update({
                    'touchup_strips': plan['touchup_strips'],
                    'touchup_min_area_m2': self.touchup_area,
                    'predicted_main_cover_pct': round(
                        100 * plan['predicted_main_cells'] / max(1, plan['coverable_cells']), 2),
                    'room_planning': self.room_planning,
                    'edge_waypoints': plan.get('edge_waypoints', 0),
                    'edge_gain_m2': round((plan['predicted_cells'] - before_edges)
                                          * self.res ** 2, 3),
                    'touchup_gain_m2': round((before_edges - plan['predicted_main_cells'])
                                             * self.res ** 2, 3),
                })
            # 单线程回调，self.map 仍是本次规划用图。回到充电座后 /map 可能已经改变。
            self.plan_map_pub.publish(self.map)
            self._publish_plan(plan)

            q = []
            # 1) 长方形车先对准朝向：车心离障碍够远（车角扫过的圆不碰东西）就原地转；否则先保持
            #    当前朝向平移到最近的可转身位置。圆车不需要（每段开头自己转向）。
            obst = plan['obst']
            dist = cv2.distanceTransform((~obst).astype(np.uint8), cv2.DIST_L2, 5) * self.res
            r_turn = body_turn_radius(self.body) + self.margin + self.res
            here = self._cell(pose[0], pose[1])
            if self.holonomic and abs(_wrap(self.heading - pose[2])) > 0.05:
                if not (0 <= here[0] < dist.shape[0] and 0 <= here[1] < dist.shape[1]
                        and dist[here] >= r_turn):
                    kern, K = body_kernel(self.res, pose[2], self.body, self.margin)
                    Fc = cspace_free(obst, kern, K)
                    sc = nearest_free(Fc, here)
                    ok = None
                    if sc is not None:
                        gc = GridGraph(Fc)
                        d, pr = gc.dijkstra(sc)
                        cand = np.argwhere((dist >= r_turn + 0.05) & Fc)
                        if len(cand):
                            ks = gc.idx[cand[:, 0], cand[:, 1]]
                            dd = d[ks]
                            k = int(np.argmin(dd))
                            if math.isfinite(dd[k]):
                                ok = gc.path(pr, tuple(cand[k]))
                    if ok:
                        q.append({'type': 'move', 'kind': 'align',
                                  'pts': [self._xy(c) for c in simplify(Fc, ok)],
                                  'heading': pose[2], 'speed': 0.2})
                q.append({'type': 'rotate', 'heading': self.heading})
            # 2) 回充电座（不计入清扫）
            if self.dock_first:
                q.append({'type': 'transit_to', 'target': self.dock, 'kind': 'to_dock'})
            q.append({'type': 'mark', 'state': 'cleaning'})
            for kind, pts in plan['actions']:
                q.append({'type': 'move', 'kind': kind, 'pts': [self._xy(c) for c in pts],
                          'heading': self.heading,
                          'speed': self.transit_speed if kind == 'transit' else self.clean_speed})
            q.append({'type': 'mark', 'state': 'returning'})
            q.append({'type': 'transit_to', 'target': self.dock, 'kind': 'return'})
            q.append({'type': 'mark', 'state': 'done'})
            self.queue = q
            self.act = None
            self.phase = 'run'

        def _publish_plan(self, plan):
            pts = (self._xy(c) for _, cells in plan['actions'] for c in cells)
            self._publish_path(self.plan_pub, pts, plan['heading'])

        def _publish_path(self, publisher, coordinates, heading=0.):
            path = Path()
            path.header.frame_id = self.map_frame
            path.header.stamp = self.get_clock().now().to_msg()
            for x, y in coordinates:
                ps = PoseStamped()
                ps.header = path.header
                ps.pose.position.x, ps.pose.position.y = x, y
                ps.pose.orientation.z = math.sin(heading / 2)
                ps.pose.orientation.w = math.cos(heading / 2)
                path.poses.append(ps)
            publisher.publish(path)

        def _clear_detour(self):
            if self.showing_detour:
                self._publish_path(self.detour_pub, [])
                self.showing_detour = False

        def _scan_cb(self, scan):
            if self.live is not None:
                self.pending_scan = scan

        def _update_scan(self, now):
            scan = self.pending_scan
            if scan is not None:
                stamp = Time.from_msg(scan.header.stamp)
                try:
                    sensor = self._tracking_pose(scan.header.frame_id, stamp)
                except TransformException:
                    pass  # 下一次控制周期再尝试，绝不拿当前车头方向投影旧扫描
                else:
                    self.pending_scan = None
                    self.live.observe(stamp.nanoseconds / 1e9, sensor, scan)
            return -.2 <= now - self.live.stamp <= .5

        def _failure(self, reason, pose=None):
            self._stop()
            self.phase = 'failed'
            self._clear_detour()
            self.queue.clear()
            self.act = None
            self.get_logger().error(f'任务失败，已停车，原因 {reason}')
            extra = {'failure_reason': reason, 'skipped_segments': self.skipped,
                     'stuck_events_executor': self.stuck_events}
            if pose is not None:
                extra['final_dock_dist_map_m'] = round(math.dist(pose[:2], self.dock), 3)
            self._publish_state('failed', **extra)

        def _obstacle_event(self, action, status, **extra):
            event = {'time': round(self._now(), 2), 'kind': action['kind'], 'status': status}
            event.update(extra)
            self.event_pub.publish(String(data=json.dumps(event)))
            self.get_logger().info(f'动态避障 {event}')

        def _recover_lane(self, a, pose, now, goal):
            """回到原目标时，检查绕开部分是否值得折返。每个目标至多一次，最长单程 2.5 m。"""
            if 'repair_area' in a:
                area = a.pop('repair_area')
                gain = float(np.count_nonzero(area & self.footprint.swept)) * self.res**2
                self.info['detour_touchups_completed'] += 1
                self._obstacle_event(a, 'touchup_done', recovered_m2=round(gain, 4))
            start = a.pop('detour_start', None)
            if start is None:
                return False
            first, end = self._cell(*start), self._cell(*goal)
            missing = self.footprint.missed(first, end)
            area = float(missing.sum()) * self.res**2
            # 约半个机身清扫圆。长距离绕行和小块跟线误差不值得专门折返。
            if area < .05 or math.dist(start, goal) > 2.5:
                self._obstacle_event(a, 'touchup_skipped', reason='gain_or_distance', missed_m2=round(area, 4))
                return False
            free, _ = self.live.free_masks(now)
            check = self.live.segment_clear
            if (not line_free(free, first, end) or (check and not check(first, end))
                    or self.live.obstructed(pose, start, 2.5)):
                self._obstacle_event(a, 'touchup_skipped', reason='blocked', missed_m2=round(area, 4))
                return False
            # 沿原车道回扫，再回到同一目标。下一车道及后续任务队列保持不变。
            a.update(via=[start], A=pose[:2], aligned=False, repair_area=missing)
            self._stop()
            self._prog_pose, self._prog_time = pose, now
            self.info['detour_touchups'] += 1
            self._publish_path(self.detour_pub, [pose[:2], start, goal])
            self._obstacle_event(a, 'touchup_start', via=start, goal=goal, missed_m2=round(area, 4))
            return True

        def _avoid(self, a, pose, target, now):
            """有障碍先停车，移动物让行，持续阻挡才重规划。绕行保留原任务和后续车道。"""
            horizon = max(.55, self._v_along**2/(2*self.decel) + .5*self._v_along + .15)
            blocked = self.live.obstructed(pose, target, horizon)
            if not blocked and not a.get('force_route'):
                if 'blocked_at' in a:
                    self._obstacle_event(a, 'cleared')
                    a.pop('blocked_at')
                    a.update(A=pose[:2], aligned=False)
                return False

            self._stop()
            self._prog_time = now
            if 'blocked_at' not in a:
                a.update(blocked_at=now, retry_at=now + .5)
                self.info['obstacle_stops'] += 1
                self._obstacle_event(a, 'waiting', position=pose[:2], target=target)
                return True
            docking = a['kind'] in ('to_dock', 'return')
            goal = self.dock if docking else a['pts'][a['k']]
            elapsed = now - a['blocked_at']
            attempts = a.get('reroutes', 0)
            if elapsed >= self.blocked_timeout or attempts >= 6:
                self._obstacle_event(a, 'unreachable', wait_s=round(elapsed, 2))
                if docking:
                    self._failure('dock_blocked', pose)
                else:
                    # 同一位置连续没有出口时，不能把全部后续车道逐个丢弃再假报完成。
                    if (self.last_blocked_position is None
                            or math.dist(self.last_blocked_position, pose[:2]) > .10):
                        self.last_blocked_position = pose[:2]
                        self.blocked_targets = 0
                    self.blocked_targets += 1
                    if self.blocked_targets >= 3:
                        self._failure('cleaning_blocked', pose)
                    else:
                        self._skip_current(pose)
                return True

            if now < a['retry_at']:
                return True
            a['retry_at'] = now + 1.
            path = self.live.route(now, self._cell(*pose[:2]), self._cell(*goal))
            if path is None:
                return True
            via = [self._xy(c) for c in path[1:-1]]
            if self.live.obstructed(pose, via[0] if via else goal, horizon):
                return True
            if repeats_blocked_approach([pose[:2], *via, goal], a.get('blocked_legs', [])):
                return True
            if a.get('force_route') and self.deferred_lane is not None:
                # 之前的清扫终点和转场起点可能重复。通道重新打开且还没驶离时，先沿原车道走完。
                deferred, self.deferred_lane = self.deferred_lane, None
                free, _ = self.live.free_masks(now)
                first = self._cell(*pose[:2])
                mid, end = self._cell(*deferred), self._cell(*goal)
                if (math.dist(deferred, goal) <= .40 and line_free(free, first, mid)
                        and line_free(free, mid, end)):
                    via = [deferred] if mid != end else []
                    self._obstacle_event(a, 'lane_resumed', goal=deferred)
            if blocked:
                a.setdefault('blocked_legs', []).append((pose[:2], target))
            if 'repair_area' in a:
                # 补扫中再次遇阻时只恢复到原目标，禁止递归补扫。
                a.pop('repair_area')
                self._obstacle_event(a, 'touchup_interrupted')
            elif (a['kind'] in ('clean', 'touchup') and self.footprint is not None
                  and not attempts and blocked and not a.get('force_route')):
                a['detour_start'] = pose[:2]
            if docking:
                # 动态回充直接重算到座的路径，旧路径中的拐点不是必须访问的目标。
                a.update(pts=[goal], k=0)
            a.pop('blocked_at')
            a.update(via=via, A=pose[:2], aligned=False, force_route=False, reroutes=attempts+1)
            self._prog_pose = pose
            self.info['dynamic_replans'] += 1
            self._publish_path(self.detour_pub, [pose[:2], *via, goal])
            self.showing_detour = True
            self._obstacle_event(a, 'replanned', via=via, goal=goal)
            return True

        def _transit_pts(self, pose, target):
            F, graph = self.plan['F'], self.plan['graph']
            a = nearest_free(F, self._cell(pose[0], pose[1]))
            b = nearest_free(F, self._cell(*target))
            if a is None or b is None:
                return None
            dist, pr = graph.dijkstra(a)
            if not math.isfinite(graph.dist_to(dist, b)):
                return None
            p = graph.path(pr, b)
            if p is None:
                return None
            pts = [self._xy(c) for c in simplify(F, p, self.plan.get('segment_clear'))]
            return pts

        def _next_action(self, pose):
            while self.queue:
                a = self.queue.pop(0)
                if a['type'] == 'mark':
                    extra = {}
                    if (a['state'] == 'cleaning' and self.dynamic and self.dock_first
                            and math.dist(pose[:2], self.dock) > .10):
                        self._failure('start_dock_not_reached', pose)
                        return None
                    if a['state'] == 'done':
                        d = math.hypot(pose[0] - self.dock[0], pose[1] - self.dock[1])
                        if d > (.10 if self.robot == 'vacuum' else .30):
                            self._failure('dock_not_reached', pose)
                            return None
                        extra = {'stuck_events_executor': self.stuck_events,
                                 'skipped_segments': self.skipped,
                                 'final_dock_dist_map_m': round(d, 3)}
                    if a['state'] == 'cleaning' and self.detour_touchup:
                        self.footprint = DetourCoverage(self.plan)
                    self._publish_state(a['state'], **extra)
                    if a['state'] == 'done':
                        self.phase = 'done'
                        self._stop()
                        return None
                    continue
                if a['type'] == 'transit_to':
                    pts = self._transit_pts(pose, a['target'])
                    if not pts:
                        self._failure('dock_route_unavailable', pose)
                        return None
                    a = {'type': 'move', 'kind': a['kind'], 'pts': pts,
                         'heading': self.heading, 'speed': self.transit_speed}
                if a['type'] == 'move':
                    a['k'] = 0
                    a['A'] = (pose[0], pose[1])
                self._prog_pose = (pose[0], pose[1], pose[2])
                self._prog_time = self._now()
                return a
            self.phase = 'done'
            self._stop()
            return None

        def _execute(self, now):
            pose = self._pose()
            if pose is None or (self.live is not None and not self._update_scan(now)):
                self._stop()
                if self.sensor_lost_at is None:
                    self.sensor_lost_at = now
                    self.get_logger().warn('等待有效位姿和雷达扫描，已停车')
                elif now - self.sensor_lost_at >= self.blocked_timeout:
                    self._failure('pose_unavailable' if pose is None else 'scan_unavailable', pose)
                return
            if self.sensor_lost_at is not None:
                self._prog_time = now
                self.sensor_lost_at = None
            if self.act is None:
                self.act = self._next_action(pose)
                if self.act is None:
                    return
            a = self.act
            if a['type'] == 'rotate':
                err = _wrap(a['heading'] - pose[2])
                if abs(err) < 0.02:
                    self._stop()
                    self.act = None
                    return
                wz = max(-self.max_wz, min(self.max_wz, self.k_yaw * err))
                if abs(wz) < 0.08:
                    wz = math.copysign(0.08, wz)
                cmd = Twist()
                cmd.angular.z = wz
                self.cmd_pub.publish(cmd)
                return
            # move：沿 A -> pts[k] 的直线走
            B = a['via'][0] if a.get('via') else a['pts'][a['k']]
            if (self.last_blocked_position is not None
                    and math.dist(self.last_blocked_position, pose[:2]) > .10):
                self.last_blocked_position = self.deferred_lane = None
            if self.footprint is not None:
                self.footprint.visit(self._cell(*pose[:2]))
            if (self.live is not None and not a.get('via') and not a.get('force_route')
                    and a['kind'] in ('clean', 'transit', 'touchup') and 'repair_area' not in a
                    and a.get('adjusted_at') != a['k']):
                inner = self.live.wall_target(pose, B)
                if inner is not None and a.get('reroutes'):
                    # 绕行结束后的原目标也可能靠墙，内收不能穿过临时障碍。
                    free, _ = self.live.free_masks(now)
                    if not line_free(free, self._cell(*pose[:2]), self._cell(*inner)):
                        inner = None
                if inner is not None:
                    self._obstacle_event(a, 'wall_adjusted', original=B, goal=inner)
                    a['pts'][a['k']] = B = inner
                    a.update(A=pose[:2], adjusted_at=a['k'], aligned=False)
                    self._stop()
                    return
            if self.live is not None and self._avoid(a, pose, B, now):
                return
            A = a['A']
            L = math.hypot(B[0] - A[0], B[1] - A[1])
            px, py = pose[0] - A[0], pose[1] - A[1]
            if L < 1e-6:
                ux, uy = 1.0, 0.0
            else:
                ux, uy = (B[0] - A[0]) / L, (B[1] - A[1]) / L
            s = px * ux + py * uy
            e = -px * uy + py * ux
            rem = L - s
            if rem < self.goal_tol or (a['heading'] is None and L < 0.02):
                a['A'] = B
                if a.get('via'):
                    a['via'].pop(0)
                else:
                    if self._recover_lane(a, pose, now, B):
                        return
                    a['k'] += 1
                    a['reroutes'] = 0
                    a.pop('blocked_legs', None)
                    self._clear_detour()
                a['aligned'] = False
                if a['k'] >= len(a['pts']):
                    self.act = None
                    self._stop()
                return
            if a['heading'] is None:
                self._drive_diff(a, pose, now, ux, uy, e, rem)
                return
            v_lim = a['speed']
            herr = _wrap(a['heading'] - pose[2])
            if abs(herr) > 0.15:          # 朝向偏太多先别平移（贴墙时车角会蹭墙）
                v_lim = 0.0
            # 到点减速用比加速更小的减速度：位姿经 TF 有几十毫秒延迟、插件跟速度也有约 0.08 s 滞后，
            # 按 0.5 m/s² 刹车实测车道末端平均冲过 2.5 cm、最多 5.8 cm（12-11 第一次实跑，车头离墙
            # 只剩 1~3 mm）。0.3 m/s² 时到点速度低，冲过量在 1 cm 左右。
            v_target = min(v_lim, math.sqrt(2.0 * self.decel * max(rem - 0.005, 0.0)))
            v = min(v_target, self._v_along + self.accel * self.dt)
            v = max(v, min(0.02, v_target)) if v_lim > 0 else 0.0
            self._v_along = v
            vc = max(-0.2, min(0.2, -self.k_cross * e))
            vxw = v * ux - vc * uy
            vyw = v * uy + vc * ux
            c, sn = math.cos(pose[2]), math.sin(pose[2])
            cmd = Twist()
            cmd.linear.x = c * vxw + sn * vyw
            cmd.linear.y = -sn * vxw + c * vyw
            cmd.angular.z = max(-self.max_wz, min(self.max_wz, self.k_yaw * herr))
            self.cmd_pub.publish(cmd)
            # 卡住检测
            moved = math.hypot(pose[0] - self._prog_pose[0], pose[1] - self._prog_pose[1])
            if moved > 0.03 or abs(_wrap(pose[2] - self._prog_pose[2])) > 0.05:
                self._prog_pose = pose
                self._prog_time = now
            elif v_lim > 0 and now - self._prog_time > self.stuck_time:
                self.stuck_events += 1
                self.get_logger().warn(
                    f'{self.stuck_time:.0f}s 没挪动（{a["kind"]} 段第 {a["k"]} 点），放弃这一段，'
                    f'从当前位置转场去下一段')
                self._skip_current(pose)
            if now - self._last_log > 30.0:
                self._last_log = now
                left = sum(1 for q in self.queue if q['type'] == 'move')
                self.get_logger().info(f'执行中：{a["kind"]} 段，剩余 {left} 段')

        def _drive_diff(self, a, pose, now, ux, uy, e, rem):
            """圆形差速车跟一段直线：先原地转到线段方向，再向前开（Stanley 修正横向误差）。"""
            seg_yaw = math.atan2(uy, ux)
            herr = _wrap(seg_yaw - pose[2])
            cmd = Twist()
            if not a.get('aligned', False):
                if abs(herr) < 0.03:
                    a['aligned'] = True
                    self._v_along = 0.0
                else:
                    wz = max(-self.max_wz_diff, min(self.max_wz_diff, self.k_yaw * herr))
                    if abs(wz) < 0.15:
                        wz = math.copysign(0.15, wz)
                    cmd.angular.z = wz
                    self.cmd_pub.publish(cmd)
                    self._check_stuck(a, pose, now, True)
                    return
            if abs(herr) > self.max_steer + 0.1:
                # 偏得太多（被碰歪了）：停下，原地转回线段方向再走。不能只把速度置零、继续按
                # 下面的纠偏公式转：12-11 第一次实跑，纠偏角正好抵消航向误差，车停在内墙 A 边上、
                # 指令全为零，17 分钟没动。
                a['aligned'] = False
                self._v_along = 0.0
                self._stop()
                self._check_stuck(a, pose, now, True)
                return
            v_target = min(a['speed'], math.sqrt(2.0 * self.decel * max(rem - 0.005, 0.0)))
            v = min(v_target, self._v_along + self.accel * self.dt)
            v = max(v, min(0.02, v_target))
            self._v_along = v
            steer = math.atan2(-self.k_stanley * e, max(v, 0.05))
            steer = max(-self.max_steer, min(self.max_steer, steer))
            want = seg_yaw + steer
            wz = max(-self.max_wz_diff, min(self.max_wz_diff, self.k_yaw * _wrap(want - pose[2])))
            cmd.linear.x = v
            cmd.angular.z = wz
            self.cmd_pub.publish(cmd)
            self._check_stuck(a, pose, now, True)

        def _check_stuck(self, a, pose, now, commanding):
            moved = math.hypot(pose[0] - self._prog_pose[0], pose[1] - self._prog_pose[1])
            if moved > 0.03 or abs(_wrap(pose[2] - self._prog_pose[2])) > 0.05:
                self._prog_pose = pose
                self._prog_time = now
            elif commanding and now - self._prog_time > self.stuck_time:
                self.stuck_events += 1
                if self.live is not None:
                    self._stop()
                    a['force_route'] = True
                    self._prog_time = now
                else:
                    self._skip_current(pose)
            if now - self._last_log > 30.0:
                self._last_log = now
                left = sum(1 for q in self.queue if q['type'] == 'move')
                self.get_logger().info(f'执行中：{a["kind"]} 段，剩余 {left} 段')

        def _skip_current(self, pose):
            """卡住时只放弃当前这一个目标点：从当前位置转场到同一动作的下一个点，接着走剩下的点。
            原来是把整个动作（一个单元的全部车道）丢掉——12-11 扫地机第 4 次实跑卡了 9 次，
            覆盖率因此从约 90% 掉到 42%。当前动作没有剩下的点时，才转场去下一个动作。"""
            self.skipped += 1
            self._clear_detour()
            self._stop()
            a, self.act = self.act, None
            if (self.detour_touchup and a and a.get('kind') in ('clean', 'touchup')
                    and 'blocked_at' in a and not a.get('force_route')):
                self.deferred_lane = a['pts'][a['k']]
            if a is not None and a.get('type') == 'move' and a['k'] + 1 < len(a['pts']):
                rest = {'type': 'move', 'kind': a['kind'], 'pts': a['pts'][a['k'] + 1:],
                        'heading': a['heading'], 'speed': a['speed']}
                self.queue.insert(0, rest)
            if self.live is not None:
                # 临时障碍可能封住了原有转场路径，接续前必须验证新路径。
                if self.queue and self.queue[0]['type'] == 'move':
                    self.queue[0]['force_route'] = True
                return
            # 下一段 move 的起点：先转场过去
            for q in self.queue:
                if q['type'] == 'move':
                    pts = self._transit_pts(pose, q['pts'][0])
                    if pts:
                        self.queue.insert(0, {'type': 'move', 'kind': 'transit', 'pts': pts,
                                              'heading': self.heading,
                                              'speed': self.transit_speed})
                    break

    return CoverageCleaner


def main():
    import rclpy
    from geometry_msgs.msg import Twist
    rclpy.init()
    CoverageCleaner = cleaner_class()
    node = CoverageCleaner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.cmd_pub.publish(Twist())
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
