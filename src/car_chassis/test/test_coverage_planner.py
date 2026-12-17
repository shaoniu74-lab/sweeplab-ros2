"""离线回归，不启动 ROS。运行 python3 -m pytest src/car_chassis/test。"""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import coverage_cleaner as cc

VACUUM = cc.ROBOT_BODIES['vacuum']
RES = 0.025


def stripe_plan(width=65, length=100):
    # 两条平行车道之间、墙边的漏扫可控。起始点到结束点连续。
    free = np.zeros((length, width), dtype=bool)
    free[10:-10, 10:-10] = True
    pts = [(10, 10), (length-11, 10), (length-11, width-11), (10, width-11)]
    return dict(F=free, graph=cc.GridGraph(free), heading=0., body=VACUUM, start=pts[0],
                actions=[('clean', pts)])


def check_path(plan):
    last = plan['start']
    for _, pts in plan['actions']:
        assert pts[0] == last
        for a, b in zip(pts, pts[1:]):
            assert cc.line_free(plan['F'], a, b)
            if 'segment_clear' in plan:
                assert plan['segment_clear'](a, b)
        last = pts[-1]


def test_default_threshold_is_for_connected_area():
    plan = stripe_plan(width=47)
    disk, _ = cc.body_kernel(RES, 0, VACUUM, 0, touch=False)
    assert disk.sum() * RES ** 2 < 0.2
    cc.add_touchups(plan, np.zeros_like(plan['F']), RES)
    assert plan['touchup_strips'] == 1
    assert plan['touchup_points'] == 2
    assert (plan['predicted_cells'] - plan['predicted_main_cells']) * RES ** 2 > 0.4
    check_path(plan)


def test_separate_small_gaps_do_not_trigger():
    plan = stripe_plan(width=65, length=50)
    plan['actions'][0][1].extend([(10, 32), (39, 32)])
    cc.add_touchups(plan, np.zeros_like(plan['F']), RES)
    assert (plan['coverable_cells'] - plan['predicted_main_cells']) * RES ** 2 > 0.2
    assert plan['touchup_points'] == 0
    assert plan['predicted_cells'] == plan['predicted_main_cells']


@pytest.mark.parametrize('limit', [0, 1, 2, 6])
def test_touchup_budget_and_continuity(limit):
    plan = stripe_plan()
    cc.add_touchups(plan, np.zeros_like(plan['F']), RES, max_points=limit)
    assert plan['touchup_points'] <= limit
    assert plan['predicted_cells'] >= plan['predicted_main_cells']
    if limit >= 2:
        assert plan['touchup_strips'] >= 1
    check_path(plan)


@pytest.mark.parametrize('axis', ['x', 'y', 'auto'])
def test_obstacles_and_unreachable_room(axis):
    data = np.zeros((68, 80), dtype=np.int8)
    data[:, 60:64] = 100
    data[:35, 29:32] = 100
    data[45:51, 38:45] = -1
    plan = cc.plan_coverage(data, 0.05, (18, 15), 0.31, 0.05,
                            axis=axis, body=VACUUM, touchup_area=0.03)
    assert plan['axis'] == axis or axis == 'auto'
    assert not plan['F'][:, 120:].any()
    assert plan['predicted_main_cells'] <= plan['predicted_cells'] <= plan['coverable_cells']
    check_path(plan)


def test_no_free_space():
    data = np.full((30, 30), 100, dtype=np.int8)
    assert cc.plan_coverage(data, 0.05, (15, 15), 0.31, 0.05, body=VACUUM) is None


def test_rectangle_keeps_time_only_selection():
    data = np.zeros((60, 45), dtype=np.int8)
    plan = cc.plan_coverage(data, 0.05, (20, 20), 0.40, 0.05)
    assert plan['score'] == plan['est_time']
    assert plan['body'] == cc.ROBOT_BODIES['car_chassis']
    check_path(plan)


@pytest.mark.parametrize('transpose', [False, True])
def test_strip_stays_on_one_side_of_wall(transpose):
    free = np.ones((100, 25), dtype=bool)
    free[30:38, :] = False
    missed = np.zeros_like(free)
    missed[10:92, 12:14] = True
    if transpose:
        free, missed = free.T, missed.T
    disk, _ = cc.body_kernel(RES, 0, VACUUM, 0, touch=False)
    a, b = cc._best_strip(missed, free, disk)
    assert cc.line_free(free, a, b)
    dim = 1 if transpose else 0
    assert min(a[dim], b[dim]) >= 38
    assert abs(a[dim] - b[dim]) > 40


def test_axis_selection_balances_coverage_and_time(monkeypatch):
    # x 快 5%，但漏扫多 2 个百分点。补扫后覆盖相当时才应选 x。
    counts = {'x': 970, 'y': 990}

    def candidate(_obst, _res, axis, *_args, **_kwargs):
        return dict(axis=axis, body=VACUUM, coverable_cells=1000,
                    predicted_cells=counts[axis],
                    actions=[('clean', [(0, 0), (0, 95 if axis == 'x' else 100)])])

    monkeypatch.setattr(cc, 'plan_axis', candidate)
    args = (np.zeros((4, 4), dtype=np.int8), 0.05, (1, 1), 0.31, 0.05)
    assert cc.plan_coverage(*args, body=VACUUM)['axis'] == 'y'
    assert cc.plan_coverage(*args, body=VACUUM, axis='x')['axis'] == 'x'
    counts['x'] = counts['y']
    assert cc.plan_coverage(*args, body=VACUUM)['axis'] == 'x'


def test_room_labels_follow_door_and_not_wall():
    free = np.zeros((58, 115), bool)
    free[3:55, 4:48] = True
    free[3:55, 66:110] = True
    free[24:34, 48:66] = True
    regions = cc.room_regions(cc.GridGraph(free), RES)
    assert regions[26, 20] != regions[26, 90]
    assert regions[26, 48] == regions[26, 20]
    assert regions[28, 65] == regions[26, 90]
    assert np.all(regions[free] > 0) and not regions[~free].any()


def test_narrow_room_has_no_spurious_core():
    graph = cc.GridGraph(np.pad(np.ones((10, 40), bool), 3))
    assert not cc.room_regions(graph, RES).any()


def test_refinement_shortens_crossed_tour_without_dropping_cells():
    # 四个角上各一个单元，四种进出方向等价。起初两次斜穿矩形。
    pts = np.repeat([[0., 0.], [4., 4.], [4., 0.], [0., 4.]], 4, axis=0)
    pts = np.vstack((pts, [0., 0.]))
    costs = np.linalg.norm(pts[:, None] - pts, axis=2)
    seq = cc.refine_order([0, 4, 8, 12], costs, np.arange(16) ^ 3)
    assert sorted(i//4 for i in seq) == list(range(4))
    assert costs[[-1]+seq, seq+[-1]].sum() == pytest.approx(16.)


def test_edge_pass_reaches_missing_wall_without_crossing_it():
    plan = stripe_plan(width=48, length=78)
    # 右边界少扫 15 厘米，原路线中间可以向边界挪。
    plan['actions'] = [('clean', [(10, 10), (67, 10), (67, 31), (10, 31)])]
    shape = plan['F'].shape
    before = cc.predicted_cover(plan, shape, RES)
    cc.polish_route(plan, RES)
    after = cc.predicted_cover(plan, shape, RES)
    check_path(plan)
    assert plan['edge_waypoints'] > 0
    assert after.sum() > before.sum()
    assert after.sum() == plan['predicted_cells']


@pytest.mark.parametrize('axis', ['x', 'y'])
@pytest.mark.parametrize('rooms', [True, False])
def test_inherited_lane_inside_split_cell(axis, rooms):
    # 扫描到列 16 时一分为二。左单元末车道可能距分叉超过一个车道间距。
    data = np.zeros((90, 64), dtype=np.int8)
    data[36:52, 25:] = 100
    data[4:9, :25] = 100
    data[66:80, 33:40] = 100
    plan = cc.plan_coverage(data if axis == 'y' else data.T, .05, (17, 17),
                            .31, .05, axis=axis, body=VACUUM, room_planning=rooms)
    check_path(plan)
    assert all(plan['F'][p] for _, pts in plan['actions'] for p in pts)
    assert plan['predicted_cells'] == cc.predicted_cover(plan, plan['F'].shape, plan['res']).sum()
    if rooms:
        assert plan['predicted_cells'] >= plan['before_edges']
    else:
        assert 'edge_waypoints' not in plan


@pytest.mark.parametrize('value', [100, -1])
def test_exact_passage_width_preserves_margin(value):
    # 35 cm 车身，两侧各 5 cm。45 cm 宽只容许一条中心线，窄一格就封闭。
    data = np.full((30, 20), value, np.int8)
    data[:, 5:14] = 0
    blocked = cc.corner_mask(cc.obstacle_mask(data).repeat(2, 0).repeat(2, 1))
    free = cc.corner_free(blocked, RES, VACUUM['radius']+.05)
    assert free.shape == (61, 41)
    assert np.array_equal(np.argwhere(free), [(i, 19) for i in range(9, 52)])
    data[:, 13] = value
    blocked = cc.corner_mask(cc.obstacle_mask(data).repeat(2, 0).repeat(2, 1))
    assert not cc.corner_free(blocked, RES, VACUUM['radius']+.05).any()


def test_segment_near_corner_needs_continuous_check():
    obstacle = np.zeros((64, 64), bool)
    obstacle[:30, :30] = True
    blocked = cc.corner_mask(obstacle)
    free = cc.corner_free(blocked, RES, .225)
    a, b = (30, 39), (40, 38)
    assert cc.line_free(free, a, b)
    assert not cc.segment_clear(blocked, a, b, 9.)
    graph = cc.GridGraph(free)
    _, pred = graph.dijkstra(a)
    def clear(u, v):
        return cc.segment_clear(blocked, u, v, 9.)
    points = cc.simplify(free, graph.path(pred, b), clear)
    assert len(points) >= 3
    assert all(clear(u, v) for u, v in zip(points, points[1:]))


@pytest.mark.parametrize('transpose', [False, True])
def test_aisle_return_follows_both_sides(transpose):
    free = np.zeros((92, 40), bool)
    free[10:81, 12:21] = True
    path = [(10, 12), (30, 12), (30, 20), (50, 20), (50, 12), (80, 12), (80, 20), (10, 20)]
    if transpose:
        free = free.T
        path = [(j, i) for i, j in path]
    assert cc._aisle_return(free, path, RES) == [path[i] for i in (0, 5, 6, 7)]
    # 通道内部有分隔时不能当成同一条窄道。
    free[(16, 60) if transpose else (60, 16)] = False
    assert cc._aisle_return(free, path, RES) is None


@pytest.mark.parametrize('rooms', [False, True])
def test_planning_origin(rooms):
    grid = np.zeros((25, 32), np.int8)
    plan = cc.plan_coverage(grid, .05, (12, 16), .31, .05, body=VACUUM, room_planning=rooms)
    assert plan['corner_grid'] is rooms
    origin = np.array(cc.planning_origin(-.8, -.6, plan['res'], rooms))
    xy = origin + (np.array(plan['start'][::-1])+.5)*plan['res']
    assert xy == pytest.approx([.025, .025] if rooms else [.0375, .0375])
    check_path(plan)


def test_edge_keeps_one_cell_step_on_long_wall():
    wall = [(12, j) for j in range(5, 55)] + [(13, j) for j in range(55, 83)]
    assert cc._follow_edge(wall) == [(12, 5), (12, 54), (13, 55), (13, 82)]


def test_one_feasible_center_at_exact_margin():
    def plan(width):
        return cc.plan_coverage(np.zeros((9, width), np.int8), .05, (4, 4), .31, .05, body=VACUUM)
    result = plan(9)
    assert result['start'] == (9, 9) and result['F'].sum() == 1
    assert result['predicted_cells'] == result['coverable_cells']
    assert plan(8) is None
