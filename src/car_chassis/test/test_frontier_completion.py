"""重放探索末段的地图与动作结果，无需启动 Gazebo 或 Nav2。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from nav_msgs.msg import OccupancyGrid
from rclpy.time import Time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from frontier_explorer import FrontierExplorer, Visit


@pytest.fixture
def explorer():
    # 用模拟时钟驱动实际地图回调，避免启动 ROS 通信。
    node = FrontierExplorer.__new__(FrontierExplorer)
    node.clock_s = 200
    node.map_frame = 'map'
    node.get_clock = lambda: SimpleNamespace(now=lambda: Time(seconds=node.clock_s))
    node.get_logger = Mock()
    node._get_robot_pose = lambda: (.5, .5, 0.)
    node.nav_data_timeout = 0.
    node.min_frontier_size = .75
    node.probe_limit = 3
    node._probe_sites = []
    node._probing = False
    node.costmap = None
    node.max_goal_cost = 50
    node.max_goal_dist = 25.
    node.min_frontier_dist = 1.
    node.fail_retry_timeout = 90.
    node.fail_exclude_radius = .5
    node.strike_cap = 5
    node.useless_gain_cells = 50
    node.explore_min_gain_cells = 100
    node.explore_stall_timeout = 120.
    node.residual_confirm_time = 5.
    node.open_radius = 1.5
    node.clutter_scale = 4.
    node.potential_scale = 3.
    node.gain_scale = 1.
    node._exploration_done = node._done_published = node.goal_active = False
    node._residual_since = node._peak_free_cells = node._last_gain_time = None
    node._near_snapshot = None
    node._all_cooling_log_time = Time()
    node.goal_handle = node.goal_timer = node._viz_goal = None
    node._viz_note = ''
    node.viz_pub = Mock()
    node.done_pub = Mock()
    node.latest_map = grid()
    node.targets = node._find_frontiers(node.latest_map, node._get_robot_pose())
    node.failed_goals = [Visit(f.x, f.y, Time(seconds=190), 4, f.size) for f in node.targets]
    return node


def grid():
    # 两条未知边界，和住宅手动测试最后的两个候选一样，分别为 15、23 格。
    m = OccupancyGrid()
    m.info.width = m.info.height = 80
    m.info.resolution = .05
    data = np.zeros((80, 80), np.int8)
    data[40, 25:40] = data[60, 45:68] = -1
    m.data = data.ravel().tolist()
    return m


def test_two_low_gain_visits_finish_once_after_confirmation(explorer):
    n = explorer
    assert sorted(f.size for f in n.targets) == [15, 23]
    n._viz_goal = ((.36, .21), n.targets[0])
    n.map_cb(grid())
    n.clock_s += 4
    n.map_cb(grid())
    assert not n._exploration_done
    n.clock_s += 1
    n.map_cb(grid())
    n.map_cb(grid())
    n.done_pub.publish.assert_called_once()
    assert n._exploration_done and n._viz_goal is None
    assert len(n.viz_pub.publish.call_args.args[0].markers) == 1


@pytest.mark.parametrize('status,gain,near,early', [
    (4, 12, False, True), (4, 50, False, False), (5, 0, True, False), (6, 0, False, False),
])
def test_real_retry_is_not_a_residual(explorer, status, gain, near, early):
    n = explorer
    n._pending_frontier = n.targets[0]
    n._active_visit = n.failed_goals[0]
    n._active_visit.residual_size = 0
    n._goal_start_free, n._last_free_count = 6362-gain, 6362
    n._near_goal_arrived = near
    n._goal_result_cb(SimpleNamespace(result=lambda: SimpleNamespace(status=status)))
    n.clock_s += 6
    n.map_cb(grid())
    assert n._exploration_done is early


def test_new_room_interrupts_confirmation(explorer):
    n = explorer
    n.map_cb(grid())
    n.clock_s += 6
    m = grid()
    for x in range(20, 45):
        m.data[40*80+x] = -1
    n._select = Mock(return_value=None)
    n.map_cb(m)
    assert not n._exploration_done and n._residual_since is None
    n._select.assert_called_once()
    grown = next(f for f in n._select.call_args.args[0] if f.size == 25)
    assert n._cooling_visit(grown) is None


def test_invalid_map_does_not_count_as_no_frontiers(explorer):
    n = explorer
    n.map_cb(grid())
    m = grid()
    m.data = [-1] * len(m.data)
    n.clock_s += 6
    n.map_cb(m)
    assert not n._exploration_done and n._residual_since is None
    n.map_cb(grid())
    assert not n._exploration_done


def test_valid_closed_map_after_exploration(explorer):
    n = explorer
    m = grid()
    m.data = [0] * len(m.data)
    n.map_cb(m)
    n.clock_s += 5
    n.map_cb(m)
    assert n._exploration_done


def test_ordinary_cooldown_expires_and_retries(explorer):
    n = explorer
    visit = n.failed_goals[0]
    visit.strikes, visit.residual_size = 1, 0
    n.map_cb(grid())
    n.clock_s += 81
    n._pick_open_goal = Mock(return_value=(2., 2.))
    n._reachable = lambda x, y: True
    n.nav_client = Mock()
    n._send_goal = Mock()
    n.map_cb(grid())
    n._send_goal.assert_called_once_with(2., 2., 0., n.targets[0])
    assert not n._exploration_done


def test_map_gain_restarts_confirmation(explorer):
    n = explorer
    m = grid()
    np.frombuffer(m.data, dtype=np.int8)[:120] = 100
    n.map_cb(m)
    n.clock_s += 6
    n.map_cb(grid())
    assert not n._exploration_done
    n.clock_s += 5
    n.map_cb(grid())
    assert n._exploration_done


def pocket(depth=22, width=12):
    """墙间一段短开口，后方的未知区域深度可调。"""
    m = grid()
    data = np.frombuffer(m.data, np.int8).reshape(80, 80)
    data.fill(0)
    data[:, 45:] = 100
    data[30:30+width, 45:45+depth] = -1
    return m


@pytest.fixture
def probe(explorer):
    n = explorer
    n.failed_goals = []
    n.nav_client = Mock()
    n.create_timer = Mock()
    n.progress_check_period = 1.
    n.costmap = grid()
    # 狭窄走廊内的软膨胀代价高于普通选点的 50。
    n.costmap.data = [60] * len(n.costmap.data)
    return n


@pytest.mark.parametrize('turns', [0, 1, 2, 3])
def test_probe_sees_deep_opening_from_known_side(probe, turns):
    n = probe
    m = pocket()
    data = np.frombuffer(m.data, np.int8).reshape(80, 80)
    data[:] = np.rot90(data, turns).copy()
    x, y = ((.5, .5), (.5, 3.5), (3.5, 3.5), (3.5, .5))[turns]
    n._get_robot_pose = lambda: (x, y, 0.)
    old = data.copy()
    n.map_cb(m)
    assert n.goal_active and n._probing and n._pending_frontier.size == 12
    assert not n._probe_sites
    gx, gy = (int(a/m.info.resolution) for a in n.current_goal)
    assert n._connected_free(gx, gy)
    assert not data[gy-4:gy+5, gx-4:gx+5].any()
    assert np.array_equal(old, data)


@pytest.mark.parametrize('depth,width,cost', [(1, 12, 0), (22, 6, 0), (22, 12, 99),
                                              (22, 12, -1), (22, 12, None)])
def test_no_probe_for_wall_slit_or_invalid_cost(probe, depth, width, cost):
    n = probe
    if cost is None:
        n.costmap = None
    else:
        n.costmap.data = [cost] * len(n.costmap.data)
    n.map_cb(pocket(depth, width))
    n.clock_s += 5
    n.map_cb(pocket(depth, width))
    n.nav_client.send_goal_async.assert_not_called()
    assert n._exploration_done


def test_map_updated_during_confirmation_enables_probe(probe):
    n = probe
    n.map_cb(pocket(depth=1))
    n.clock_s += 5
    n.map_cb(pocket())
    assert n.goal_active and n._residual_since is None and not n._exploration_done


def test_rejected_probe_does_not_use_budget(probe):
    n = probe
    n.map_cb(pocket())
    handle = SimpleNamespace(accepted=False)
    n._goal_response_cb(SimpleNamespace(result=lambda: handle))
    assert not n._probe_sites and not n.failed_goals
    n.map_cb(pocket())
    assert n.nav_client.send_goal_async.call_count == 2


@pytest.mark.parametrize('status', [4, 5, 6])
def test_probe_not_repeated_and_failure_is_not_low_gain(probe, status):
    n = probe
    n.map_cb(pocket())
    n._goal_response_cb(SimpleNamespace(result=lambda: Mock(accepted=True)))
    assert len(n._probe_sites) == 1
    n._goal_result_cb(SimpleNamespace(result=lambda: SimpleNamespace(status=status)))
    assert n.failed_goals[0].residual_size == (12 if status == 4 else 0)
    assert n._cooling_visit(n._pending_frontier)
    n.clock_s += 5
    n.map_cb(pocket())
    n.nav_client.send_goal_async.assert_called_once()
    assert n._exploration_done


def test_probe_limit_and_stall_guard(probe):
    n = probe
    n.probe_limit = 1
    n._probe_sites = [(0., 1.)]
    n.map_cb(pocket())
    assert not n.goal_active
    n._probe_sites.clear()
    n.clock_s += 121
    n.map_cb(pocket())
    n.nav_client.send_goal_async.assert_not_called()
    assert n._exploration_done


def test_ordinary_goals_have_priority(probe):
    n = probe
    m = pocket()
    np.frombuffer(m.data, np.int8).reshape(80, 80)[60, 18:40] = -1
    n._pick_open_goal = Mock(return_value=(1., 2.))
    n.costmap.data = [0] * len(n.costmap.data)
    n.map_cb(m)
    assert n.goal_active and not n._probing and n._pending_frontier.size == 22


def test_disabled_probe_keeps_original_short_frontier_exit(probe):
    probe.probe_limit = 0
    probe.map_cb(pocket())
    assert probe._exploration_done
    probe.nav_client.send_goal_async.assert_not_called()


def test_probe_requires_known_footprint_even_with_low_cost(probe):
    n = probe
    m = pocket()
    # 在观测点的车身外缘放一个障碍，中心本身仍然空闲。
    np.frombuffer(m.data, np.int8).reshape(80, 80)[33, 38] = 100
    n.costmap.data = [0] * len(n.costmap.data)
    n.map_cb(m)
    assert not n.goal_active


def test_probe_respects_cooldown_and_site_limit(probe):
    n = probe
    m = pocket()
    f, = n._find_frontiers(m, n._get_robot_pose())
    n.failed_goals = [Visit(f.x, f.y, Time(seconds=190))]
    n.map_cb(m)
    assert not n.goal_active
    n.clock_s += 81
    n._probe_sites.append((f.x, f.y))
    assert n._cooling_visit(f) is None
    assert n._select_probe([f], n._get_robot_pose()) is None


def test_costmap_does_not_round_negative_index_into_map(probe):
    probe.costmap.info.origin.position.x = 2.
    assert probe._costmap_cost(1.99, .5) is None


def test_delayed_cancellation_does_not_hide_stall_reason(probe):
    n = probe
    n.map_cb(pocket())
    n._goal_response_cb(SimpleNamespace(result=lambda: Mock(accepted=True)))
    n.clock_s += 121
    assert n._check_stall_done()
    n._goal_result_cb(SimpleNamespace(result=lambda: SimpleNamespace(status=5)))
    n.map_cb(pocket())
    assert '停滞' in n.done_pub.publish.call_args.args[0].data
    n.nav_client.send_goal_async.assert_called_once()


def test_probe_along_known_path_before_distant_goal(probe):
    n = probe
    m = pocket()
    np.frombuffer(m.data, np.int8).reshape(80, 80)[65, 10:32] = -1
    n._pick_open_goal = Mock(return_value=(.55, 3.65))
    n.costmap.data = [0] * len(n.costmap.data)
    n._get_robot_pose = lambda: (1.1, 1.8, 0.)
    n.map_cb(m)
    assert n.goal_active and n._probing and n._pending_frontier.size == 12
    assert n._probe_sites == []  # 未获接受不能计入预算


@pytest.mark.parametrize('barrier', ['unknown', 'cost', 'wall'])
def test_probe_does_not_shortcut_through_barrier(probe, barrier):
    n = probe
    n.latest_map.data = [0] * 6400
    n.costmap.data = [0] * 6400
    args = ((.525, 2.025), (1.525, 2.025), (.525, .225))
    assert n._probe_nearby(*args)
    if barrier == 'cost':
        n.costmap.info.origin.position.x = .25
        data = np.frombuffer(n.costmap.data, np.int8).reshape(80, 80)
        data[:70, 15] = 99
    else:
        data = np.frombuffer(n.latest_map.data, np.int8).reshape(80, 80)
        data[:70, 20] = -1 if barrier == 'unknown' else 100
    assert not n._probe_nearby(*args)


def test_nearby_probe_needs_clear_distance_advantage(probe):
    n = probe
    n.latest_map.data = [0] * 6400
    assert not n._probe_nearby((.525,.525), (1.525,.525), (.525,1.925))
    assert n._probe_nearby((.525,.525), (1.525,.525), (.525,2.025))
    assert not n._probe_nearby((.125,.125), (3.025,3.025), (3.925,3.925))
    n.costmap.info.origin.position.x = 1.
    assert not n._probe_nearby((.525,.525), (1.525,.525), (.525,2.025))


@pytest.mark.parametrize('boundary', [-1, 100])
def test_ordinary_goal_requires_whole_known_footprint(probe, boundary):
    n = probe
    n.latest_map.data = [0]*6400
    n.costmap.data = [0]*6400
    data = np.frombuffer(n.latest_map.data, np.int8).reshape(80, 80)
    data[:, :20] = boundary
    # 第 20 列起为空地。即使中心和全局代价都是 0，车身也不能伸进第 19 列。
    assert not n._reachable(1.025, 2.025)
    assert not n._reachable(1.224, 2.025)
    assert n._reachable(1.225, 2.025)
    assert not n._reachable(3.825, 2.025)
    target = n._retreat_to_free(1.025, 2.025, n.latest_map)
    assert n._reachable(*target) and target[0] >= 1.225
    n.probe_limit = 0
    assert n._reachable(1.025, 2.025)


def test_ordinary_goal_rejects_unknown_cost(probe):
    probe.latest_map.data = [0]*6400
    probe.costmap.data = [-1]*6400
    assert not probe._reachable(1.525, 1.525)


@pytest.mark.parametrize('status,finished', [(4, True), (5, False), (6, False)])
def test_only_successful_nearby_visit_can_finish_after_map_stabilizes(explorer, status, finished):
    n = explorer
    target = n.targets[0]
    n._pending_frontier = target
    n._active_visit = n.failed_goals[0]
    n._active_visit.residual_size = 0
    n._get_robot_pose = lambda: (target.x-.7, target.y, 0.)
    n._goal_start_free, n._last_free_count = 6100, 6362
    n._near_goal_arrived = False
    n._goal_result_cb(SimpleNamespace(result=lambda: SimpleNamespace(status=status)))
    n.clock_s += 4.
    m = grid()
    m.data[10] = 100
    n.map_cb(m)
    n.clock_s += 2.
    n.map_cb(m)
    assert not n._exploration_done
    n.clock_s += 3.
    n.map_cb(m)
    assert n._exploration_done is finished


def test_nearby_visit_does_not_hide_changed_opening(explorer):
    n = explorer
    target = n.targets[0]
    visit = n.failed_goals[0]
    visit.residual_size = 0
    visit.arrived_size = target.size
    assert n._arrived_nearby(target, (target.x-.7, target.y))
    assert not n._arrived_nearby(target, (target.x-1.1, target.y))
    assert not n._arrived_nearby(target._replace(size=target.size+3), (target.x-.7, target.y))
    assert not n._arrived_nearby(target._replace(x=target.x+.2), (target.x, target.y))


def test_ordinary_vacuum_goal_rejects_missing_or_outside_costmap(probe):
    probe.min_clearance = 1.
    probe.latest_map.data = [0]*6400
    probe.costmap.data = [0]*6400
    probe.costmap.info.origin.position.x = 2.
    assert not probe._reachable(1.525, 1.525)
    probe.costmap = None
    assert not probe._reachable(1.525, 1.525)
    probe.probe_limit = 0
    assert probe._reachable(1.525, 1.525)
