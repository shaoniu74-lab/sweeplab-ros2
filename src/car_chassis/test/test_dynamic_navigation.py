"""测试雷达临时层、重路由以及任务失败交接，离线运行。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import coverage_cleaner as cc


def make_layer():
    obst = np.zeros((90, 130), dtype=bool)
    obst[:, 10] = True
    body = cc.ROBOT_BODIES['vacuum']
    free = cc.cspace_free(obst, *cc.body_kernel(.025, 0., body, .05))
    return cc.LiveObstacles(dict(obst=obst, body=body, F=free, res=.025), (0., 0.), .05)


def laser(ranges):
    return SimpleNamespace(ranges=ranges, range_min=.12, range_max=10.,
                           angle_min=0., angle_increment=np.pi/2)


def test_project_scan_and_stop_only_along_motion():
    live = make_layer()
    live.observe(1., (1., 1., np.pi/2), laser([.5, np.inf, .01, np.nan]))
    np.testing.assert_allclose(live.points, [[1., 1.5]])
    assert live.obstructed((1., 1., 0.), (1., 2.), .55)
    assert not live.obstructed((1., 1., 0.), (1., 2.), .25)
    assert not live.obstructed((1., 1., 0.), (1., .5), .55)
    assert not live.obstructed((1., 1., 0.), (1., 1.25), .55)
    live.observe(.1, (1., 1., 0.), laser([.2]))
    live.observe(3., (1., 1., 0.), laser([np.nan, np.inf]))
    assert live.stamp == 1.


def test_replan_and_clear_after_expiry():
    live = make_layer()
    start, goal = (45, 30), (45, 100)
    before = live.base.copy()
    live.seen[40:51, 60:71] = 1.
    path = live.route(2., start, goal)
    assert path[0] == start and path[-1] == goal and len(path) > 2
    clear = cc.cspace_free(live.seen == 1., *live.kernel) & live.base
    assert all(cc.line_free(clear, a, b) for a, b in zip(path, path[1:]))
    assert live.route(32., start, goal) == [start, goal]
    np.testing.assert_array_equal(live.base, before)


def test_no_route_cannot_jump_to_disconnected_or_occupied_goal():
    live = make_layer()
    live.seen[:, 70] = 1.
    for target in [(50, 70), (50, 110), (-1, 10)]:
        assert live.route(2., (45, 30), target) is None


@pytest.fixture
def node():
    cls = cc.cleaner_class()
    n = cls.__new__(cls)
    n._stop = Mock()
    n._publish_state = Mock()
    n.get_logger = Mock()
    n._obstacle_event = Mock()
    n.robot = 'vacuum'
    n.footprint = None
    n.deferred_lane = n.last_blocked_position = None
    n.detour_touchup = True
    n.dock = (0., 0.)
    n.skipped = n.stuck_events = 0
    n.blocked_timeout = 5.
    n.info = dict(obstacle_stops=0, dynamic_replans=0)
    n._v_along, n.decel = .3, .3
    n.phase = 'run'
    n.showing_detour = False
    n.live = Mock()
    n.live.obstructed.return_value = True
    n.live.route.return_value = None
    n.queue = [dict(type='mark', state='done')]
    n._cell = Mock(return_value=(0, 0))
    n.act = dict(kind='return', k=0, pts=[n.dock], type='move')
    return n


@pytest.mark.parametrize('kind', ['to_dock', 'return'])
def test_station_blocked_times_out_with_no_done(node, kind):
    node.act['kind'] = kind
    for t in (0, 1, 6):
        assert node._avoid(node.act, (1., 0., 0.), node.dock, t)
    assert node.phase == 'failed' and not node.queue
    assert node._publish_state.call_args.args == ('failed',)
    assert node._publish_state.call_args.kwargs['failure_reason'] == 'dock_blocked'
    assert node._stop.called


def test_transient_obstacle_resumes_same_target(node):
    pose = (1., 0., 0.)
    assert node._avoid(node.act, pose, node.dock, 1.)
    node.live.obstructed.return_value = False
    assert not node._avoid(node.act, pose, node.dock, 1.3)
    assert node.info['obstacle_stops'] == 1 and node.act['k'] == 0
    node.live.route.assert_not_called()


def test_failed_transit_cannot_be_reported_done(node):
    node.queue.insert(0, dict(type='transit_to', kind='return', target=node.dock))
    node._transit_pts = Mock(return_value=None)
    assert node._next_action((1., 0., 0.)) is None
    node._publish_state.assert_called_once()
    assert node._publish_state.call_args.args == ('failed',)


def test_end_far_from_dock_is_failure(node):
    node._next_action((1., 0., 0.))
    assert node._publish_state.call_args.kwargs['failure_reason'] == 'dock_not_reached'


def test_visible_free_ray_clears_hits_but_not_occluded_surface():
    live = make_layer()
    live.observe(1., (1., 1., 0.), laser([.75]))
    live.observe(2., (1., 1., 0.), laser([.5]))
    assert live.seen[40, 70] == 1.
    assert live.seen[40, 60] == 2.
    live.observe(3., (1., 1., 0.), laser([1.5]))
    assert np.isneginf(live.seen[40, 60:71]).all()


def test_recover_from_margin_quantization_without_crossing_box():
    live = make_layer()
    live.seen[31, 40:61] = 1.
    goal = (60, 50)
    # 离雷达命中点 9 格 = 22.5 cm，点落在格内，按保守膨胀会多占一格。
    start = (40, 50)
    path = live.route(2., start, goal)
    assert path and path[0] == start and path[-1] == goal
    assert live.route(2., (37, 50), goal) is None
    assert live.route(2., goal, start) is None


def test_dont_alternate_between_two_blocked_approaches():
    blocked = [((.51, .88), (.23, .53)), ((.86, .40), (.56, .13))]
    repeated = [(.86, .4), (.88, .75), (.74, .88), (.51, .88), (.24, .54), (0., 0.)]
    assert cc.repeats_blocked_approach(repeated, blocked)
    assert not cc.repeats_blocked_approach([(.24, .54), (.51, .88)], blocked)
    assert not cc.repeats_blocked_approach([(.51, .88), (.3, .91), (.01, .68)], blocked)


def test_no_scan_stops_then_reports_missing_data(node):
    node._pose = Mock(return_value=(1., 0., 0.))
    node._update_scan = Mock(return_value=False)
    node.sensor_lost_at = None
    node._execute(10.)
    assert node._stop.called and node.phase == 'run'
    node._execute(15.)
    assert node.phase == 'failed'
    assert node._publish_state.call_args.kwargs['failure_reason'] == 'scan_unavailable'


def test_rejoin_after_skipping_obstructed_clean_point(node):
    pose = (1., 0., 0.)
    node.act.update(kind='clean', pts=[(0., 0.), (0., 1.), (1., 2.)], speed=.3, heading=None)
    for t in (0., 5.):
        node._avoid(node.act, pose, (0., 0.), t)
    assert node.skipped == 1
    assert node.queue[0]['pts'] == [(0., 1.), (1., 2.)]
    assert node.queue[0]['force_route']
    assert node.phase == 'run' and node.act is None


def test_obstructed_detour_rejoins_goal_and_preserves_next_clean_lane(node):
    pose = (1., 0., 0.)
    node.act.update(kind='clean', pts=[(0., 0.), (0., 1.)])
    node.live.route.return_value = [(0, 0), (5, 5), (9, 9)]
    node.live.obstructed.side_effect = [True, True, False]
    node._xy = Mock(return_value=(.5, .5))
    node._publish_path, node.detour_pub = Mock(), Mock()
    for t in (0., .5):
        node._avoid(node.act, pose, (0., 0.), t)
    assert node.act['pts'] == [(0., 0.), (0., 1.)] and node.act['k'] == 0
    assert node.act['via'] == [(.5, .5)] and node.showing_detour
    assert node.info['dynamic_replans'] == 1


def setup_lane(node):
    node.live = make_layer()
    node.res = node.live.res
    node.ox = node.oy = 0.
    node.footprint = cc.DetourCoverage(dict(F=node.live.base, body=cc.ROBOT_BODIES['vacuum'],
                                          res=node.res))
    node.info.update(detour_touchups=0, detour_touchups_completed=0)
    node._publish_path, node.detour_pub = Mock(), Mock()
    node._cell = node.__class__._cell.__get__(node)
    start, goal = node._xy((45, 32)), node._xy((45, 100))
    node.footprint.visit((45, 32))
    node.footprint.visit((45, 100))
    node.act.update(kind='clean', pts=[goal, (2., 1.5)], detour_start=start,
                    via=[], reroutes=1)
    return start, goal


def test_short_repair_rejoins_once_before_next_lane(node):
    start, goal = setup_lane(node)
    pose = (*goal, 0.)
    original = node.act['pts'].copy()
    assert node._recover_lane(node.act, pose, 4., goal)
    assert node.act['via'] == [start] and node.act['pts'] == original
    assert node.info['detour_touchups'] == 1
    for j in range(32, 101):
        node.footprint.visit((45, j))
    node.act['via'].clear()
    assert not node._recover_lane(node.act, pose, 15., goal)
    assert node.info['detour_touchups_completed'] == 1
    assert node._obstacle_event.call_args.kwargs['recovered_m2'] > .3
    assert not node._recover_lane(node.act, pose, 16., goal)
    assert node.info['detour_touchups'] == 1


@pytest.mark.parametrize('reason', ['swept', 'blocked', 'too_far', 'static'])
def test_repair_respects_coverage_obstacles_and_distance(node, reason):
    start, goal = setup_lane(node)
    if reason == 'swept':
        for j in range(32, 101):
            node.footprint.visit((45, j))
    elif reason == 'blocked':
        node.live.seen[45, 64] = 3.
    elif reason == 'static':
        node.live.base[45, 64] = False
    else:
        goal = node._xy((45, 140))
    assert not node._recover_lane(node.act, (*goal, 0.), 4., goal)
    assert node.info['detour_touchups'] == 0
    assert node.act['via'] == [] and 'detour_start' not in node.act


def test_new_obstacle_during_repair_cannot_trigger_another_repair(node):
    _, goal = setup_lane(node)
    pose = (*goal, 0.)
    assert node._recover_lane(node.act, pose, 4., goal)
    via = node.act['via'][0]
    node.live.obstructed = Mock(side_effect=[True, True, False])
    node.live.route = Mock(return_value=[(45, 100), (45, 100)])
    for t in (5., 5.6):
        assert node._avoid(node.act, pose, via, t)
    assert not node._recover_lane(node.act, pose, 6., goal)
    assert node.info['detour_touchups_completed'] == 0
    assert node.act['via'] == [] and node.act['pts'][0] == goal


def test_footprint_clips_at_map_edges():
    coverage = cc.DetourCoverage(dict(F=np.ones((40, 70), bool), body=cc.ROBOT_BODIES['vacuum'],
                                      res=.025))
    coverage.visit((0, 0))
    coverage.visit((-10, 70))
    assert coverage.swept[0, 0] and not coverage.swept[-1, -1]


def test_wall_adjustment_uses_only_known_surfaces():
    live = make_layer()
    pose = (.9, 1., 0.)
    target = (.5125, 1.)
    live.points = np.array([[.315, 1.]])
    inner = live.wall_target(pose, target)
    assert inner == pytest.approx((.5375, 1.))
    assert live.wall_target(pose, inner) is None
    live.known[:] = False
    assert live.wall_target(pose, target) is None
    live.known[:] = True
    live.base[:, 24] = False
    assert live.wall_target(pose, target) is None


def test_no_repeated_skipping_while_stationary(node):
    pose = (1., 0., 0.)
    node.live.route.return_value = None
    node.act.update(kind='clean', pts=[(0., 0.), (0., 1.), (1., 2.), (1., 3.)], speed=.3, heading=None)
    node._now = Mock(return_value=0.)
    for t in (0., 6., 12.):
        if node.act is None:
            node.act = node._next_action(pose)
        target = node.act['pts'][0]
        assert node._avoid(node.act, pose, target, t)
        assert node._avoid(node.act, pose, target, t+5.)
    assert node.phase == 'failed'
    assert node.skipped == 2
    assert node._publish_state.call_args.kwargs['failure_reason'] == 'cleaning_blocked'


@pytest.mark.parametrize('clear', [True, False])
def test_rejoin_deferred_lane_only_if_both_legs_open(node, clear):
    start, goal = setup_lane(node)
    node.act.pop('detour_start')
    next_target = (goal[0], goal[1]+.20)
    pose = (*start, 0.)
    node.deferred_lane = goal
    node.act.update(kind='transit', pts=[next_target], force_route=True, reroutes=0)
    node._now = Mock(return_value=4.)
    if not clear:
        node.live.base[node._cell(*goal)] = False
    assert node._avoid(node.act, pose, next_target, 4.)
    assert node._avoid(node.act, pose, next_target, 4.6)
    assert (goal in node.act['via']) is clear
    assert node.deferred_lane is None
    assert node.act['pts'] == [next_target]


def test_lidar_corner_falls_outside_mapped_wall_band():
    live = make_layer()
    pose = (.9, 1., 0.)
    # 表面在地图墙面之外三格。目标紧贴车心可行区，内收两格即可恢复净空。
    live.points = np.array([[.3325, 1.]])
    assert not live.known[40, 13]
    live.seen[40, 13] = 1.
    before = live.free_masks(1.)[0]
    assert live.wall_target(pose, (.5125, 1.)) == pytest.approx((.5625, 1.))
    np.testing.assert_array_equal(before, live.free_masks(1.)[0])
    # 离开可行区边界，仍按新增障碍处理。
    live.points = np.array([[.36, 1.]])
    assert live.wall_target(pose, (.5375, 1.)) is None
    assert live.obstructed(pose, (.5375, 1.), .55)


def odom_transform(sec, x, y, yaw):
    from geometry_msgs.msg import TransformStamped
    tf = TransformStamped()
    tf.header.stamp.sec = sec
    tf.transform.translation.x = float(x)
    tf.transform.translation.y = float(y)
    tf.transform.rotation.z = np.sin(yaw/2)
    tf.transform.rotation.w = np.cos(yaw/2)
    return tf


def test_frozen_frame_tracks_live_pose_and_scan_at_its_own_time(node):
    node.map_frame, node.robot_frame = 'map', 'base_footprint'
    node.map_from_odom = (1., 2., np.pi/2)
    node._now = lambda: 10.2
    node.tf_buffer = Mock()
    node.tf_buffer.lookup_transform.side_effect = [
        odom_transform(10, 3., 4., np.pi/2), odom_transform(10, 2., 3., -.1)]
    x, y, yaw = node._pose()
    assert (x, y, abs(yaw)) == pytest.approx((-3., 5., np.pi))
    scan = laser([.5])
    scan.header = SimpleNamespace(frame_id='laser', stamp=odom_transform(10, 0, 0, 0).header.stamp)
    node.pending_scan = scan
    node.live.stamp = 10.
    assert node._update_scan(10.2)
    args = node.live.observe.call_args.args
    assert args[0] == 10. and args[1] == pytest.approx((-2., 4., np.pi/2-.1))
    calls = node.tf_buffer.lookup_transform.call_args_list
    assert calls[0].args[:2] == ('odom', 'base_footprint')
    assert calls[1].args[:2] == ('odom', 'laser')
    assert calls[1].args[2].nanoseconds == 10_000_000_000


@pytest.mark.parametrize('sec', [9, 11])
def test_stale_or_future_odometry_stops_even_with_frozen_map(node, sec):
    node.map_frame, node.robot_frame = 'map', 'base_footprint'
    node.map_from_odom = (0., 0., 0.)
    node.tf_buffer = Mock()
    node.tf_buffer.lookup_transform.return_value = odom_transform(sec, 1., 1., 0.)
    node._now = lambda: 10.
    node.sensor_lost_at = None
    node._execute(10.)
    assert node._stop.called and node.phase == 'run'
    node._execute(15.)
    assert node.phase == 'failed'
    assert node._publish_state.call_args.kwargs['failure_reason'] == 'pose_unavailable'


def test_missing_map_transform_cannot_start_motion(node):
    from tf2_ros import TransformException
    node.freeze_map_to_odom = True
    node.plan_tf_wait = None
    node.map_frame = 'map'
    node.map = odom_transform(9, 0., 0., 0.)
    node.tf_buffer = Mock()
    node.tf_buffer.lookup_transform.side_effect = TransformException('no map transform')
    node._now = lambda: 10.
    node.phase = 'plan'
    node._plan_all()
    assert node._stop.called and node.phase == 'plan' and node.map_from_odom is None
    assert node.tf_buffer.lookup_transform.call_args.args[2].nanoseconds == 9_000_000_000
    node._now = lambda: 15.
    node._plan_all()
    assert node.phase == 'failed' and not node.queue
    assert node._publish_state.call_args.kwargs['failure_reason'] == 'pose_unavailable'


def test_long_wall_lane_adjusts_before_stop_horizon():
    live = make_layer()
    pose = (.5625, 1.85, 0.)
    target = (.5125, .75)
    # 墙面在栅格墙带附近，原终点的机身间隙不足 1 cm。
    live.points = np.array([[.33, y] for y in np.arange(.65, 2., .025)])
    assert live.wall_target(pose, target) == pytest.approx((.5625, .75))
    assert live.wall_target((.5625, 2.65, 0.), target) is None
    live.segment_clear = Mock(return_value=False)
    assert live.wall_target(pose, target) is None
    live.segment_clear.assert_called()


def test_wall_adjustment_never_overrides_near_obstacle():
    live = make_layer()
    pose = (.5625, 1.85, 0.)
    target = (.5125, .75)
    live.points = np.array([[.33, .75], [.57, 1.42]])
    assert live.obstructed(pose, target, .55)
    assert live.wall_target(pose, target) is None


def test_wall_corner_reserves_space_before_laser_grid_blocks_start():
    live = make_layer()
    pose = (.9, 1., 0.)
    # 实测间隙 3.5 cm。收窄量只有 2.5 cm，转弯前应提前修正。
    live.points = np.array([[.3025, 1.]])
    assert live.wall_target(pose, (.5125, 1.)) == pytest.approx((.5375, 1.))
    live.points = np.array([[.29, 1.]])
    assert live.wall_target(pose, (.5125, 1.)) is None


@pytest.mark.parametrize('clear', [True, False])
def test_reroute_final_target_respects_temporary_layer(node, clear):
    node._pose = Mock(return_value=(.9, 1., 0.))
    node._update_scan = Mock(return_value=True)
    node.sensor_lost_at = None
    node._avoid = Mock(return_value=True)
    node._cell = lambda x, y: (int(y/.025), int(x/.025))
    goal, inner = (.5125, 1.), (.5375, 1.)
    node.act.update(kind='clean', pts=[goal], reroutes=1, via=[])
    node.live.wall_target.return_value = inner
    free = np.ones((80, 80), dtype=bool)
    free[:, 30] = clear
    node.live.free_masks.return_value = (free, free)
    node._execute(12.)
    assert node.act['pts'][0] == (inner if clear else goal)
    assert node._avoid.called != clear
    if clear:
        node._stop.assert_called_once()
        node._execute(12.1)
        node.live.wall_target.assert_called_once()
        node._avoid.assert_called_once()
