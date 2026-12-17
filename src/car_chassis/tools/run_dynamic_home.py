#!/usr/bin/env python3
"""Gazebo 住宅短程测试。仅用于单独启动、空闲的 home.sdf + vacuum 实例。"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import rclpy
from gazebo_msgs.msg import ModelStates
from gazebo_msgs.srv import SetEntityState, SpawnEntity, DeleteEntity
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import coverage_cleaner as cc
from coverage_metrics import world_shapes, body_clearance

BOX = """<sdf version="1.6"><model name="test_box"><static>true</static><link name="body">
<collision name="solid"><geometry><box><size>.25 .25 .30</size></box></geometry></collision>
<visual name="visual"><geometry><box><size>.25 .25 .30</size></box></geometry></visual>
</link></model></sdf>"""
CASES = {'clear': None, 'side': (.5, -.1), 'detour': (.75, .5),
         'closed': (.5, .5), 'removed': (.5, .5), 'clean': (1., .55)}


def run_case(node, case, folder, plan, start):
    node.phase = 'test_setup'
    node._stop()
    node._clear_detour()
    node.info = {'strategy': 'dynamic_test', 'obstacle_stops': 0, 'dynamic_replans': 0}
    node.info.update(detour_touchups=0, detour_touchups_completed=0)
    node.last_blocked_position = node.deferred_lane = None
    node.dock_first = False
    node.skipped = node.stuck_events = 0
    node.sensor_lost_at = node.pending_scan = node.live = None
    node.plan, node.heading = plan, None
    node.res = plan['res']
    node.act = None
    box = CASES[case]
    name = 'dynamic_test_' + case
    events, states, samples = [], [], []
    static = [s for s in world_shapes(ROOT/'worlds/home.sdf') if s['z0'] < .1]
    running = False

    def sample(msg):
        if not running or 'vacuum' not in msg.name:
            return
        p = msg.pose[msg.name.index('vacuum')].position
        gap = None
        if name in msg.name:
            b = msg.pose[msg.name.index(name)].position
            gap = math.hypot(max(abs(p.x-b.x)-.125, 0), max(abs(p.y-b.y)-.125, 0)) - .175
        wall = min(body_clearance(p.x, p.y, 0, s, node.body) for s in static
                   if abs(s['x']-p.x) < 6 and abs(s['y']-p.y) < 6)
        samples.append((node._now()-begin, p.x, p.y, gap, wall))

    def call(srv, topic, req, wait=True):
        client = node.create_client(srv, topic)
        if not client.wait_for_service(timeout_sec=4.):
            raise RuntimeError(topic)
        future = client.call_async(req)
        if not wait:
            return future
        rclpy.spin_until_future_complete(node, future, timeout_sec=6.)
        if not future.done() or not future.result().success:
            raise RuntimeError(str(future.result()))
        return future

    def spin_for(seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)

    subs = [node.create_subscription(ModelStates, '/model_states', sample, 10),
            node.create_subscription(String, '/cleaning_obstacle_event',
                                     lambda m: events.append(json.loads(m.data)), 10),
            node.create_subscription(String, '/cleaning_state',
                                     lambda m: states.append(json.loads(m.data)), 10)]
    req = SetEntityState.Request()
    req.state.name = 'vacuum'
    req.state.reference_frame = 'world'
    req.state.pose.position.x, req.state.pose.position.y = start
    req.state.pose.position.z = .012
    req.state.pose.orientation.w = 1.
    call(SetEntityState, '/set_entity_state', req)
    node.live = cc.LiveObstacles(plan, (node.ox, node.oy), node.margin)
    spin_for(.8)
    pose = node._pose()
    if not pose or math.dist(start, pose[:2]) > .035:
        raise RuntimeError(f'检查 plugin_tf 和初始位姿 {pose}')
    outward = []
    if case == 'clean':
        pts = node._transit_pts(pose, node.dock)
        outward = [dict(type='move', kind='clean', pts=pts, speed=.30, heading=None)]
    node.queue = [dict(type='mark', state='cleaning'), *outward,
                  dict(type='mark', state='returning'),
                  dict(type='transit_to', target=node.dock, kind='return'),
                  dict(type='mark', state='done')]
    begin = node._now()
    node.phase = 'run'
    running = True
    spawn = delete = None
    deadline = time.monotonic() + 65
    try:
        while node.phase == 'run' and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
            if box and spawn is None and samples and math.dist(samples[-1][1:3], start) > .13:
                req = SpawnEntity.Request(name=name, xml=BOX, reference_frame='world')
                req.initial_pose.position.x, req.initial_pose.position.y = box
                req.initial_pose.position.z = .15
                req.initial_pose.orientation.w = 1.
                spawn = call(SpawnEntity, '/spawn_entity', req, False)
            if (case == 'removed' and delete is None and events
                    and events[-1]['status'] == 'waiting' and node._now()-events[-1]['time'] > 2):
                delete = call(DeleteEntity, '/delete_entity', DeleteEntity.Request(name=name), False)
        node._stop()
        spin_for(.35)
    finally:
        running = False
        node._stop()
        status, node.phase = node.phase, 'test_setup'
        if spawn and spawn.done() and spawn.result().success and not delete:
            call(DeleteEntity, '/delete_entity', DeleteEntity.Request(name=name))
        for sub in subs:
            node.destroy_subscription(sub)

    with (folder/(case+'.csv')).open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['t_s', 'x', 'y', 'box_gap_m', 'static_gap_m'])
        writer.writerows(samples)
    gaps = [s[3] for s in samples if s[3] is not None]
    result = dict(case=case, status=status, flags=node.info, states=[s['state'] for s in states],
                  box_center=box, start_time=begin, blocked_timeout=node.blocked_timeout,
                  box_gap=min(gaps, default=None), static_gap=min(s[4] for s in samples),
                  dock_error=math.hypot(*samples[-1][1:3]), events=events, time=samples[-1][0])
    passed = (result['static_gap'] > .002 and (not box or (gaps and min(gaps) > .002))
              and ((case == 'closed' and status == 'failed' and 'done' not in result['states']
                    and node.info.get('failure_reason') == 'dock_blocked' and node.info['dynamic_replans'] <= 3)
                   or (case != 'closed' and status == 'done' and result['dock_error'] <= .10)))
    passed = passed and states and states[-1]['state'] == status
    if case in ('detour', 'clean'):
        passed = passed and node.info['dynamic_replans'] > 0 and node.skipped == 0
    if case in ('side', 'clear'):
        passed = passed and not events
    if case == 'removed':
        passed = (passed and delete is not None and delete.done() and delete.result().success
                  and any(e['status'] == 'cleared' for e in events))
    result['passed'] = bool(passed)
    (folder/(case+'.json')).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print('RESULT', case, status, result['passed'], result['box_gap'], result['dock_error'], flush=True)
    return result['passed']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='三卧住宅基准实验目录')
    parser.add_argument('output', type=Path)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    args = parser.parse_args()
    if not int(os.getenv('ROS_DOMAIN_ID', '0')) or not os.getenv('GAZEBO_MASTER_URI'):
        parser.error('请在独立的 Gazebo 和 ROS 测试域运行')
    args.output.mkdir(exist_ok=True, parents=True)
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true', '-p', 'robot:=vacuum',
                     '-p', 'map_frame:=odom', '-p', 'blocked_timeout:=10.0'])
    Cleaner = cc.cleaner_class()
    node = Cleaner()
    try:
        with np.load(args.run/'planning_map.npz') as g:
            node.ox, node.oy, node.res = map(float, (g['ox'], g['oy'], g['res']))
            plan = cc.plan_coverage(g['data'], node.res, node._cell(*node.dock),
                                    node.spacing, node.margin, axis='x', body=node.body)
        node.ox, node.oy = cc.planning_origin(node.ox, node.oy, plan['res'], plan['corner_grid'])
        start = tuple(np.loadtxt(args.run/'plan.csv', delimiter=',', skiprows=1)[-1])
        results = [run_case(node, case, args.output, plan, start) for case in args.cases]
        return 0 if all(results) else 1
    finally:
        node._stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
