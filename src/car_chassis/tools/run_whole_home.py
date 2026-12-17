#!/usr/bin/env python3
"""用同一份 SLAM 地图在独立 Gazebo 住宅中从玄关执行全屋清扫。"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from gazebo_msgs.msg import ModelStates
from gazebo_msgs.srv import DeleteEntity, SpawnEntity
from run_dynamic_home import BOX

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import coverage_cleaner as cc


# 箱子中心固定，自动匹配经过该位置的清扫车道，允许房间顺序和车道方向变化。
LANES = [
    ('study', (-2.12, 4.35)),
    ('bedroom', (-5.05, 4.35)),
    ('kitchen', (-2.45, -.62)),
    ('living', (.85, 4.10)),
]


class Boxes:
    """只通过 Gazebo 服务放箱和移箱，真值只用于实验测距及移箱时机。"""

    def __init__(self, node):
        self.node = node
        self.spawn = node.create_client(SpawnEntity, '/spawn_entity')
        self.delete = node.create_client(DeleteEntity, '/delete_entity')
        self.remaining = list(LANES)
        self.active = None
        self.results = []
        self.future = None
        self.start = None
        node.create_subscription(ModelStates, '/model_states', self.observe, 10)

    def observe(self, msg):
        if not self.active or self.active['name'] not in msg.name or 'vacuum' not in msg.name:
            return
        p = msg.pose[msg.name.index('vacuum')].position
        b = msg.pose[msg.name.index(self.active['name'])].position
        gap = math.hypot(max(abs(p.x-b.x)-.125, 0), max(abs(p.y-b.y)-.125, 0)) - .175
        rec = self.active
        rec['min_gap_m'] = min(rec.get('min_gap_m', math.inf), gap)
        rec['samples'] += 1
        vx, vy = rec['direction']
        if (p.x - b.x)*vx + (p.y - b.y)*vy > .45:
            rec['passed'] = True

    def tick(self):
        node = self.node
        now = node._now()
        if self.start is None and node.act and node.act.get('kind') != 'to_dock':
            self.start = now
            print('CLEAN_START', now, flush=True)
        if self.future:
            if not self.future.done():
                return
            if not self.future.result().success:
                raise RuntimeError(self.future.result().status_message)
            self.future = None
            if 'removed' in self.active:
                self.results.append(self.active)
                print('BOX_RESULT', json.dumps(self.active), flush=True)
                self.active = None
        if self.active:
            rec = self.active
            if rec.get('passed') or now - rec['spawn'] >= 28. or node.phase != 'run':
                rec['removed'] = now
                self.future = self.delete.call_async(DeleteEntity.Request(name=rec['name']))
            return
        a = node.act
        if not self.remaining or not a or a.get('kind') != 'clean':
            return
        if a.get('via') or a.get('reroutes') or a.get('force_route'):
            return
        goal = a['pts'][a['k']]
        direction = np.subtract(goal, a['A'])
        length = np.linalg.norm(direction)
        if length < 1.25:
            return
        direction /= length
        for name, center in self.remaining:
            offset = np.subtract(center, a['A'])
            along = direction @ offset
            if .70 <= along <= length-.55 and np.linalg.norm(offset-along*direction) <= .18:
                break
        else:
            return
        self.remaining.remove((name, center))
        req = SpawnEntity.Request(name='trial_'+name, xml=BOX, reference_frame='world')
        req.initial_pose.position.x, req.initial_pose.position.y = center
        req.initial_pose.position.z = .15
        req.initial_pose.orientation.w = 1.
        self.active = dict(name=req.name, center=center, goal=goal, spawn=now, samples=0,
                           direction=direction.tolist())
        print('BOX_SPAWN', json.dumps(self.active), flush=True)
        self.future = self.spawn.call_async(req)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('map', type=Path, help='已保存的 planning_map.npz')
    parser.add_argument('--factor', type=float, default=1., help='与 Gazebo 物理更新倍率相同')
    parser.add_argument('--boxes', action='store_true', help='依次在四条车道放箱')
    parser.add_argument('--no-repair', action='store_true', help='仅关闭绕行后补扫')
    parser.add_argument('--legacy', action='store_true', help='使用原单元顺序，关闭分区与沿墙优化')
    args = parser.parse_args()
    if not int(os.getenv('ROS_DOMAIN_ID', '0')) or not os.getenv('GAZEBO_MASTER_URI'):
        parser.error('请在独立的 Gazebo 和 ROS 测试域运行')
    if not 1 <= args.factor <= 5:
        parser.error('倍率应在 1 至 5 之间')
    grid = OccupancyGrid()
    grid.header.frame_id = 'odom'
    with np.load(args.map) as data:
        grid.info.height, grid.info.width = data['data'].shape
        grid.info.resolution = float(data['res'])
        grid.info.origin.position.x = float(data['ox'])
        grid.info.origin.position.y = float(data['oy'])
        grid.info.origin.orientation.w = 1.
        grid.data = data['data'].flatten().tolist()
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true', '-p', 'robot:=vacuum',
                     '-p', 'map_frame:=odom', '-p', 'wait_for_exploration:=false',
                     '-p', 'room_planning:=' + ('false' if args.legacy else 'true'),
                     '-p', 'detour_touchup:=' + ('false' if args.no_repair else 'true'),
                     '-p', f'control_rate:={20.*args.factor}'])
    node = cc.cleaner_class()()
    # 控制定时器使用墙钟。按加速倍率提高其频率，速度斜坡仍按每步 50 ms 仿真时间计算。
    node.dt = .05
    boxes = Boxes(node) if args.boxes else None
    try:
        until = time.monotonic() + 15
        while node._pose() is None or node._now() <= 0:
            if time.monotonic() > until:
                raise RuntimeError('未收到位姿或仿真时钟')
            rclpy.spin_once(node, timeout_sec=.1)
        if np.hypot(*node._pose()[:2]) > .05:
            raise RuntimeError('请从玄关初始位置启动测试')
        grid.header.stamp = node.get_clock().now().to_msg()
        node._map_cb(grid)
        # 规划时单线程不能接收 /clock。车仍静止，先消化积压的 TF 和时钟再开始计时。
        node._plan_all()
        if node.phase == "run":
            node.phase = "sync"
            sync = time.monotonic() + .7
            while time.monotonic() < sync:
                rclpy.spin_once(node, timeout_sec=.01)
            node.phase = "run"
        while node.phase not in ('done', 'failed'):
            rclpy.spin_once(node, timeout_sec=.1)
            if boxes:
                boxes.tick()
        if boxes:
            deadline = time.monotonic() + 4
            while boxes.active and time.monotonic() < deadline:
                boxes.tick()
                rclpy.spin_once(node, timeout_sec=.05)
            if (len(boxes.results) != len(LANES)
                    or any(r.get('min_gap_m', -1) <= .002 for r in boxes.results)):
                raise RuntimeError('未完成全部放箱、移箱或出现接触，请检查 BOX_RESULT')
        time.sleep(.3)
        return 0 if node.phase == 'done' else 1
    finally:
        node._stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
