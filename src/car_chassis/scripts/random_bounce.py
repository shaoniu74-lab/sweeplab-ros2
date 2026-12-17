#!/usr/bin/env python3
"""
随机碰撞式清扫（对照组）：模仿早期不带地图的扫地机——直走，前方快碰到东西就停下，
原地随机转一个角度再走；被卡住（有速度指令却不动）就先倒一小段再转。不用地图、不用 SLAM，
只用 /scan 看前方、/odom 看自己动没动。

和弓字形清扫用同一个统计节点（coverage_metrics.py），同一个充电座出发，跑 duration 秒
（默认取弓字形一次完整清扫的用时，见 random_cleaning.launch.py），比同样时间里能扫多少。
结束时原地停车，不回充：没有地图就不知道充电座在哪（真机靠充电座的红外信标找回去，仿真里没做）。

车型（参数 robot）：
  car_chassis：/scan 有盲区——雷达在车心，range_min 0.45 m，车头外 0.13 m 以内、车侧 0.23 m 以内
    的东西看不见。前方判定距离取 front_stop（车头外 0.25 m），够得着的范围内都能看见；车侧擦墙
    看不见，那就真撞，统计节点会记成碰撞。12-11 实测 17 次碰撞全发生在原地转身时（长方形车角扫墙）。
  vacuum：雷达在顶部罩里，0.12 m 外都看得见；圆车原地转身不会扫到东西。真实的随机碰撞式扫地机
    做成圆形，就是这个原因。
"""
import json
import math
import random

import numpy as np

# 车头到车心的距离、车身半宽、雷达在 base_footprint 前方的偏移（米），按车型
ROBOTS = {
    'car_chassis': {'front': 0.325, 'half_w': 0.22, 'lidar_x': 0.025},
    'vacuum': {'front': 0.175, 'half_w': 0.175, 'lidar_x': 0.0},
}


def main():
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.clock import Clock, ClockType
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import String

    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)

    class RandomBounce(Node):
        def __init__(self):
            super().__init__('random_bounce')
            p = self.declare_parameter
            p('duration', 1000.0)      # 清扫时长（仿真秒）
            p('speed', 0.30)
            p('turn_speed', 0.5)
            p('front_stop', 0.25)      # 车头外这么近有东西就停（米）
            p('side_margin', 0.03)
            p('seed', 1)
            p('robot', 'car_chassis')   # car_chassis / vacuum
            p('start_delay', 3.0)
            g = lambda n: self.get_parameter(n).value  # noqa: E731
            self.duration = float(g('duration'))
            self.speed = float(g('speed'))
            self.turn_speed = float(g('turn_speed'))
            self.front_stop = float(g('front_stop'))
            self.robot = str(g('robot'))
            if self.robot not in ROBOTS:
                raise RuntimeError(f'robot 只能是 {"/".join(ROBOTS)}，收到 {self.robot}')
            self.geom = ROBOTS[self.robot]
            self.side = self.geom['half_w'] + float(g('side_margin'))
            self.start_delay = float(g('start_delay'))
            self.seed = int(g('seed'))
            self.rng = random.Random(self.seed)
            self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
            self.state_pub = self.create_publisher(String, '/cleaning_state', latched)
            self.create_subscription(LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data)
            self.create_subscription(Odometry, '/odom', self._odom_cb, 20)
            self.scan = None
            self.odom = None
            self.mode = 'wait'
            self.t0 = None
            self.t_mode = None
            self.turn_target = None
            self.backup_from = None
            self.prog = None
            self.bumps = 0
            self.turns = 0
            self.create_timer(0.05, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
            self.get_logger().info(f'随机碰撞清扫：时长 {self.duration:.0f}s，速度 {self.speed} m/s，种子 {self.seed}')

        def _now(self):
            return self.get_clock().now().nanoseconds / 1e9

        def _scan_cb(self, msg):
            self.scan = msg

        def _odom_cb(self, msg):
            q = msg.pose.pose.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            self.odom = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

        def _front_blocked(self):
            """前方矩形（车宽 + 余量，车头外 front_stop）里有没有激光点。雷达在车心附近。"""
            s = self.scan
            if s is None:
                return False
            r = np.asarray(s.ranges, dtype=np.float32)
            a = s.angle_min + np.arange(len(r)) * s.angle_increment
            ok = np.isfinite(r) & (r >= s.range_min) & (r <= s.range_max)
            x = r[ok] * np.cos(a[ok]) + self.geom['lidar_x']
            y = r[ok] * np.sin(a[ok])
            hit = (x > 0) & (x < self.geom['front'] + self.front_stop) & (np.abs(y) < self.side)
            return bool(hit.any())

        def _publish_state(self, state):
            d = {'state': state, 'strategy': 'random_bounce', 'robot': self.robot,
                 'time': self._now(),
                 'seed': self.seed, 'duration_s': self.duration, 'speed': self.speed,
                 'front_stop_m': self.front_stop, 'turns': self.turns, 'bump_backups': self.bumps}
            self.state_pub.publish(String(data=json.dumps(d, ensure_ascii=False)))
            self.get_logger().info(f'清扫状态 -> {state}')

        def _set(self, mode, now):
            self.mode = mode
            self.t_mode = now

        def _new_turn(self, now):
            ang = self.rng.uniform(math.pi / 2, math.pi) * self.rng.choice((-1, 1))
            self.turn_target = (self.odom[2] + ang + math.pi) % (2 * math.pi) - math.pi
            self.turns += 1
            self._set('turn', now)

        def _tick(self):
            now = self._now()
            if now <= 0.0 or self.odom is None or self.scan is None:
                return
            if self.mode == 'wait':
                if self.t0 is None:
                    self.t0 = now
                if now - self.t0 >= self.start_delay:
                    self.t0 = now
                    self._publish_state('cleaning')
                    self._set('forward', now)
                    self.prog = (now, self.odom)
                return
            if self.mode == 'done':
                return
            if now - self.t0 >= self.duration:
                self.cmd_pub.publish(Twist())
                self._publish_state('done')
                self._set('done', now)
                return
            cmd = Twist()
            x, y, yaw = self.odom
            if self.mode == 'forward':
                if self._front_blocked():
                    self.cmd_pub.publish(Twist())
                    self._new_turn(now)
                    return
                cmd.linear.x = self.speed
                # 卡住：2 s 内没前进 3 cm（侧面或车角顶住了，前方雷达看不见）
                pt, (px, py, _) = self.prog
                if math.hypot(x - px, y - py) > 0.03:
                    self.prog = (now, self.odom)
                elif now - pt > 2.0:
                    self.bumps += 1
                    self.backup_from = (x, y)
                    self._set('backup', now)
            elif self.mode == 'backup':
                bx, by = self.backup_from
                if math.hypot(x - bx, y - by) > 0.15 or now - self.t_mode > 3.0:
                    self._new_turn(now)
                else:
                    cmd.linear.x = -0.15
            elif self.mode == 'turn':
                err = (self.turn_target - yaw + math.pi) % (2 * math.pi) - math.pi
                if abs(err) < 0.05 or now - self.t_mode > 12.0:
                    self._set('forward', now)
                    self.prog = (now, self.odom)
                else:
                    cmd.angular.z = math.copysign(self.turn_speed, err)
            self.cmd_pub.publish(cmd)

    rclpy.init()
    node = RandomBounce()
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
