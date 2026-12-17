#!/usr/bin/env python3
"""
扇区近距离掩码节点（真机用）：把机器人自身回波从 /scan 里抹掉。

为什么需要它：
  车尾机械臂（收拢状态）离雷达 0.52~0.56m、方位 ±176~179°，MID360 非重复扫描对
  细臂节是间歇命中——时有时无的回波会让 costmap 障碍闪烁，原地旋转时
  collision_monitor 有误判急停的风险（仿真 URDF 没有机械臂，仿真不需要这个节点）。

做法：订阅 /scan_raw，把 [center ± half] 角度窗内、距离 < mask_range 的点置为 +inf
  （下游 occupancy_grid_builder / costmap 对 inf 光束 = 当它不存在），其余原样转发。
  接线：brain_real.launch.py 里 pointcloud_to_laserscan 的输出改发 /scan_raw，本节点发 /scan，
  所有下游（grid_builder / voxel_layer / collision_monitor / rviz）继续订阅 /scan 不变。

mask_half_angle_deg=0（默认）即直通转发，不滤任何东西。
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan


class ScanSectorMask(Node):
    def __init__(self):
        super().__init__('scan_sector_mask')

        # ---- 参数 ----
        self.declare_parameter('mask_center_deg', 180.0)    # 扇区中心角（scan 帧，180° = 车尾）
        self.declare_parameter('mask_half_angle_deg', 0.0)  # 半角宽；0 = 不滤（直通）
        self.declare_parameter('mask_range', 0.7)           # 只滤这个距离内的点（机械臂 0.52~0.56m）
        self.declare_parameter('input_topic', '/scan_raw')
        self.declare_parameter('output_topic', '/scan')

        self.center = math.radians(self.get_parameter('mask_center_deg').value)
        self.half = math.radians(self.get_parameter('mask_half_angle_deg').value)
        self.mask_range = self.get_parameter('mask_range').value

        # 订阅用 BEST_EFFORT（能收任何发布者）；发布用 RELIABLE（BE/RELIABLE 订阅者都能收）
        sub_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        pub_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.sub = self.create_subscription(
            LaserScan, self.get_parameter('input_topic').value, self.scan_cb, sub_qos)
        self.pub = self.create_publisher(
            LaserScan, self.get_parameter('output_topic').value, pub_qos)

        # 光束角度只跟 (angle_min, increment, 个数) 有关，变了才重算掩码
        self._beam_key = None
        self._beam_mask = None

        if self.half > 0.0:
            self.get_logger().info(
                f'掩码开启：{math.degrees(self.center):.0f}°±{math.degrees(self.half):.0f}° '
                f'内 <{self.mask_range}m 的点置 inf')
        else:
            self.get_logger().info('mask_half_angle_deg=0，直通转发（不滤任何点）')

    def scan_cb(self, scan):
        """把扇区内的近点抹成 +inf 后转发；没有命中点就原样转发（零拷贝）。"""
        if self.half <= 0.0:
            self.pub.publish(scan)
            return

        n = len(scan.ranges)
        key = (scan.angle_min, scan.angle_increment, n)
        if key != self._beam_key:
            angles = scan.angle_min + np.arange(n) * scan.angle_increment
            # 差角 wrap 到 [-π, π)，处理 center=180° 附近的 ±180° 环绕
            d = np.mod(angles - self.center + math.pi, 2.0 * math.pi) - math.pi
            self._beam_mask = np.abs(d) <= self.half
            self._beam_key = key

        rng = np.asarray(scan.ranges)
        hit = self._beam_mask & np.isfinite(rng) & (rng < self.mask_range)
        if hit.any():
            rng[hit] = np.inf
            scan.ranges = rng.tolist()
        self.pub.publish(scan)


def main():
    rclpy.init()
    node = ScanSectorMask()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
