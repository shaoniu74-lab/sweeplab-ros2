#!/usr/bin/env python3
"""
2D 栅格建图节点（探索用）

为什么需要它：
  FAST-LIO 建的 3D 点云地图（/Laser_map）只有"障碍点"，没有"哪里还没扫到"的概念；
  而 frontier 探索要判断"哪里有未知区域"，必须有一张三态栅格图：
    -1 = unknown（未知，还没扫到）
     0 = free（扫过，无障碍）
   100 = occupied（障碍）

做法：订阅 /scan（2D 激光）+ 通过 TF 拿 lidar 在 map 帧的位姿（由 FAST-LIO 提供），
每帧做 raycasting（射线投射）：从激光位置沿每条光束积累 free 证据，光束终点积累 occupied 证据，
光束没够到的地方保持 unknown。实时发布 /map 给 frontier 节点用。

这个"实时建图"和 pcd2pgm（读存好的 PCD 一次性转图）的本质区别就是：这里有 unknown 三态。

动态障碍清除（2026-09-23 加，2026-10-02 改成开关、默认关）：真机上人走过后
留下的占用格清不掉（实测坐实），为此加了证据累积（对数几率）+ 迟滞状态机；
但仿真世界是静态的，动态清除只会让墙被反复穿过的光线擦掉、地图越跑越空。
故默认 dynamic_clear=false 只增不减，真机 brain_real.launch.py 显式开 true。
"""
import array
import math
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Quaternion
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


class OccupancyGridBuilder(Node):
    def __init__(self):
        super().__init__('occupancy_grid_builder')

        # ---- 参数 ----
        self.declare_parameter('resolution', 0.05)      # 栅格分辨率（米/格）
        self.declare_parameter('map_size', 30.0)        # 地图边长（米），固定大小，以起点为中心。10-06：20→60→30
                                                         # （真机场地超出 20m，右侧被栅格边界截断、长不出 frontier）。
                                                         # 每帧只更新雷达 range_max 窗口，图变大不增加单帧计算量
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('map_frame', 'map')
        # /map 发布周期（秒）。10-06：0.2(5Hz)→1.0。订阅方只吃得出起：frontier 重选 0.2Hz、
        # Nav2 static_layer 拿新图刷代价地图、rviz 显示。30m 图 360KB×5Hz=1.8MB/s 走 WiFi
        # 可靠 QoS（S100 sys CPU 32% 的主要来源之一），且每发一次 planner 都全图重刷一遍、
        # frontier 空闲期也跟着每帧全图搜 frontier——5Hz 纯属烧 CPU，1Hz 足够。
        self.declare_parameter('map_publish_period', 1.0)
        # TF 跳变护栏（10-01 撞墙根因）：FAST-LIO 空扫描时退化成纯 IMU 积分、位置飞到几十万米外
        # （实测 -357km），而它和 EKF 都在发 odom->base_footprint——疯 TF 交错混入后，射线会从幽灵
        # 位置打出：真墙的占用证据被 free 光线一路刷掉（北墙实测 200 格只剩 53），墙外抹出 1.4 万格
        # 假 free，frontier 就往墙外派车、车顶着真墙磨。lidar 相邻两帧位移或 |z| 超过该值（米）→
        # 丢帧不做 raycast。10Hz 扫描、车速 <1m/s → 正常帧间 <0.1m，1.0m 余量充足。栅格是探索的
        # 事实来源，宁可丢帧也不能被毒化。
        self.declare_parameter('tf_jump_thresh', 1.0)
        # ---- 动态障碍清除开关（10-02：默认关，只增不减）----
        #   false：单帧命中即占用、占用永不释放（09-23 之前的旧行为）。
        #          仿真静态世界用这个——没有行人，动态清除只会让墙被擦掉。
        #   true ：对数几率 + 迟滞，真机有行人/动态障碍时用（brain_real 显式开）。
        self.declare_parameter('dynamic_clear', False)
        # ---- 动态清除的证据参数（仅 dynamic_clear=true 时生效）----
        #   命中 +l_hit，光线穿过 -l_free，证据夹在 ±l_clamp；
        #   证据 > l_enter 才标占用（≈连续 2 帧命中），已占用的要跌回 < l_exit 才释放。
        #   墙每帧都被打中，证据顶在 +l_clamp 下不来；人走过的格子只有零星命中，
        #   人走开后光线重新穿过，约 1s 清成 free；被遮挡的墙既无命中也无穿过，保持原状。
        #   l_exit 取负值形成迟滞：擦边掠过的光线偶尔穿过墙格，也擦不掉顶满证据的真墙
        #   （旧版"free 不覆盖障碍"守卫想防的就是这个，现在由迟滞兜底，人影也因此能清）。
        self.declare_parameter('l_hit', 0.85)
        self.declare_parameter('l_free', 0.40)
        self.declare_parameter('l_clamp', 4.0)
        self.declare_parameter('l_enter', 1.0)
        self.declare_parameter('l_exit', -1.5)
        self.resolution = self.get_parameter('resolution').value
        self.map_size = self.get_parameter('map_size').value
        self.map_frame = self.get_parameter('map_frame').value
        self.tf_jump_thresh = self.get_parameter('tf_jump_thresh').value
        self.dynamic_clear = self.get_parameter('dynamic_clear').value
        # TF 护栏状态：上一帧 lidar 位置（跳变基准）+ 连续丢帧计数（限频打日志用）。
        # 被剔除的帧不更新基准，避免疯值成了基准后反过来锁死正常帧。
        self._last_lidar_xy = None
        self._tf_skip_count = 0
        self.l_hit = self.get_parameter('l_hit').value
        self.l_free = self.get_parameter('l_free').value
        self.l_clamp = self.get_parameter('l_clamp').value
        self.l_enter = self.get_parameter('l_enter').value
        self.l_exit = self.get_parameter('l_exit').value
        self.declare_parameter('tf_wait_max', 0.5)  # scan 等 TF 的最长时间（秒，按 scan 戳差计），超时丢帧
        self.tf_wait_max = self.get_parameter('tf_wait_max').value

        # ---- 栅格初始化：整张图全是 unknown(-1) ----
        self.grid_w = int(self.map_size / self.resolution)
        self.grid_h = int(self.map_size / self.resolution)
        # 原点放在 (-map_size/2, -map_size/2)，让地图以 FAST-LIO 起点（odom 原点）为中心
        self.origin_x = -self.map_size / 2.0
        self.origin_y = -self.map_size / 2.0
        self.grid = np.full((self.grid_h, self.grid_w), -1, dtype=np.int8)
        self.logodds = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)  # 占用证据

        # ---- TF：拿 lidar_link 在 map 帧的位姿 ----
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ---- 订阅 /scan（2D 激光，best effort 是雷达默认 QoS）----
        scan_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.scan_sub = self.create_subscription(
            LaserScan, self.get_parameter('scan_topic').value, self.scan_cb, scan_qos)

        # ---- 发布 /map（latched = transient_local，让后订阅的节点也能拿到）----
        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(OccupancyGrid, '/map', map_qos)

        # 周期发布 /map（周期见 map_publish_period，10-06 起 1Hz）
        self.timer = self.create_timer(
            float(self.get_parameter('map_publish_period').value), self.publish_map)
        # scan 等 TF 的非阻塞队列（见 scan_cb）+ 20Hz 补刷，TF 晚到时不必等下一帧 scan
        self._scan_queue = deque(maxlen=20)
        self.drain_timer = self.create_timer(0.05, self._drain_scans)

        self.get_logger().info(
            f'2D 栅格建图节点启动（{"动态清除开" if self.dynamic_clear else "只增不减"}）')

    def scan_cb(self, scan):
        """每来一帧激光先进等待队列，按到达顺序等到该时刻的 TF 再投进栅格。

        10-05 修：原来这里 lookup_transform(timeout=50ms) 是阻塞等——rclpy 的 can_transform 在
        单线程 executor 里 sleep 忙等，TF 回调根本没机会跑，等多久 buffer 都不会更新，50ms 白等。
        仿真里 TF 戳按 /clock 量化（落后 scan 戳最多 0.1s）→ 实测 81/81 帧全部外插失败、/map 全未知。
        改成非阻塞队列：TF 没到就留在队列里，下帧 scan/定时器再试；比最新帧老 tf_wait_max 秒仍没
        等到就丢（与原「宁丢勿错」一致，只是等待不再阻塞 executor）。"""
        self._scan_queue.append(scan)
        self._drain_scans()

    def _drain_scans(self):
        """按 FIFO 处理队首：TF 可得就投图；不可得且太老就丢，否则停下等（保持证据顺序）。"""
        while self._scan_queue:
            scan = self._scan_queue[0]
            st = rclpy.time.Time.from_msg(scan.header.stamp)
            if self.tf_buffer.can_transform(self.map_frame, scan.header.frame_id, st):
                self._scan_queue.popleft()
                self._integrate(scan)
                continue
            newest = rclpy.time.Time.from_msg(self._scan_queue[-1].header.stamp)
            if (newest - st).nanoseconds / 1e9 > self.tf_wait_max:
                self._scan_queue.popleft()  # 该时刻 TF 迟迟不可得（链路断/未就绪），跳过这帧
                continue
            return

    def _integrate(self, scan):
        """把这一帧投进栅格。"""
        # 1) 拿 lidar 在 map 帧的位姿（位置 + 航向）。必须用 scan 自带时间戳查 TF，绝不能用
        #    Time()（=最新 TF）：CPU 抢占/队列积压时 scan 晚到几十毫秒，最新 TF 已转过一截——
        #    旋转 1.6rad/s 下 100ms = 9° 航向误差，3m 外的墙被挪 ~0.5m，/map 瞬间布满错位障碍；
        #    直线/平移同样的延迟只错 1~2cm 肉眼看不见，这就是"只有旋转才抹图"的原因。
        #    按 scan 戳查 TF 时 tf2 在前后两帧 TF 间插值；该戳的 TF 还没到就等最多 50ms，
        #    再不到丢帧——宁丢勿错（帧晚到也画在正确位姿上，抢占只导致丢帧、不导致错位）。
        #    （等待改由 scan_cb 的非阻塞队列完成，见其注释。）
        try:
            t = self.tf_buffer.lookup_transform(
                self.map_frame, scan.header.frame_id,
                rclpy.time.Time.from_msg(scan.header.stamp))
        except Exception:
            return  # 该时刻 TF 不可得（链路断/未就绪），跳过这帧

        lx = t.transform.translation.x
        ly = t.transform.translation.y
        lz = t.transform.translation.z
        # TF 跳变护栏（见 tf_jump_thresh 参数注释）：疯帧直接丢弃，位置证据一帧都不让它进来
        jump = None if self._last_lidar_xy is None else math.hypot(
            lx - self._last_lidar_xy[0], ly - self._last_lidar_xy[1])
        if abs(lz) > self.tf_jump_thresh or (jump is not None and jump > self.tf_jump_thresh):
            self._tf_skip_count += 1
            if self._tf_skip_count % 50 == 1:
                self.get_logger().warn(
                    f'TF 跳变（jump={"∞" if jump is None else f"{jump:.1f}"}m, z={lz:.1f}），'
                    f'定位疑似发散，丢帧 #{self._tf_skip_count}')
            return
        self._last_lidar_xy = (lx, ly)
        heading = self._yaw_from_quat(t.transform.rotation)

        # 2) 遍历每条光束做 raycasting，先写进本帧的命中/穿过掩码，最后统一结算。
        #    掩码只开雷达周围 range_max 的窗口（光束出不了这个框）：60m 图 = 144 万格，
        #    全图开掩码+结算每帧要扫十几遍整图，窗口内计算量与 20m 图时相同。
        gx = int((lx - self.origin_x) / self.resolution)
        gy = int((ly - self.origin_y) / self.resolution)
        rc = int(scan.range_max / self.resolution) + 2
        x0, x1 = max(0, gx - rc), min(self.grid_w, gx + rc + 1)
        y0, y1 = max(0, gy - rc), min(self.grid_h, gy + rc + 1)
        if x0 >= x1 or y0 >= y1:
            return  # 雷达窗口完全在图外
        self._win = (x0, y0, x1 - x0, y1 - y0)
        hit = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        free = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        angle = scan.angle_min
        for r in scan.ranges:
            if math.isfinite(r) and scan.range_min < r < scan.range_max:
                ex = lx + r * math.cos(heading + angle)
                ey = ly + r * math.sin(heading + angle)
                self.raycast(lx, ly, ex, ey, free, hit)
            angle += scan.angle_increment
        # 切片是视图，_apply_evidence 里的原地赋值直接写回整图
        self._apply_evidence(hit, free, self.grid[y0:y1, x0:x1], self.logodds[y0:y1, x0:x1])

    def raycast(self, x0, y0, x1, y1, free, hit):
        """Bresenham 直线：中间格记进 free 掩码，终点格记进 hit 掩码（掩码是 self._win 窗口坐标）。"""
        wx0, wy0, ww, wh = self._win
        gx0 = int((x0 - self.origin_x) / self.resolution)
        gy0 = int((y0 - self.origin_y) / self.resolution)
        gx1 = int((x1 - self.origin_x) / self.resolution)
        gy1 = int((y1 - self.origin_y) / self.resolution)

        dx = abs(gx1 - gx0)
        dy = abs(gy1 - gy0)
        sx = 1 if gx0 < gx1 else -1
        sy = 1 if gy0 < gy1 else -1
        err = dx - dy
        x, y = gx0, gy0

        while True:
            in_bounds = 0 <= x - wx0 < ww and 0 <= y - wy0 < wh
            if x == gx1 and y == gy1:
                if in_bounds:
                    hit[y - wy0, x - wx0] = True   # 终点 = 障碍证据
                break
            if in_bounds:
                free[y - wy0, x - wx0] = True      # 中间 = 空闲证据
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy

    def _apply_evidence(self, hit, free, grid, logodds):
        """把一帧的命中/穿过证据结算进栅格。

        dynamic_clear=false（默认，只增不减）：单帧命中即占用，占用永不释放；
        未知格被光线穿过 → free，但 free 永远不覆盖已占用格。
        dynamic_clear=true（对数几率 + 迟滞状态机）：
        - 同一格既有命中又有穿过时，命中优先（擦着墙边掠过的光束不算"看穿"了墙格）；
        - 未知格 + 本帧穿过 → 直接 free（保持"扫过即 free"的即时性，frontier 靠它）；
        - 释放只会发生在"光线反复穿过"之后，被遮挡/不再观测的格子维持原状（地图记忆）。
        grid/logodds 是整图在本帧窗口上的视图（与 hit/free 同形状）。
        """
        free_only = free & ~hit
        if not self.dynamic_clear:
            grid[hit] = 100                                  # 命中即占用
            grid[(grid == -1) & free_only] = 0               # 未知 + 穿过 → free
            return

        logodds[hit] += self.l_hit
        logodds[free_only] -= self.l_free
        np.clip(logodds, -self.l_clamp, self.l_clamp, out=logodds)

        occ = grid == 100
        grid[occ & (logodds < self.l_exit)] = 0              # 占用 → 释放
        grid[(~occ) & (logodds > self.l_enter)] = 100        # 未知/free → 占用
        grid[(grid == -1) & free_only] = 0                   # 未知 + 穿过 → free

    def publish_map(self):
        """把当前栅格打包成 OccupancyGrid 发布。"""
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame
        msg.info.resolution = self.resolution
        msg.info.width = self.grid_w
        msg.info.height = self.grid_h
        msg.info.origin.position = Point(x=self.origin_x, y=self.origin_y, z=0.0)
        msg.info.origin.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        msg.data = array.array('b', self.grid.tobytes())   # 144 万格，别用 list 逐个转
        self.map_pub.publish(msg)

    @staticmethod
    def _yaw_from_quat(q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)


def main():
    rclpy.init()
    node = OccupancyGridBuilder()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
