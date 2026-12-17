#!/usr/bin/env python3
"""
frontier 探索节点

思路：
  frontier（前沿）= 地图上"空闲"和"未知"的交界格子。车往 frontier 走，传感器扫到新区域，
  地图扩展，又产生新 frontier。循环下去，直到没有 frontier = 房间看全了。

针对探索时"抽搐 / 撞墙 / 卡住"的改进：
  1. goal 朝向用「车当前朝向」，不要求到达后原地转向（探索只关心位置）
  2. 过滤离车太近的目标（防超调来回抽搐）
  3. 过滤贴着障碍的目标（防撞墙——frontier 常贴着墙/障碍，而麦轮是运动学驱动、碰撞软）
  4. goal 失败后把该点加入黑名单，下次选别的（防反复撞同一个不可达点）
  5. 选点按「信息效用」而不是纯最近：效用 = 簇大小 × exp(-距离/衰减半径)。纯最近会被墙根细条
     frontier 拴住——那些细条物理上扫不到（雷达盲环+墙遮挡），却永远"最近"，10-01 实测车在已扫
     区域来回巡逻、3.9m 外 80 格的大 frontier 一直轮不上。
  6. 黑名单重开间隔按访问次数指数退避（fail_retry_timeout × 2^n）：扫不到的细条即使被重选，
     到达后 frontier 也不会消失，下次重开要等 180s/360s/...，不再每 90s 把车勾回同一个墙角。
  7. 「扫完」的判定看观测增益而不是 frontier 清空：墙根细条和外墙缺口的伪 frontier 永远不会消失
     （雷达物理扫不到/墙外不可达），等 frontier 清空判完成永远等不到。地图 explore_stall_timeout 秒
     没有新增 free 面积就判完成收车（10-01 实测：车在四个墙角无限往返、始终不报完成）。
  8. （已移除的教训）区域承诺——只在焦点 3m 内选点——会把车困死在细条区：墙根细条 90s 重开，
     local 池永远非空，全局逃逸永不触发，5.6m 外 6271 格的大块未知饿死（10-01 第二次实测）。
     跨图跳的真正根因是「飞行中代价取消 → 全局重选翻转」，由第 9 点修复后就不再需要承诺。
  9. 飞行中的代价复查用 goal_cost_abort（≈inscribed）而不是选点的 max_goal_cost：51~90 只是膨胀
     软代价、DWB 能走，用 50 当飞行阈值会把贴墙目标 3s 内全杀——东北角的未扫口袋就是这么永远
     扫不上的（目标代价 58~90 反复被取消，车到不了能看见它的位置）。
  10. 收尾提速：常规选点跳过短于 min_frontier_size（米）的簇（圆车另有有限次补观测），
     不用等停滞超时；「到了但地图没涨」的 frontier 退避指数 +3 快速处死——否则车会沿墙把十几个
     细条逐个开过去各等 6s，一遍好几分钟，每小段还顺手给停滞计时器续命（10-01 第三次实测）。
  11. 落脚点必须踩在 /map 已知 free 格上：全局 costmap track_unknown_space=false 把未知当代价 0，
      U 形/拐角 frontier 的质心（质心≠free 格）能几何性地落在未知区/墙里，只查代价拦不住——目标
      画到地图外、Nav2 判不可达白跑一轮（10-03 实测粉球停在图外）。选点空闲期的等待原因（冷却/
      不可达/等 Nav2）也挂到目标标签上，不再让球无声定格在旧目标。
  12. （10-05）选点改为仿 m-explore-ros2（explore_lite）的 FrontierSearch，替换第 5 点的效用选点：
      从车所在格在 free 区 BFS，只认与车连通的 frontier（墙外/孤岛假 free 长出的不算）；frontier 格=
      「未知且 4 邻域有 free」，8 邻域聚簇；代价 = potential_scale×最近距离(米) − gain_scale×格数×分辨率
      升序，取第一个未拉黑且落脚点可达的；goal 飞行中按 planner_frequency 重选，最优变了就换目标。
      其余护栏（退避黑名单/停滞判完成/看门狗/定位闸/代价复查）原样保留。
  13. （10-06）偏好空旷区：用户反馈"总选到障碍物很密集的地方"。障碍密集处雷达被遮挡，碎出一堆
      近处小 frontier，纯距离+簇长代价下它们最划算，落脚点又是"离质心最近的可达格"=夹缝。改成：
      ① 每格算到最近障碍的距离（封顶 open_radius），frontier 格子的平均值/open_radius = 空旷度 ∈[0,1]，
         代价 += clutter_scale × (1 − 空旷度)；
      ② 落脚点在质心 goal_search_radius 内、与车连通的 free 格里挑「离障碍远 − 0.5×离质心远」最高的。
  14. 仅剩已成功到达且地图增益很小的前沿时，等 residual_confirm_time 秒复核后结束。
      其他常规冷却前沿继续允许重试，保留长距离通勤所需的停滞超时。
  15. 圆车 SLAM 检查短前沿后方是否还有成片未知格。离开附近前可顺路补看。
      每个开口只补观测一次，按被 Nav2 接受的次数限制总量。
"""
import array
import math
from collections import deque, namedtuple
from dataclasses import dataclass

import numpy as np

import rclpy
from geometry_msgs.msg import Point, PolygonStamped, PoseStamped, Quaternion
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from visualization_msgs.msg import Marker, MarkerArray
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty, String
from tf2_ros import Buffer, TransformListener

SUCCEEDED = 4  # nav2 NavigateToPose 的 result.status 成功码

# 一条 frontier：质心 (x, y)、格数 size、离车最近格的距离 min_distance（米）、代价 cost（越小越好）、
# cells=格子的 /map 扁平索引（rviz 画点用）。前三个字段保持 f[0]/f[1]/f[2] 的老用法。
# openness=空旷度 ∈[0,1]（frontier 格子到最近障碍的平均距离 / open_radius，见文件头第 13 点）。
Frontier = namedtuple('Frontier', ['x', 'y', 'size', 'min_distance', 'cost', 'cells', 'openness'])


@dataclass
class Visit:
    x: float
    y: float
    stamp: rclpy.time.Time
    strikes: int = 1
    # 只有确实到达且增益很小的访问才可用于提前结束探索。失败重试次数不能代替这个标记。
    residual_size: int = 0
    arrived_size: int = 0  # 仅 Nav2 确认成功，区分近处已到达和单纯退避


# 圆车直径 35 cm，观测点两侧各留 5 cm。开口至少有同样的宽度才值得验证。
PROBE_WIDTH = .35 + 2 * .05
PROBE_STANDOFF = .40
PROBE_DEPTH = .80
PROBE_MAX_COST = 75  # 允许狭窄通道内的软膨胀，仍须通过独立的已知空地检查


def probe_viewpoint(grid, cells, res):
    """候选开口。在八个方向找一束平行射线，近端为已知空地，远端有足够深的未知区。
    仅用于判断哪里值得看，地图外不计，未知格绝不作为落脚点。
    """
    h, w = grid.shape
    y, x = np.divmod(cells, w)
    best = None
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1),
                   (1, 1), (1, -1), (-1, 1), (-1, -1)):
        step = res * math.hypot(dx, dy)
        back = math.ceil(PROBE_STANDOFF / step)
        k = np.arange(-back, math.ceil(PROBE_DEPTH / step) + 1)
        i = y[:, None] + k * dy
        j = x[:, None] + k * dx
        inside = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        v = grid[i.clip(0, h-1), j.clip(0, w-1)]
        good = inside.all(axis=1) & (v[:, :back] == 0).all(axis=1) & (v[:, back:] < 0).all(axis=1)
        if not good.any():
            continue
        # 射线按垂直于视线的方向排序，断开的缺口不能合并计算宽度。
        lateral = (x * dy - y * dx) * res**2 / step
        ids = np.flatnonzero(good)
        ids = ids[np.argsort(lateral[ids])]
        for band in np.split(ids, np.flatnonzero(np.diff(lateral[ids]) > 1.5*res) + 1):
            width = lateral[band[-1]] - lateral[band[0]] + res
            if width < PROBE_WIDTH or (best and best[0] >= width):
                continue
            mid = band[len(band)//2]
            best = (width, x[mid] - back*dx, y[mid] - back*dy)
    return best


def footprint_known(grid, cx, cy, res):
    """车心以地图左下角为原点、单位为格。圆车含余量的外接方形必须完全在已知空地内。"""
    half = PROBE_WIDTH / (2*res)
    x0, x1 = math.floor(cx-half+1e-6), math.ceil(cx+half-1e-6)
    y0, y1 = math.floor(cy-half+1e-6), math.ceil(cy+half-1e-6)
    h, w = grid.shape
    return 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h and not grid[y0:y1, x0:x1].any()


class FrontierExplorer(Node):
    probe_limit = 0  # 仅圆车 SLAM 入口启用窄口补观测与落脚点占地检查

    def __init__(self):
        #参数设置
        super().__init__('frontier_explorer')

        self.declare_parameter('map_topic', '/map')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('robot_frame', 'base_footprint')
        # ---- 选点（仿 m-explore-ros2 / explore_lite 的 FrontierSearch）----
        self.declare_parameter('min_frontier_size', 0.75)   # 簇长度下限（米，= 格数×分辨率，同 explore_lite）：
        self.declare_parameter('probe_limit', 0)  # 仅圆车 SLAM 入口启用，按被 Nav2 接受的次数计
        self.probe_limit = self.get_parameter('probe_limit').value
        self._probe_sites = []
        self._probing = False
        self.declare_parameter('potential_scale', 3.0)      # 代价 = potential_scale×最近点距离 − gain_scale×簇长度（米）
        self.declare_parameter('gain_scale', 1.0)           # 越小越好。默认值同 explore_lite：3m 距离 ≈ 9m 簇长
        self.declare_parameter('planner_frequency', 0.2)    # goal 飞行中重新选点的频率（Hz，explore_lite 默认 0.15）：
                                                              # 最优 frontier 换了（目标被扫掉/出现更好的）就取消当前 goal 重选
        self.declare_parameter('replan_hysteresis', 1.0)    # 重选换目标的滞回：新 frontier 代价要比当前目标低这么多才换
                                                              # （1.0 ≈ 簇长多 1m 或近 0.33m）。explore_lite 是平滑抢占 goal，
                                                              # 这里换目标要 cancel 停车再发，没有滞回会来回翻转
        self.declare_parameter('open_radius', 1.5)          # 离障碍这么远（米）算完全空旷；空旷度/落脚点打分都封顶在这
        self.declare_parameter('clutter_scale', 4.0)        # 拥挤惩罚：代价 += clutter_scale×(1−空旷度)。4.0≈"多绕 1.3m 换空旷"，
                                                            # 0 = 回到纯 explore_lite 代价
        self.declare_parameter('goal_search_radius', 1.5)   # 落脚点在 frontier 质心这么大半径内挑最空旷的格子（米）
        self.declare_parameter('useless_gain_cells', 50)    # 一个 goal 期间 free 新增低于此值（格）= 无效访问：
                                                              # 车到了、扫了、地图没涨，该 frontier 退避指数 +3 处死
                                                              # （50 格 = 0.125m²，真前沿一扫就是几百格）
        self.declare_parameter('min_frontier_dist', 1.0)    # 过滤离车太近的目标（米）——太近 Nav2 会立刻判到达、车不动
        self.declare_parameter('min_clearance', 1.0)        # 目标点周围无障碍的半径（米）——调大让目标离墙更远，减少贴墙卡死（原 0.8）
        self.declare_parameter('fail_exclude_radius', 0.5)  # 失败目标排除半径（米）
        self.declare_parameter('fail_retry_timeout', 90.0)  # 已访问 frontier 重新开放的基础间隔（秒），避免永久黑名单导致提前"探索完成"
        self.declare_parameter('strike_cap', 5)             # 重开退避指数封顶：实际间隔 = fail_retry_timeout × 2^min(访问次数-1, cap)
                                                             # 封顶 5 ⇒ 最长 90s×32≈48min，对演示等效永久，但不算"永久黑名单"
        self.declare_parameter('residual_confirm_time', 5.0)  # 仅剩已到达的低增益前沿，等 SLAM 更新确认（秒）
        self.declare_parameter('explore_stall_timeout', 120.0)  # 地图连续这么久没有新增 free 面积 → 判定剩余 frontier
                                                                # 全是不可观测残差（墙根盲区/墙外），探索完成（秒）。要大于最长的
                                                                # 无增益通勤（穿已扫区域去远处真前沿）：房间对角 ~10m@0.18m/s≈55s，
                                                                # 取 120s≈2 倍余量。检查挂在 1Hz 进度回调上，一到阈值立刻取消在飞
                                                                # 的伪目标，不再等它跑到站（10-01 实测 5.4m 外 19 格的伪目标拖了
                                                                # 整个停滞期）。
        self.declare_parameter('explore_min_gain_cells', 100)   # free 格子比历史峰值多这么多才算「有观测增益」
                                                                # （100 格 = 0.25m² @5cm 分辨率，滤掉清障/重扫的抖动）
        self.declare_parameter('global_costmap_topic', '/global_costmap/costmap')
        self.declare_parameter('nav_data_timeout', 0.0)   # >0 时要求两张代价地图的位姿心跳保持更新（秒）
        self.declare_parameter('max_goal_cost', 50)        # 目标点在全局代价地图上的代价上限，超过判不可达、跳过
        self.declare_parameter('no_progress_timeout', 12.0)  # 车这么久没前进（位移 < progress_threshold）就判卡住、取消 goal（秒）
        # 原 30s 与 Nav2 progress_checker 的 movement_time_allowance(30s) 撞车：Nav2 先 abort → 清代价地图/spin/backup 一串恢复
        # 动作，车干等半分钟。改成 12s 让 frontier 先于 Nav2 取消、直接换下一个 frontier。0.3m@0.12m/s 只要 2.5s，12s 余量充足。
        self.declare_parameter('progress_threshold', 0.3)    # 位移超过这个距离算「有前进」（米）
        self.declare_parameter('progress_check_period', 1.0) # 每隔多久检查一次车是否在前进（秒）
        # 「差一点点到不了」提前放行：车离目标 < near_goal_dist 且 near_goal_idle 秒没挪动，就视为已到达、换下一个目标。
        # 实测卡住现场：目标代价 50（刚好在 max_goal_cost 边界）、车停在 0.43m 处（xy_goal_tolerance=0.4），DWB 不敢再进 3cm。
        # 360° 激光在 0.5m 处已把该 frontier 扫到了，没必要死等。
        self.declare_parameter('near_goal_dist', 0.6)
        self.declare_parameter('near_goal_idle', 5.0)
        # 目标点在行进中变成高代价（新看见的墙把它盖进膨胀区）就立刻换目标，不用等无进展超时。
        # 连续 goal_cost_strikes 次检查都超过 max_goal_cost 才取消，避免代价地图瞬时抖动误杀。
        self.declare_parameter('goal_cost_strikes', 3)
        self.declare_parameter('goal_cost_abort', 200)   # 飞行中代价复查的取消阈值：目标代价 ≥ 此值（接近 inscribed 253）
                                                          # 才取消。选点的 max_goal_cost=50 没问题，但飞行中 51~90 只是
                                                          # 膨胀软代价、DWB 能走——用 50 当飞行阈值，贴墙目标 3s 内全被杀，
                                                          # 车永远到不了能扫到它的位置（10-01 东北角口袋实测）。
        # 定位发散护栏（10-01 撞墙根因）：FAST-LIO 空扫描时会退化成纯 IMU 积分、位置飞到几十万米
        # 外（实测 -357km），而它和 EKF 都在发 odom->base_footprint——疯 TF 交错混入后，位姿瞬移会被
        # 无进展看门狗当成"车在动"刷新计时（实测 goal 拖 84s 才取消），选点距离也算出 1332m 的鬼数值。
        # 相邻两次取位姿跳变超过该值（米）→ 本次当"没有定位"处理：选点不发、看门狗不刷新。
        self.declare_parameter('tf_jump_thresh', 2.0)
        # 直线距离超过该值的 frontier 不派车：这种车不会有 30m 级直线目标，出现即定位/地图已不可信
        # （实测发散期 1332m/2831m 的"目标"照发不误，车顶着真墙磨）。
        self.declare_parameter('max_goal_dist', 30.0)
        # 定位丢失停车闸（10-01 晚撞墙）：FAST-LIO 中途空扫 21s 发散后 TF 飞到几百米外且**不会自愈**
        # （恢复点云后 IEKF 状态已炸，实测 z=69m 回不来）。跳变护栏把位姿判 None，但无进展看门狗
        # robot None 直接 return 也跟着失效 → Nav2 拿疯定位跑了 130s recovery 循环乱撞。goal 活跃期间
        # 定位连续丢失超过该秒数 → 取消 goal 停车（cancel 后 controller 停、smoother 发零速）。
        self.declare_parameter('pose_loss_cancel_after', 3.0)

        self.map_frame = self.get_parameter('map_frame').value
        self.robot_frame = self.get_parameter('robot_frame').value
        self.min_frontier_size = float(self.get_parameter('min_frontier_size').value)
        self.potential_scale = float(self.get_parameter('potential_scale').value)
        self.gain_scale = float(self.get_parameter('gain_scale').value)
        self.planner_frequency = float(self.get_parameter('planner_frequency').value)
        self.replan_hysteresis = float(self.get_parameter('replan_hysteresis').value)
        self.open_radius = float(self.get_parameter('open_radius').value)
        self.clutter_scale = float(self.get_parameter('clutter_scale').value)
        self.goal_search_radius = float(self.get_parameter('goal_search_radius').value)
        self.useless_gain_cells = self.get_parameter('useless_gain_cells').value
        self.min_frontier_dist = self.get_parameter('min_frontier_dist').value
        self.min_clearance = self.get_parameter('min_clearance').value
        self.fail_exclude_radius = self.get_parameter('fail_exclude_radius').value
        self.fail_retry_timeout = self.get_parameter('fail_retry_timeout').value
        self.strike_cap = self.get_parameter('strike_cap').value
        self.residual_confirm_time = float(self.get_parameter('residual_confirm_time').value)
        self.explore_stall_timeout = self.get_parameter('explore_stall_timeout').value
        self.explore_min_gain_cells = self.get_parameter('explore_min_gain_cells').value
        self.global_costmap_topic = self.get_parameter('global_costmap_topic').value
        self.nav_data_timeout = float(self.get_parameter('nav_data_timeout').value)
        self.max_goal_cost = self.get_parameter('max_goal_cost').value
        self.no_progress_timeout = self.get_parameter('no_progress_timeout').value
        self.progress_threshold = self.get_parameter('progress_threshold').value
        self.progress_check_period = self.get_parameter('progress_check_period').value
        self.near_goal_dist = self.get_parameter('near_goal_dist').value
        self.near_goal_idle = self.get_parameter('near_goal_idle').value
        self.goal_cost_strikes = self.get_parameter('goal_cost_strikes').value
        self.goal_cost_abort = self.get_parameter('goal_cost_abort').value
        self.tf_jump_thresh = self.get_parameter('tf_jump_thresh').value
        self.pose_loss_cancel_after = self.get_parameter('pose_loss_cancel_after').value
        self.max_goal_dist = self.get_parameter('max_goal_dist').value

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        # TF 护栏状态：上一笔"好"位姿（跳变检测基准）+ 连续剔除计数（限频打日志用）
        self._last_good_pose = None
        self._tf_rejects = 0
        self._pose_lost_since = None  # 定位连续丢失的起点时刻（None=定位正常，见 pose_loss_cancel_after）
        # 全退避提示的限频基准（零值=立即打第一条）。clock_type 必须跟节点时钟一致：裸 Time() 是
        # SYSTEM_TIME，use_sim_time 下 now() 是 ROS_TIME，相减直接抛 TypeError 把节点打死（10-05 仿真实测）
        self._all_cooling_log_time = rclpy.time.Time(clock_type=self.get_clock().clock_type)

        self.map_sub = self.create_subscription(
            OccupancyGrid, self.get_parameter('map_topic').value, self.map_cb, 10)

        # 全局代价地图：判断目标点是否真可达。/map 里的 free 不代表 costmap 里没有膨胀障碍——
        # 这正是"车停在目标附近原地迟疑"的根因（目标陷在 0.7m 膨胀半径内，DWB 拒绝驶入）。
        self.costmap = None
        costmap_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST)
        self.costmap_sub = self.create_subscription(
            OccupancyGrid, self.global_costmap_topic, self.costmap_cb, costmap_qos)

        # published_footprint 的时间戳来自代价地图内部的机器人位姿。
        # 外部 /tf 正常而 Nav2 内部缓存冻结时，靠这两个小消息识别停更。
        self._nav_heartbeats = {'local_costmap': None, 'global_costmap': None}
        self._nav_heartbeat_subs = []
        if self.nav_data_timeout > 0.0:
            heartbeat_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
            for name in self._nav_heartbeats:
                def heartbeat_cb(msg, key=name):
                    self._nav_heartbeats[key] = msg.header.stamp
                self._nav_heartbeat_subs.append(self.create_subscription(
                    PolygonStamped, f'/{name}/published_footprint', heartbeat_cb, heartbeat_qos))

        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

        # 选点可视化：发 /frontier_markers，rviz 加 MarkerArray 显示订阅它
        # （只发粉球=选中目标）。
        # QoS 必须 TRANSIENT_LOCAL：rviz 的 MarkerArray 显示默认 durability 也是
        # TRANSIENT_LOCAL，volatile 的 publisher 和它配不上——marker 发了但一个都看不见。
        viz_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST)
        self.viz_pub = self.create_publisher(MarkerArray, '/frontier_markers', viz_qos)
        self._viz_goal = None       # (落脚点 goal, 对应 frontier)，选中/发送时更新
        self._viz_note = ''         # 目标结局（已到达/已取消/失败），显示在标签尾部

        self.goal_active = False
        self.latest_map = None
        self._exploration_done = False   # 停滞判完成后置位，此后不再发任何 goal
        self._peak_free_cells = None     # 历史最大 free 格子数（增益的比较基准）
        self._last_gain_time = None      # 最近一次「有观测增益」的时间
        self.current_goal = None      # 当前正在前往的目标 (x, y)
        self.failed_goals = []        # Visit 列表，按访问次数指数退避
        self._active_visit = None
        self._near_snapshot = None
        self._residual_since = None
        self.goal_handle = None       # 当前 action goal_handle（卡住时取消用）
        self._pending_frontier = None # 正在发送的 goal 对应的原始 frontier 质心，goal 被接受后写入黑名单
        self.goal_timer = None        # 前进检查的周期定时器
        self._last_progress_pose = None  # 上次检测到「有前进」时的车位置 (x, y)
        self._last_progress_time = None  # 上次「有前进」的时间
        self._cancel_requested = False   # 已对当前 goal 发过 cancel，避免每个周期重复发
        self._goal_cost_bad = 0          # 当前目标连续几次检查落在高代价区
        self._goal_start_free = None     # 本 goal 开始时的 free 格子数（结束时算这个 goal 带来多少增益）
        self._last_free_count = None     # 最近一帧地图的 free 格子数（_track_gain 顺手更新）
        self._near_goal_arrived = False  # 本 goal 是否以「差一点到不了、视为已到达」收场（算有效到达）
        self._search_reach = None        # 最近一次 frontier BFS 的「与车连通的 free 格」掩码（按 /map 扁平索引）
        self._search_box = None          # 该掩码对应的搜索盒 (x0, y0, w, h, 整图 W, 整图 H)，整图尺寸对不上就不用
        self._search_clear = None        # 同一搜索盒里每格到最近障碍的距离（格，封顶 open_radius），挑空旷落脚点用
        self._target_cells = None        # 当前在飞目标 frontier 的格子集合（重选时按格子重叠认出"还是同一个"；
                                          # 质心不行——簇被扫掉一截质心就挪 1m+，10-05 实测因此误判换目标）
        self._target_match_r = 20        # 匹配时把目标格子膨胀几格（1m@5cm）：frontier 随扫描整体外推；
                                          # 宁大勿小——误匹配只是多跑完当前目标，漏匹配要停车重选

        # explore_lite 的 planner_frequency：goal 飞行中周期性重选（见 _replan_cb）
        self.replan_timer = None
        if self.planner_frequency > 0.0:
            self.replan_timer = self.create_timer(1.0 / self.planner_frequency, self._replan_cb)

        # 清扫版（slam_cleaning.launch.py）交接用：coverage_cleaner 判定建图结束后发 /exploration_stop，
        # 本节点置完成、取消在飞 goal，此后不再发 goal。否则车一离开，墙根残差 frontier 又变成
        # "离车 >1m"，本节点会发 NavigateToPose 把车从清扫路线上拉走。其他启动文件不发这个话题，行为不变。
        self.stop_sub = self.create_subscription(Empty, '/exploration_stop', self._stop_cb, 1)
        # 探索结束时在 /exploration_done 上发一次结束原因（transient_local，晚订阅也能收到）。
        # 只有置位 _exploration_done 的出口才算结束（停滞判据、剩余全是残差、外部停止）；
        # 普通访问和导航失败的退避仍保留重试机会，单独记录成功到达后的低增益残差。
        # coverage_cleaner 等它再开始清扫：12-11 实测只看"导航空闲 20 s"会在冷却期误判建图结束。
        self.done_pub = self.create_publisher(String, '/exploration_done', viz_qos)
        self._done_published = False
        self._done_reason = ''

        self.get_logger().info('frontier 探索节点启动')

    def _stop_cb(self, _msg):
        if self._exploration_done and self.goal_handle is None:
            return
        self._exploration_done = True
        self._set_viz_note('→ 探索结束（外部停止）')
        if self.goal_handle is not None:
            self._cancel_current_goal('收到 /exploration_stop，探索结束，取消当前 goal')
        else:
            self.get_logger().info('收到 /exploration_stop，探索结束，不再发送 goal')

    # ---- 回调 ----
    def map_cb(self, msg):
        self.latest_map = msg
        if not self._exploration_done:
            self._track_gain(msg)
        if not self.goal_active:
            self._try_explore()
        # 各个结束出口只置位 _exploration_done；这里（每帧地图，约 1 Hz）统一对外广播一次
        if self._exploration_done and not self._done_published:
            self._done_published = True
            self.done_pub.publish(String(data=self._viz_note or '探索完成'))

    def _track_gain(self, msg):
        """记录观测增益：free 格子数比历史峰值多出 explore_min_gain_cells 以上才刷新时间戳。
        只认「新增」不认总量——动态清障会让 free 数量上下抖动，用峰值基准才不会把抖动误判成增益。"""
        now = self.get_clock().now()
        if now.nanoseconds == 0:
            return  # /clock 还没到（use_sim_time 启动期），这时存的 0 会让停滞计时一启动就爆表
        free = int(np.count_nonzero(np.frombuffer(memoryview(msg.data), dtype=np.int8) == 0)) \
            if isinstance(msg.data, array.array) else msg.data.count(0)
        self._last_free_count = free
        if self._peak_free_cells is None:
            self._peak_free_cells = free
            self._last_gain_time = now
            return
        if free >= self._peak_free_cells + self.explore_min_gain_cells:
            self._peak_free_cells = free
            self._last_gain_time = now
            self._residual_since = None

    def _check_stall_done(self):
        """停滞判完成（见文件头第 7 点）。_try_explore（空闲期）和 _progress_check_cb（goal 进行中，
        1Hz）都调它——后者保证车正横穿地图去一个伪目标时，一到阈值立刻取消收车，不用等它跑完。"""
        if self._exploration_done:
            return True
        if self._last_gain_time is None:
            return False
        stall = (self.get_clock().now() - self._last_gain_time).nanoseconds / 1e9
        if stall <= self.explore_stall_timeout:
            return False
        self._exploration_done = True
        reason = f'地图 {stall:.0f}s 无显著空闲面积增益，停止探索'
        if self.goal_handle is not None:
            self._cancel_current_goal(reason + '，取消当前 goal')
        else:
            self.get_logger().warn(reason)
        self._set_viz_note('→ 探索完成（停滞判据）')
        return True

    def costmap_cb(self, msg):
        self.costmap = msg

    def _navigation_data_problem(self):
        """返回 Nav2 内部位姿心跳异常的原因；空字符串表示无需等待。"""
        if self.nav_data_timeout <= 0.0:
            return ''
        now = self.get_clock().now()
        for name, stamp in self._nav_heartbeats.items():
            if stamp is None:
                return f'等待 {name} 位姿心跳'
            age = (now - rclpy.time.Time.from_msg(
                stamp, clock_type=now.clock_type)).nanoseconds / 1e9
            if age > self.nav_data_timeout or age < -0.5:
                return f'{name} 位姿心跳过期（时间差 {age:.1f}s）'
        return ''

    def _try_explore(self):
        if self.latest_map is None:
            return
        if self._exploration_done:
            return
        # use_sim_time 下 /clock 还没收到时 now()=0：这时发的 goal 时间戳是 0、进度计时基准也是 0，
        # 等 /clock 一到就会误判「N 秒没前进」立刻取消 goal（实测报过"120s 内没有前进"）。等时钟有效再探索。
        if self.get_clock().now().nanoseconds == 0:
            return
        problem = self._navigation_data_problem()
        if problem:
            self._residual_since = None
            self._set_viz_note('→ ' + problem)
            self.get_logger().warn(problem + '，暂不发送目标', throttle_duration_sec=5.0)
            return
        # 停滞判完成：墙根细条/外墙缺口的伪 frontier 永远不会消失，车会为它们无限往返。地图长时间
        # 没有新增 free 面积，说明剩下的全是这种扫不到的残差——判完成、收车、别再发 goal。
        if self._check_stall_done():
            return
        robot = self._get_robot_pose()
        if robot is None:
            self._residual_since = None
            return

        frontiers = self._find_frontiers(self.latest_map, robot)
        if self._search_reach is None:  # 地图无 free 或位姿越界，不能将搜索失败当成已探完
            self._residual_since = None
            return
        res = self.latest_map.info.resolution
        candidates = [f for f in frontiers if f.size * res >= self.min_frontier_size]
        if self.probe_limit <= 0 and frontiers and not candidates:
            # 非圆车保留原来的短前沿收尾行为。
            self._exploration_done = True
            self.get_logger().info(f'剩余 frontier 全部短于 {self.min_frontier_size}m，探索完成')
            self._set_viz_note('→ 探索完成（剩余均为残差）')
            return
        # 先选常规目标。附近的补观测明显更近时，先看完再离开，避免收尾时横穿全屋。
        residual = all(self._confirmed_residual(f, robot) for f in candidates)
        picked = None if residual else self._select(candidates, robot)
        self._probing = False
        if len(self._probe_sites) < self.probe_limit:
            probe = self._select_probe(frontiers, robot)
            if probe and (picked is None or self._probe_nearby(robot, probe[1], picked[1])):
                picked = probe
                self._probing = True
        # 普通前沿若只剩已成功访问、且即使冷却结束也因太近而不会再派车的目标，
        # 可以在栅格连续稳定后收尾。新开口、导航失败和单纯冷却仍须保留重试机会。
        near = (picked is None and not residual and self.probe_limit > 0
                and all(self._confirmed_residual(f, robot) or self._arrived_nearby(f, robot)
                        for f in candidates))
        snapshot = None
        if near:
            m = self.latest_map
            snapshot = (m.info.width, m.info.height, m.info.resolution, m.info.origin,
                        bytes(m.data) if isinstance(m.data, array.array) else tuple(m.data))
        if self._near_snapshot != snapshot:
            self._residual_since = None
            self._near_snapshot = snapshot
        if picked is None and (residual or near) and (self.failed_goals or frontiers):
            self._confirm_completion(len(candidates), near)
            return
        self._residual_since = None
        if picked is None:
            return
        goal_f, goal = picked
        # Nav2 还没起来就先不发，等下一帧 /map 再试（launch 里 frontier 和 Nav2 同时启动，
        # Nav2 lifecycle 要几秒到十几秒）。以前这里是先把 frontier 拉黑、再发现 server 不可用，
        # 启动期间每帧 /map 白烧一个 frontier，几轮就把黑名单填满 → 一启动就报「所有 frontier 都访问过了，探索完成」。
        if not self.nav_client.server_is_ready():
            self.get_logger().info('navigate_to_pose action server 还没就绪，等 Nav2 启动...',
                                   throttle_duration_sec=5.0)
            self._set_viz_note('→ 等 Nav2 action server 就绪')
            return
        self.get_logger().info(
            f'选择 frontier 目标: ({goal[0]:.2f}, {goal[1]:.2f}), 距离 {self._dist(goal, robot):.2f}m, '
            f'簇大小 {goal_f.size}, 空旷度 {goal_f.openness:.2f}, 代价 {goal_f.cost:.2f}, '
            f'前沿 ({goal_f.x:.2f},{goal_f.y:.2f}) 长 {goal_f.size*res:.2f}m, '
            f'落点代价 {self._costmap_cost(*goal)}, 补观测={self._probing}')
        self._viz_goal = (goal, goal_f)
        self._viz_note = ''
        self._target_cells = set(goal_f.cells)
        self._publish_markers()
        self._send_goal(goal[0], goal[1], robot[2], goal_f)

    def _probe_nearby(self, robot, view, ordinary):
        """仅比较附近已知通道的四邻域路程，不替代 Nav2 规划。隔墙的近点不能按直线插队。"""
        grid, cost = self.latest_map, self.costmap
        limit = 5.5  # 四邻域距离包括横纵两段，限制在附近房间尺度
        if cost is None or self._dist(robot, view) > limit:
            return False
        step, origin = grid.info.resolution, grid.info.origin.position
        h, w = grid.info.height, grid.info.width

        def cell(pt):
            return math.floor((pt[1]-origin.y)/step), math.floor((pt[0]-origin.x)/step)

        # 两张图原点和更新时刻可能不同。全局代价图还可能把未知标为 0。
        c = cost.info
        if c.resolution <= 0 or not c.width or not c.height:
            return False
        x = origin.x + (np.arange(w)+.5)*step
        y = origin.y + (np.arange(h)+.5)*step
        ix = np.floor((x-c.origin.position.x)/c.resolution).astype(int)
        iy = np.floor((y-c.origin.position.y)/c.resolution).astype(int)
        valid_x = (ix >= 0) & (ix < c.width)
        valid_y = (iy >= 0) & (iy < c.height)
        values = np.asarray(cost.data, dtype=np.int8).reshape(c.height, c.width)
        known = np.asarray(grid.data, dtype=np.int8).reshape(h, w) == 0
        layer = np.full((h, w), -1, np.int8)
        layer[np.ix_(valid_y, valid_x)] = values[np.ix_(iy[valid_y], ix[valid_x])]
        free = known & (layer >= 0) & (layer <= PROBE_MAX_COST)
        start, dest, other = cell(robot), cell(view), cell(ordinary)
        if any(not (0 <= i < h and 0 <= j < w and free[i, j]) for i, j in (start, dest, other)):
            return False
        # 只在补观测路程不超过上限，且比普通目标至少近一个带余量的车宽时优先。
        q = deque([(start, 0)])
        free[start] = False
        distance = None
        while q:
            pt, n = q.popleft()
            if distance is None and n*step > limit + 1e-6:
                break
            if distance is not None and (n-distance)*step >= PROBE_WIDTH:
                return True
            if pt == other:
                return False
            if pt == dest:
                distance = n
            i, j = pt
            for a, b in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
                if 0 <= a < h and 0 <= b < w and free[a, b]:
                    free[a, b] = False
                    q.append(((a, b), n+1))
        return distance is not None

    def _select_probe(self, frontiers, robot):
        """圆车短前沿补观测。只允许已知连通空地，不能退到遮挡后的远点。"""
        m = self.latest_map
        res = m.info.resolution
        grid = np.asarray(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
        for f in frontiers:
            if not (PROBE_WIDTH <= f.size * res < self.min_frontier_size):
                continue
            if (self._dist(f, robot) > self.max_goal_dist or self._cooling_visit(f)
                    or any(self._dist(f, p) < self.fail_exclude_radius for p in self._probe_sites)):
                continue
            view = probe_viewpoint(grid, f.cells, res)
            if view is None:
                continue
            _, cx, cy = view
            # 只在最佳观测位置附近微调。允许软膨胀代价，拒绝未知、越界和高代价。
            for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                x, y = int(cx+dx), int(cy+dy)
                if not footprint_known(grid, x+.5, y+.5, res) or not self._connected_free(x, y):
                    continue
                g = (m.info.origin.position.x + (x+.5)*res, m.info.origin.position.y + (y+.5)*res)
                cost = self._costmap_cost(*g)
                if cost is None or not 0 <= cost <= PROBE_MAX_COST:
                    continue
                if .35 <= self._dist(g, robot) <= self.max_goal_dist:
                    return f, g
        return None

    def _confirmed_residual(self, frontier, robot):
        visit = self._cooling_visit(frontier)
        return (visit is not None and visit.residual_size > 0
                and self._dist(frontier, robot) <= self.max_goal_dist)

    def _arrived_nearby(self, frontier, robot):
        if self._dist(frontier, robot) >= self.min_frontier_dist:
            return False
        visit = self._cooling_visit(frontier)
        return (visit is not None and visit.arrived_size > 0
                and frontier.size <= visit.arrived_size + 2
                and math.hypot(frontier.x-visit.x, frontier.y-visit.y)
                <= 3 * self.latest_map.info.resolution)

    def _confirm_completion(self, count, near=False):
        """导航空闲时由地图回调复核，给末次到达后的延迟观测留出时间。"""
        now = self.get_clock().now()
        reason = f'仅剩 {count} 个已到达的低增益前沿' if count else '无可派发的探索前沿'
        if near:
            reason = f'仅剩 {count} 个已到达的近处或低增益前沿'
        if self._residual_since is None:
            self._residual_since = now
            self.get_logger().info(f'{reason}，等待 {self.residual_confirm_time:g}s 地图更新确认')
            return
        elapsed = (now - self._residual_since).nanoseconds / 1e9
        if elapsed >= self.residual_confirm_time:
            self._exploration_done = True
            self.get_logger().info(f'{reason}，地图稳定 {elapsed:.1f}s，探索完成')
            self._set_viz_note(f'→ 探索完成（{reason}）')

    def _select(self, frontiers, robot, keep=None, quiet=False):
        """按 explore_lite 的方式选目标：frontiers 已按代价升序，取第一个「未拉黑 + 离车够远 +
        落脚点可达」的。返回 (frontier, 落脚点) 或 None。
        keep=当前在飞目标对应的 Frontier：它在 goal 被接受时就进了黑名单，重选时要豁免它，否则永远"有更好的"。
        quiet=True 用于飞行中重选：不打空闲期日志、不改目标标签。"""
        # 定位可疑护栏：发散期的鬼 frontier 直线距离能到千米级（10-01 实测 1332m/2831m 还照发），
        # 派出去车只会顶着真墙磨。全被滤掉说明定位还没恢复——本轮不选目标，下轮再试，不误判完成。
        near = [f for f in frontiers if self._dist(f, robot) <= self.max_goal_dist]
        if len(near) < len(frontiers) and not quiet:
            self.get_logger().warn(
                f'{len(frontiers) - len(near)} 个 frontier 距离 >{self.max_goal_dist}m（定位/地图可疑），已跳过')
        if not near:
            return None

        def is_kept(f):
            return f is keep

        # 排除失败/访问过的（explore_lite 的 goalOnBlacklist；这里是带指数退避的冷却黑名单）
        usable = [f for f in near if is_kept(f) or self._cooling_visit(f) is None]
        if not usable:
            if quiet:
                return None
            # 单纯冷却不触发完成，导航失败、正常增益和未确认的目标仍需重试。
            self._set_viz_note(f'→ {len(near)} 个候选全在退避冷却，等重开')
            now = self.get_clock().now()
            if (now - self._all_cooling_log_time).nanoseconds > 1e10:  # 10s 一条
                self._all_cooling_log_time = now
                self.get_logger().info(
                    f'剩余 {len(near)} 个 frontier 在冷却中，仍有目标需重试'
                    f'（{self.fail_retry_timeout}s×2^n 退避；持续无增益由停滞判据收口）')
            return None

        # 只考虑离车足够远（≥min_frontier_dist）的 frontier；太近的会让车原地打转，直接忽略。
        far = [f for f in usable if self._dist(f, robot) >= self.min_frontier_dist]
        if not far:
            if not quiet:
                self.get_logger().info(
                    f'剩余 frontier 都离车 <{self.min_frontier_dist}m，等下一帧选点',
                    throttle_duration_sec=10.0)
            return None
        # 按代价升序逐个试：质心（explore_lite 的目标点）先退到与车连通的 free 内部得到落脚点，
        # 再按全局代价地图判可达。代价过高（落在障碍/膨胀里）说明那是墙、DWB 到不了，换下一个。
        for f in far:
            g = self._pick_open_goal(f) or self._retreat_to_free(f.x, f.y, self.latest_map)
            if self._reachable(g[0], g[1]):
                return (f, g)
        if not quiet:
            self.get_logger().info(
                f'剩余 {len(far)} 个 frontier 都落在代价地图高代价区（墙/膨胀内），无可达目标，等下一帧选点',
                throttle_duration_sec=10.0)
            self._set_viz_note(f'→ {len(far)} 个候选均不可达，等下一帧选点')
        return None

    # ---- frontier 查找（仿 m-explore-ros2 frontier_search.cpp 的 FrontierSearch::searchFrom）----
    def _find_frontiers(self, map_msg, robot):
        """从车所在位置做 BFS，返回与车连通的 frontier 簇（Frontier 列表，按代价升序）。

        与 explore_lite 一致：
          * 起点 = 离车最近的 free 格（车脚下常是雷达盲环里的未知格）；
          * 外层 BFS 走 4 邻域、只往「不比当前格更占」的格子扩（起点 free 时 = 只在 free 区扩），
            碰到「未知、未标记、4 邻域有 free」的格子就以它为种子长一个 frontier；
          * frontier 内部按 8 邻域聚簇，记质心、格数、离车最近格的距离；
          * 代价 = (potential_scale × min_distance − gain_scale × size) × resolution。
        和旧的全图扫描相比，墙外/孤岛假 free 长出来的 frontier 车根本到不了，这里天然不会出现。
        顺带把 BFS 访问过的 free 格存成 _search_reach，给落脚点搜索判连通用。
        """
        self._search_reach = None
        W = map_msg.info.width
        H = map_msg.info.height
        res = map_msg.info.resolution
        ox = map_msg.info.origin.position.x
        oy = map_msg.info.origin.position.y
        full = np.frombuffer(memoryview(map_msg.data), dtype=np.int8).reshape(H, W) \
            if isinstance(map_msg.data, array.array) else np.asarray(map_msg.data, dtype=np.int8).reshape(H, W)

        rx = int(math.floor((robot[0] - ox) / res))
        ry = int(math.floor((robot[1] - oy) / res))
        if not (0 <= rx < W and 0 <= ry < H):
            self.get_logger().error('车在 /map 范围外，无法搜索 frontier', throttle_duration_sec=5.0)
            return []

        # 只在「已知格 + 车」的包围盒（外扩 1 格）里搜：frontier 必挨着 free，盒外不可能有。
        # 60m 图 = 144 万格，整图转 list/BFS 太重；裁剪后计算量只跟已建图面积有关。
        ky, kx = np.nonzero(full >= 0)
        if kx.size == 0:
            self.get_logger().warn('/map 里还没有 free 格，跳过 frontier 搜索', throttle_duration_sec=5.0)
            return []
        bx0 = max(0, min(int(kx.min()), rx) - 1)
        bx1 = min(W, max(int(kx.max()), rx) + 2)
        by0 = max(0, min(int(ky.min()), ry) - 1)
        by1 = min(H, max(int(ky.max()), ry) + 2)
        grid = full[by0:by1, bx0:bx1].astype(np.int16)
        h, w = grid.shape
        n = w * h
        rx -= bx0
        ry -= by0
        ox += bx0 * res
        oy += by0 * res

        free = grid == 0
        unknown = grid < 0
        # 「未知且 4 邻域有 free」= explore_lite 的 isNewFrontierCell（去掉"未标记"这一条，BFS 里再判）
        free_n4 = np.zeros_like(free)
        free_n4[1:, :] |= free[:-1, :]
        free_n4[:-1, :] |= free[1:, :]
        free_n4[:, 1:] |= free[:, :-1]
        free_n4[:, :-1] |= free[:, 1:]
        cand = (unknown & free_n4).ravel().tolist()
        # 占用程度排序 free(0) < occupied(1..100) < unknown(255)，对应 costmap 里 FREE < LETHAL < NO_INFORMATION，
        # 用来复刻 explore_lite 的 "map[nbr] <= map[idx]" 下降搜索。
        rank = np.where(unknown, 255, grid).ravel().tolist()

        # 起点：最近的 free 格（explore_lite 的 nearestCell），找不到就从车所在格开始
        pos = ry * w + rx
        start = pos
        if not free.ravel()[pos]:
            fy, fx = np.nonzero(free)
            if fx.size:
                k = int(np.argmin((fx - rx) ** 2 + (fy - ry) ** 2))
                start = int(fy[k]) * w + int(fx[k])
            else:
                # explore_lite 此时从车所在未知格起搜，下降搜索会灌满整张图（16 万格纯 Python
                # 实测吃 35% CPU）却不可能找到 frontier（frontier 必须挨着 free）——直接返回空。
                self.get_logger().warn('/map 里还没有 free 格，跳过 frontier 搜索',
                                       throttle_duration_sec=5.0)
                return []

        def nhood4(i):
            x = i % w
            out = []
            if x > 0:
                out.append(i - 1)
            if x < w - 1:
                out.append(i + 1)
            if i >= w:
                out.append(i - w)
            if i < n - w:
                out.append(i + w)
            return out

        def nhood8(i):
            out = nhood4(i)
            x = i % w
            if x > 0 and i >= w:
                out.append(i - 1 - w)
            if x > 0 and i < n - w:
                out.append(i - 1 + w)
            if x < w - 1 and i >= w:
                out.append(i + 1 - w)
            if x < w - 1 and i < n - w:
                out.append(i + 1 + w)
            return out

        visited = bytearray(n)
        fflag = bytearray(n)
        reach = bytearray(n)
        visited[start] = 1
        bfs = deque([start])
        clusters = []
        while bfs:
            idx = bfs.popleft()
            if rank[idx] == 0:
                reach[idx] = 1
            for nbr in nhood4(idx):
                if rank[nbr] <= rank[idx] and not visited[nbr]:
                    visited[nbr] = 1
                    bfs.append(nbr)
                elif cand[nbr] and not fflag[nbr]:
                    # buildNewFrontier：从种子格按 8 邻域把整条 frontier 长出来
                    fflag[nbr] = 1
                    cells = [nbr]
                    q = deque([nbr])
                    while q:
                        c = q.popleft()
                        for m in nhood8(c):
                            if cand[m] and not fflag[m]:
                                fflag[m] = 1
                                cells.append(m)
                                q.append(m)
                    clusters.append(cells)

        self._search_reach = reach
        self._search_box = (bx0, by0, w, h, W, H)
        clear = self._clearance(grid >= 50)
        self._search_clear = clear
        clear_flat = clear.ravel()
        open_cells = max(1.0, self.open_radius / res)

        frontiers = []
        for cells in clusters:
            arr = np.asarray(cells)
            cx = arr % w
            cy = arr // w
            wx = ox + (cx + 0.5) * res
            wy = oy + (cy + 0.5) * res
            min_d = float(np.min(np.hypot(wx - robot[0], wy - robot[1])))
            size = len(cells)
            # min_d 已是米；只有格数 size 需要乘分辨率转换成米。
            # 距离重复乘 res 会在 5cm 栅格上把远目标的距离惩罚缩小 20 倍。
            cost = self.potential_scale * min_d - self.gain_scale * size * res
            # 拥挤惩罚（文件头第 13 点）：frontier 格子离障碍越近，越可能是障碍堆里被遮挡碎出来的
            openness = min(1.0, float(clear_flat[arr].mean()) / open_cells)
            cost += self.clutter_scale * (1.0 - openness)
            full_idx = ((cy + by0) * W + (cx + bx0)).tolist()  # 对外一律用整图扁平索引
            frontiers.append(Frontier(float(wx.mean()), float(wy.mean()), size, min_d, cost, full_idx,
                                      openness))
        frontiers.sort(key=lambda f: f.cost)
        return frontiers

    def _clearance(self, occ):
        """每格到最近障碍格的距离（格，8 邻域棋盘距离，封顶 open_radius）。逐层膨胀障碍掩码，
        层数 = open_radius/res（默认 30），只在裁剪后的搜索盒里做，不依赖 scipy/cv2（S100 未必有）。
        未知格不算障碍——否则 frontier 本身紧挨未知，空旷度永远是 0。"""
        cap = max(1, int(round(self.open_radius / self.latest_map.info.resolution))) \
            if self.latest_map is not None else 30
        h, w = occ.shape
        dist = np.full((h, w), cap, dtype=np.float32)
        cur = occ.copy()
        dist[cur] = 0.0
        for k in range(1, cap):
            nxt = cur.copy()
            nxt[1:, :] |= cur[:-1, :]
            nxt[:-1, :] |= cur[1:, :]
            nxt[:, 1:] |= cur[:, :-1]
            nxt[:, :-1] |= cur[:, 1:]
            nxt[1:, 1:] |= cur[:-1, :-1]
            nxt[1:, :-1] |= cur[:-1, 1:]
            nxt[:-1, 1:] |= cur[1:, :-1]
            nxt[:-1, :-1] |= cur[1:, 1:]
            new = nxt & ~cur
            if not new.any():
                break
            dist[new] = float(k)
            cur = nxt
        return dist

    def _pick_open_goal(self, f):
        """在 frontier 质心 goal_search_radius 内、与车连通的 free 格里挑落脚点：
        打分 = 离障碍距离 − 0.5×离质心距离（米），从高到低逐个过 _reachable（代价地图）。
        旧的 _retreat_to_free 取"离质心最近的可达格"，frontier 在障碍堆里时落脚点就落在夹缝里。
        没有搜索结果（或地图尺寸变了）返回 None，由调用方退回旧逻辑。"""
        m = self.latest_map
        if self._search_reach is None or self._search_clear is None or m is None:
            return None
        bx0, by0, w, h, W, H = self._search_box
        if (W, H) != (m.info.width, m.info.height):
            return None
        res = m.info.resolution
        ox = m.info.origin.position.x + bx0 * res
        oy = m.info.origin.position.y + by0 * res
        r = max(1, int(self.goal_search_radius / res))
        cx = int((f.x - ox) / res)
        cy = int((f.y - oy) / res)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        if x0 >= x1 or y0 >= y1:
            return None
        reach = np.frombuffer(self._search_reach, dtype=np.uint8).reshape(h, w)[y0:y1, x0:x1]
        clear = self._search_clear[y0:y1, x0:x1]
        yy, xx = np.nonzero(reach)
        if xx.size == 0:
            return None
        gx = xx + x0
        gy = yy + y0
        d = np.hypot(gx - cx, gy - cy) * res
        ok = d <= self.goal_search_radius
        gx, gy, d = gx[ok], gy[ok], d[ok]
        score = clear[yy[ok], xx[ok]] * res - 0.5 * d
        for k in np.argsort(-score)[:200]:  # 前 200 个都过不了代价闸，基本就是没有了
            wx = ox + (gx[k] + 0.5) * res
            wy = oy + (gy[k] + 0.5) * res
            if self._reachable(wx, wy):
                return (float(wx), float(wy))
        return None

    def _connected_free(self, gx, gy):
        """(gx, gy) 是否在最近一次 frontier BFS 走到过的 free 区里（与车连通）。
        没有搜索结果或地图尺寸变了就不做这层限制。"""
        m = self.latest_map
        if self._search_reach is None:
            return True
        bx0, by0, w, h, W, H = self._search_box
        if (W, H) != (m.info.width, m.info.height):
            return True
        x, y = gx - bx0, gy - by0
        if not (0 <= x < w and 0 <= y < h):
            return False  # 搜索盒外 = 未知区，不可能与车连通
        return bool(self._search_reach[y * w + x])

    def _near_obstacle(self, x, y, map_msg):
        """目标点周围 min_clearance 半径内是否有障碍（有则不选，防撞墙）。"""
        res = map_msg.info.resolution
        gx = int((x - map_msg.info.origin.position.x) / res)
        gy = int((y - map_msg.info.origin.position.y) / res)
        r = max(1, int(self.min_clearance / res))
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < map_msg.info.width and 0 <= ny < map_msg.info.height:
                    if map_msg.data[ny * map_msg.info.width + nx] == 100:
                        return True
        return False

    def _costmap_cost(self, x, y):
        """返回全局代价地图上 (x,y) 的代价；costmap 未收到或点在地图外返回 None。"""
        if self.costmap is None:
            return None
        m = self.costmap
        res = m.info.resolution
        gx = math.floor((x - m.info.origin.position.x) / res)
        gy = math.floor((y - m.info.origin.position.y) / res)
        if 0 <= gx < m.info.width and 0 <= gy < m.info.height:
            return m.data[gy * m.info.width + gx]
        return None

    def _reachable(self, x, y):
        """目标点是否可达：先要求踩在 /map 的已知 free 格上（图内 + data==0），再查全局代价地图代价。
        全局 costmap track_unknown_space=false，未知格代价是 0——只查代价时，U 形/拐角 frontier 的
        质心（质心≠free 格，能几何性地落在未知区/墙里）会被当畅通放行，目标画到地图外、Nav2 到不了，
        白跑一轮看门狗取消（10-03 实测粉球停在图外）。圆车缺代价时不派车，非补观测模式保留原来的贴障碍检查。"""
        if self.latest_map is None:
            return False
        m = self.latest_map
        res = m.info.resolution
        cx = (x - m.info.origin.position.x) / res
        cy = (y - m.info.origin.position.y) / res
        gx, gy = math.floor(cx), math.floor(cy)
        if not (0 <= gx < m.info.width and 0 <= gy < m.info.height):
            return False  # 图外
        if m.data[gy * m.info.width + gx] != 0:
            return False  # 未知(-1)/占用(100)：落脚点必须是已知 free 格
        if not self._connected_free(gx, gy):
            return False  # free 但和车不连通（墙外/孤岛），frontier BFS 都走不到，Nav2 更到不了
        if self.probe_limit > 0:
            # 代价地图可能把未知当空地。常规选点和退回搜索也不能使车身跨进未知区。
            grid = np.asarray(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
            if not footprint_known(grid, cx, cy, res):
                return False
        c = self._costmap_cost(x, y)
        if c is None:
            return self.probe_limit <= 0 and not self._near_obstacle(x, y, m)
        return 0 <= c <= self.max_goal_cost

    def _retreat_to_free(self, x, y, map_msg):
        """在 frontier 附近找一个真正可达的落脚点。

        旧逻辑按「最近非 free 邻域的反方向」固定退 min_clearance，会把本来就可达的
        frontier 质心（free 且低代价）推到另一堵墙/膨胀区里，也会漏掉真正可去的近邻 free 格——
        这正是「地图没扫完就报探索结束」的根因之一。这里改成：原点本身可达就直接用；
        否则在 /map 的 free 格子里按环向外搜索，返回最近的一个在全局代价地图里低代价（可达）的格子。
        """
        if self._reachable(x, y):
            return (x, y)

        res = map_msg.info.resolution
        ox = map_msg.info.origin.position.x
        oy = map_msg.info.origin.position.y
        w = map_msg.info.width
        h = map_msg.info.height
        gx = int((x - ox) / res)
        gy = int((y - oy) / res)

        max_r = max(1, int(3.0 / res))  # 最多搜 3m 半径
        for r in range(1, max_r + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < w and 0 <= ny < h and map_msg.data[ny * w + nx] == 0:
                        wx = ox + (nx + 0.5) * res
                        wy = oy + (ny + 0.5) * res
                        if self._reachable(wx, wy):
                            return (wx, wy)
        return (x, y)  # 附近找不到可达 free 格，返回原点（外层 _reachable 会判不可达并跳过）

    def _cooling_visit(self, frontier):
        now = self.get_clock().now()
        for visit in self.failed_goals:
            distance = math.hypot(frontier.x - visit.x, frontier.y - visit.y)
            if distance >= self.fail_exclude_radius:
                continue
            # 遮挡解除后附近可能出现新前沿，不能沿用旧残差的长退避或提前结束。
            if visit.residual_size and (frontier.size > visit.residual_size + 2 or
                                        distance > 3 * self.latest_map.info.resolution):
                continue
            timeout = self.fail_retry_timeout * (2 ** min(visit.strikes - 1, self.strike_cap))
            if (now - visit.stamp).nanoseconds / 1e9 <= timeout:
                return visit
        return None

    # ---- rviz 可视化 ----
    def _publish_markers(self):
        """把选中的目标落脚点发到 /frontier_markers（粉球）。其余候选/黑名单/frontier
        格子/连线/标签按用户要求不再显示。每次先 DELETEALL 再重建，不残留上一个目标。"""
        if self._viz_goal is None:
            return
        goal, _ = self._viz_goal
        now = self.get_clock().now().to_msg()

        arr = MarkerArray()
        wipe = Marker()
        wipe.header.frame_id = self.map_frame
        wipe.header.stamp = now
        wipe.action = Marker.DELETEALL
        arr.markers.append(wipe)
        if self._exploration_done:
            self._viz_goal = None
            self.viz_pub.publish(arr)
            return

        m = Marker()
        m.header.frame_id = self.map_frame
        m.header.stamp = now
        m.ns, m.id, m.type = 'frontier_goal', 1, Marker.SPHERE
        m.pose.position.x = goal[0]
        m.pose.position.y = goal[1]
        m.pose.position.z = 0.05
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.30
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.15, 0.7, 0.95
        arr.markers.append(m)

        self.viz_pub.publish(arr)

    def _set_viz_note(self, note):
        """记录状态用于交接，探索完成时在 RViz 中清除旧目标。"""
        if note == self._viz_note:
            return
        self._viz_note = note
        self._publish_markers()

    # ---- 车当前位置 ----
    def _get_robot_pose(self):
        """返回 (x, y, yaw)，TF 拿不到或位姿跳变（定位发散）时返回 None。"""
        try:
            t = self.tf_buffer.lookup_transform(
                self.map_frame, self.robot_frame, rclpy.time.Time())
            x = t.transform.translation.x
            y = t.transform.translation.y
            z = t.transform.translation.z
            q = t.transform.rotation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            # 跳变护栏（见 tf_jump_thresh 参数注释）：剔除的读数不更新基准——
            # 否则疯值一旦成了基准，后面恢复正常的位姿反而会被当成"跳变"永久锁死。
            jump = None if self._last_good_pose is None else math.hypot(
                x - self._last_good_pose[0], y - self._last_good_pose[1])
            if abs(z) > 1.0 or (jump is not None and jump > self.tf_jump_thresh):
                self._tf_rejects += 1
                if self._tf_rejects % 20 == 1:
                    self.get_logger().warn(
                        f'位姿跳变（jump={"∞" if jump is None else f"{jump:.1f}"}m, z={z:.1f}），'
                        f'定位疑似发散，本次当无定位处理 #{self._tf_rejects}')
                return None
            self._last_good_pose = (x, y, yaw)
            return (x, y, yaw)
        except Exception:
            return None

    # ---- 发 goal ----
    def _send_goal(self, x, y, yaw, frontier):
        """frontier 是原始 frontier 质心 (x, y)，goal 被接受后才拉黑（用原始点，别用退过的点，否则排除匹配不上）。"""
        self._pending_frontier = frontier
        self._near_goal_arrived = False
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = self.map_frame
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position = Point(x=x, y=y, z=0.0)
        # 朝向用当前朝向，避免到达后原地转对齐
        goal.pose.pose.orientation = Quaternion(
            x=0.0, y=0.0, z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0))

        self.current_goal = (x, y)
        self.goal_active = True
        future = self.nav_client.send_goal_async(goal)
        future.add_done_callback(self._goal_response_cb)

    def _goal_response_cb(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            # Nav2 bringup 期间 server 已存在但 lifecycle 未 active 也会拒绝——不拉黑，下帧 /map 重试
            self.get_logger().info('goal 被拒绝（Nav2 可能还没 active），下次重试')
            self._set_viz_note('→ goal 被拒（Nav2 未 active），重试中')
            self.goal_active = False
            return
        self.goal_handle = goal_handle
        if self._probing:
            self._probe_sites.append(self._pending_frontier[:2])
        self._goal_start_free = self._last_free_count  # 结束时和它比，算这个 goal 扫出了多少新地
        # 真正被接受了才标记已访问：已有条目就刷新时间并 +1 访问次数（退避指数），没有才新增。
        # 注意"到达成功"也要计——墙根细条的 goal 是退到 free 里的落脚点，车到了、细条却扫不掉，
        # frontier 原地复活；不计次数的话它会每 90s 把车勾回来一次（10-01 实测的"来回巡逻"）。
        fx, fy = self._pending_frontier[0], self._pending_frontier[1]
        now = self.get_clock().now()
        for visit in self.failed_goals:
            if math.hypot(visit.x - fx, visit.y - fy) < self.fail_exclude_radius:
                visit.x, visit.y, visit.stamp = fx, fy, now
                visit.strikes += 1
                visit.residual_size = visit.arrived_size = 0
                break
        else:
            visit = Visit(fx, fy, now)
            self.failed_goals.append(visit)
        self._active_visit = visit
        self.get_logger().info('goal 已接受，前往中...')
        # 开始「无前进」检查：记录起点位置，周期检查车是否在动。
        # 不再按直线距离估算超时——迷宫实际路径比直线长很多，远目标会被误杀。
        robot = self._get_robot_pose()
        self._last_progress_pose = (robot[0], robot[1]) if robot is not None else None
        self._last_progress_time = self.get_clock().now()
        self._cancel_requested = False
        self._goal_cost_bad = 0
        self.goal_timer = self.create_timer(self.progress_check_period, self._progress_check_cb)
        goal_handle.get_result_async().add_done_callback(self._goal_result_cb)

    def _progress_check_cb(self):
        """周期检查当前 goal 是否还值得等：
        ① 目标点在全局代价地图里已变成高代价（连续 goal_cost_strikes 次）→ 立刻换目标；
        ② 车离目标很近（< near_goal_dist）却 near_goal_idle 秒没挪动 → 视为到达；
        ③ 一般情况 no_progress_timeout 秒没前进（贴墙/卡死/目标不可达）→ 判卡住。
        三种情况都取消当前 goal，由 _goal_result_cb 触发下一轮探索。
        ④ 停滞判完成也挂在这（1Hz）：车正跑长伪目标时一到阈值立刻取消，不用等空闲期才检查。"""
        self._publish_markers()  # 顺路刷新「车→目标」连线和距离标签（定时器本来就 1Hz 在跑）
        problem = self._navigation_data_problem()
        if problem:
            self._cancel_current_goal(problem + '，取消 goal 停车，等待 Nav2 数据恢复')
            return
        if self._check_stall_done():
            return
        if self._cancel_requested or self.goal_handle is None:
            return
        # ① 目标点代价复查（用和选点时同一个 _costmap_cost，costmap 没到就跳过）
        if self.current_goal is not None:
            c = self._costmap_cost(self.current_goal[0], self.current_goal[1])
            if c is not None and c > self.goal_cost_abort:
                self._goal_cost_bad += 1
                if self._goal_cost_bad >= self.goal_cost_strikes:
                    self._cancel_current_goal(
                        f'目标点 ({self.current_goal[0]:.2f}, {self.current_goal[1]:.2f}) 代价已升到 {c}'
                        f'（≥inscribed 级），真陷进障碍，换下一个 frontier')
                    return
            else:
                self._goal_cost_bad = 0
        robot = self._get_robot_pose()
        if robot is None:
            # 定位丢失停车闸：goal 还在跑而定位连续丢失超过 pose_loss_cancel_after 秒 → 取消
            # goal 停车。原来这里直接 return，疯定位下 Nav2 自己跑 recovery 循环（实测 130s）
            # 拿鬼位姿规划乱开——正是 10-01 晚撞墙主体。cancel 是安全动作：controller 停、
            # velocity_smoother 发零速；定位不会自愈，重启仿真由人决定。
            now = self.get_clock().now()
            if self._pose_lost_since is None:
                self._pose_lost_since = now
            else:
                lost = (now - self._pose_lost_since).nanoseconds / 1e9
                if lost > self.pose_loss_cancel_after:
                    self._cancel_current_goal(
                        f'定位连续丢失 {lost:.0f}s（TF 跳变/发散），取消 goal 停车——'
                        f'疯定位下 Nav2 recovery 会乱开车；FAST-LIO 发散不自愈，建议重启仿真')
            return
        self._pose_lost_since = None
        pos = (robot[0], robot[1])
        now = self.get_clock().now()
        if self._last_progress_pose is None:
            self._last_progress_pose = pos
            self._last_progress_time = now
            return
        if self._dist(pos, self._last_progress_pose) >= self.progress_threshold:
            self._last_progress_pose = pos   # 有前进，刷新基准
            self._last_progress_time = now
            return
        idle = (now - self._last_progress_time).nanoseconds / 1e9
        # ② 差一点点到不了：目标就在脚边、激光早扫到了，直接算到达
        if self.current_goal is not None:
            d = self._dist(pos, self.current_goal)
            if d < self.near_goal_dist and idle > self.near_goal_idle:
                self._near_goal_arrived = True   # 车实际到了跟前，扫没扫到地图会说话（_goal_result_cb 里判）
                self._cancel_current_goal(
                    f'车离目标仅 {d:.2f}m 且 {idle:.0f}s 没挪动，视为已到达，换下一个 frontier')
                return
        # ③ 一般卡住
        if idle > self.no_progress_timeout:
            self._cancel_current_goal(
                f'车 {idle:.0f}s 内没有前进 >{self.progress_threshold}m，判卡住，取消 goal')

    def _replan_cb(self):
        """explore_lite 的周期 makePlan（planner_frequency）：goal 飞行中重新搜 frontier，
        当前目标被扫掉了、或出现代价低 replan_hysteresis 以上的就取消当前 goal，由
        _goal_result_cb 走正常流程重选（被换下的目标在接受时已拉黑，退避期内不会被换回来）。
        "当前目标"按格子重叠认（目标格子膨胀 _target_match_r 格后与新簇求交，取重叠最多的），
        匹配上的簇豁免黑名单并接替成新的目标格子，跟住它随扫描的收缩/外推。"""
        if (not self.goal_active or self.goal_handle is None or self._cancel_requested
                or self._exploration_done or self.latest_map is None
                or self._target_cells is None):
            return
        robot = self._get_robot_pose()
        if robot is None:
            return
        m = self.latest_map
        res = m.info.resolution
        frontiers = [f for f in self._find_frontiers(m, robot)
                     if f.size * res >= self.min_frontier_size]
        matched = self._match_target(frontiers, m.info.width, m.info.height)
        picked = self._select(frontiers, robot, keep=matched, quiet=True)
        if picked is None:
            return  # 没有可选的（含全部不可达）：让当前 goal 跑完，空闲期再由 _try_explore 收口
        best = picked[0]
        if matched is not None:
            self._target_cells = set(matched.cells)
            if best is matched or best.cost > matched.cost - self.replan_hysteresis:
                return
            why = f'比当前目标（代价 {matched.cost:.2f}）低 {matched.cost - best.cost:.2f}'
        else:
            why = '当前目标 frontier 已被扫掉'
        self._cancel_current_goal(
            f'重选：{why}，换到 frontier ({best.x:.2f}, {best.y:.2f}) 簇 {best.size} 代价 {best.cost:.2f}')

    def _match_target(self, frontiers, w, h):
        """在新一轮 frontier 里找当前目标：目标格子做 _target_match_r 格方形膨胀，取重叠格数最多的簇。
        只在目标包围盒（外扩 r 格）里开掩码，60m 大图上也只有几百格的计算量。"""
        if not self._target_cells:
            return None
        r = self._target_match_r
        t = np.fromiter(self._target_cells, dtype=np.int64)
        tx, ty = t % w, t // w
        x0, y0 = max(0, int(tx.min()) - r), max(0, int(ty.min()) - r)
        x1, y1 = min(w, int(tx.max()) + r + 1), min(h, int(ty.max()) + r + 1)
        mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        mask[ty - y0, tx - x0] = True
        for axis in (1, 0):
            src = mask.copy()
            for k in range(1, r + 1):
                if axis == 1:
                    mask[:, k:] |= src[:, :-k]
                    mask[:, :-k] |= src[:, k:]
                else:
                    mask[k:, :] |= src[:-k, :]
                    mask[:-k, :] |= src[k:, :]
        best, best_n = None, 0
        for f in frontiers:
            c = np.asarray(f.cells, dtype=np.int64)
            cx, cy = c % w - x0, c // w - y0
            inside = (cx >= 0) & (cx < x1 - x0) & (cy >= 0) & (cy < y1 - y0)
            if not inside.any():
                continue
            nn = int(mask[cy[inside], cx[inside]].sum())
            if nn > best_n:
                best, best_n = f, nn
        return best

    def _cancel_current_goal(self, reason):
        """取消当前 goal（只发一次）；Nav2 取消完成后会回调 _goal_result_cb（status=5）触发下一轮。"""
        if self._cancel_requested or self.goal_handle is None:
            return
        self._cancel_requested = True
        self.get_logger().warn(reason)
        self.goal_handle.cancel_goal_async()

    def _goal_result_cb(self, future):
        self._cleanup_goal_timer()
        self.goal_active = False
        self.goal_handle = None
        self._cancel_requested = False
        self._goal_cost_bad = 0
        try:
            status = future.result().status
        except Exception as e:
            # bt_navigator 中途被 deactivate/挂掉时，result future 可能带异常返回。不接住的话
            # 下面的状态清理全跳过、goal_active 卡 True，探索永久停摆、粉球 1Hz 定格在旧目标上。
            status = 6
            self.get_logger().warn(f'goal 结果异常（{e}），按失败收场')
        gain = (self._last_free_count - self._goal_start_free
                if self._goal_start_free is not None and self._last_free_count is not None else None)
        self.get_logger().info(f'goal 结束，status={status}（4=成功），空闲格增量={gain}')
        # 停滞取消后的异步结果不能覆盖待广播的结束原因。
        if not self._exploration_done:
            self._viz_note = {4: '→ 已到达', 5: '→ 已取消', 6: '→ 失败'}.get(status, f'→ status={status}')
        self._publish_markers()
        visit = self._active_visit
        self._active_visit = None
        if status == SUCCEEDED and visit is not None and gain is not None:
            visit.arrived_size = self._pending_frontier.size
        if (status == SUCCEEDED or self._near_goal_arrived) and visit is not None and gain is not None:
            if gain < self.useless_gain_cells:
                visit.strikes += 3
                # 接近目标后取消的情况仍退避，但不能凭它提前结束探索。
                if status == SUCCEEDED:
                    visit.residual_size = self._pending_frontier.size
                self.get_logger().info(
                    f'访问后地图新增 {gain} 格（<{self.useless_gain_cells}），'
                    f'frontier ({visit.x:.2f},{visit.y:.2f}) 低增益，退避指数 +3')
        self._near_goal_arrived = False
        self._goal_start_free = None
        # 已经收到导航结果，使用当前地图继续选点或开始收尾确认
        self.current_goal = None
        self._target_cells = None
        self._try_explore()

    def _cleanup_goal_timer(self):
        if self.goal_timer is not None:
            self.goal_timer.cancel()
            self.goal_timer.destroy()
            self.goal_timer = None

    @staticmethod
    def _dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])


def main():
    rclpy.init()
    node = FrontierExplorer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
