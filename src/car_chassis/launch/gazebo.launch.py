import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess,
                            OpaqueFunction, SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('car_chassis')
    world_file = PathJoinSubstitution([pkg_share, 'worlds', LaunchConfiguration('world')])
    ekf_file = os.path.join(pkg_share, 'config', 'ekf.yaml')

    # robot（默认 car_chassis）：car_chassis = 原 0.60×0.44 m 麦轮车（car_chassis.urdf）；
    # vacuum = 直径 0.35 m 的圆形两轮差速扫地机（vacuum.urdf，2026-12-11 新增）。
    # 两者话题、坐标系名称相同；Gazebo 里的实体名 = robot 参数值。
    # range_min：投影激光的近距离过滤。原车雷达在车身中部，0.45 m 内是车体自身回波；
    # 扫地机雷达在顶部罩里，车身挡不到光束，只滤掉 0.12 m 内（与雷达最小量程一致）。
    robots = {
        'car_chassis': {'urdf': 'car_chassis.urdf', 'range_min': 0.45, 'scan_time': 0.05},
        'vacuum': {'urdf': 'vacuum.urdf', 'range_min': 0.12, 'scan_time': 0.1},
    }

    def _robot(context):
        name = LaunchConfiguration('robot').perform(context)
        if name not in robots:
            raise RuntimeError(f'robot 只能是 {"/".join(robots)}，收到 {name}')
        return name, robots[name]

    # 让 Gazebo 能解析 model://car_chassis -> 包里的网格
    # （URDF 的 package:// 被转成 model:// 后，靠 GAZEBO_MODEL_PATH 找到实际文件）
    gazebo_model_path = SetEnvironmentVariable(
        'GAZEBO_MODEL_PATH',
        os.path.join(pkg_share, '..'))

    # 启动 Gazebo Classic（用 -s 加载 ROS 系统插件 init / factory；
    #   state 是 world 插件，不能 -s 加载，已在 world 文件里用 <plugin> 加载）
    # 注意：把 gzserver 和 gzclient 拆成两个独立进程，让 ros2 launch 直接管理它们的
    #   生命周期，Ctrl+C 时能真正杀掉。原来用 `gazebo` 一条命令会 fork 出 gzserver/gzclient
    #   子进程，Ctrl+C 后 gzserver 变成孤儿进程残留（占端口 + 继续发数据），导致下次启动
    #   看不到 Gazebo、车停在旧位置。
    gzserver = ExecuteProcess(
        cmd=['gzserver', '--verbose',
             '-s', 'libgazebo_ros_init.so',
             '-s', 'libgazebo_ros_factory.so',
             world_file],
        output='screen',
    )

    # gzclient：Gazebo 图形界面（会自动连接 gzserver，晚一点启动也没关系）
    # gui:=false 时不开界面（无人值守/批量实验），仿真本身不受影响。
    gzclient = ExecuteProcess(
        cmd=['gzclient'],
        output='screen',
        condition=IfCondition(LaunchConfiguration('gui')),
    )

    # 发布静态 TF（base_link -> livox_pointcloud_link 等），并提供 robot_description 供 spawn 使用。
    # plugin_tf（默认 false）：true 时把 URDF 里麦轮插件的 <publish_tf> 翻开，插件同步发
    # odom->base_footprint TF，定位源=轮式里程计（仿真里=命令积分≈真值）。exploration 栈
    # 用它替代漂移的 FAST-LIO；nav2/slam 栈自己也跑 FAST-LIO，保持默认 false 免得双 TF 打架。
    def _make_rsp(context):
        _, cfg = _robot(context)
        with open(os.path.join(pkg_share, 'urdf', cfg['urdf']), 'r') as f:
            urdf = f.read()
        if LaunchConfiguration('plugin_tf').perform(context) == 'true':
            urdf = urdf.replace('<publish_tf>false</publish_tf>',
                                '<publish_tf>true</publish_tf>')
        return [Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            parameters=[{'robot_description': urdf, 'use_sim_time': True}],
        )]
    robot_state_publisher = OpaqueFunction(function=_make_rsp)

    # spawn 模型（从 robot_description 话题，等 gazebo 和 rsp 都就绪后延迟执行）
    # -z 0.2 让它从空中落下站稳
    spawn = TimerAction(
        period=3.0,
        actions=[
            Node(
                package='gazebo_ros',
                executable='spawn_entity.py',
                name='spawn_car_chassis',
                arguments=['-topic', 'robot_description',
                           '-entity', LaunchConfiguration('robot'), '-z', '0.2'],
                output='screen',
            )
        ],
    )

    # EKF 卡尔曼滤波：融合 /odom 和 /imu（只发 /odometry/filtered 供监控，不发 TF）。
    # publish_tf=False（10-01 撞墙根因）：仿真里 FAST-LIO 也发 odom->base_footprint，两个发布者并存
    # 时 Nav2/grid builder 的 TF 查询在两者间摇摆——平时一致没事，一旦轮速里程计在磨墙打滑中漂移
    # （实测和 FAST-LIO 分歧 3.8m），车就在两个位姿间每秒"瞬移"几次：DWB 算不出有效轨迹、planner
    # 拿着鬼起点规划、车去刮墙角。仿真定位以 FAST-LIO 为准（真机 brain_vision 不走本文件，ekf.yaml
    # 原样保留）。FAST-LIO 挂掉时系统表现为"无 TF→不发 goal→停滞判完成"安全停，由护栏兜底。
    ekf_node = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter_node',
        parameters=[ekf_file, {'publish_tf': False}],
        output='screen',
    )

    # 点云转 2D 激光：/points -> /scan_raw -> /scan。
    # 仿真模型已移除机械臂，scan_sector_mask 只做直通转发，保留完整后方扫描。
    def _make_p2l(context):
        _, cfg = _robot(context)
        return [Node(
            package='pointcloud_to_laserscan',
            executable='pointcloud_to_laserscan_node',
            name='pointcloud_to_laserscan',
            remappings=[
                ('cloud_in', '/points'),
                ('scan', '/scan_raw'),
            ],
            parameters=[{
                'use_sim_time': True,
                'target_frame': 'livox_pointcloud_link',
                'transform_tolerance': 0.01,
                # 原车雷达离地 0.17 m，保留离地 0.08~0.52 m 的障碍；扫地机是单线雷达，点都在 z=0 平面上，同样保留。
                'min_height': -0.09,
                'max_height': 0.35,
                'angle_min': -3.14159,
                'angle_max': 3.14159,
                'angle_increment': 0.0043,
                'scan_time': cfg['scan_time'],   # 雷达一圈的时间：原车 20 Hz，扫地机 10 Hz
                # 过滤车体近距离回波（按车型，见上面 robots）。
                'range_min': cfg['range_min'],
                'range_max': 10.0,
                'use_inf': True,
                'inf_epsilon': 1.0,
            }],
            output='screen',
        )]
    pointcloud_to_laserscan = OpaqueFunction(function=_make_p2l)

    # /scan_raw -> /scan：无机械臂模型不再需要车尾扇区屏蔽。
    scan_mask = Node(
        package='car_chassis',
        executable='scan_sector_mask.py',
        name='scan_sector_mask',
        parameters=[{
            'use_sim_time': True,
            'mask_center_deg': 180.0,
            'mask_half_angle_deg': 0.0,
            'mask_range': 0.7,
            'input_topic': '/scan_raw',
            'output_topic': '/scan',
        }],
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='car_world.sdf',
                              description='场景文件名（car_world.sdf 或 home.sdf），也可给绝对路径'),
        DeclareLaunchArgument('plugin_tf', default_value='false',
                              description='麦轮插件是否发 odom->base_footprint TF（定位源=轮式里程计）'),
        DeclareLaunchArgument('gui', default_value='true',
                              description='是否打开 Gazebo 图形界面 gzclient'),
        DeclareLaunchArgument('robot', default_value='car_chassis',
                              description='车型：car_chassis（原麦轮车）或 vacuum（圆形扫地机）'),
        gazebo_model_path,
        gzserver,
        gzclient,
        robot_state_publisher,
        spawn,
        ekf_node,
        pointcloud_to_laserscan,
        scan_mask,
    ])
