import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


# 建图 + 弓字形覆盖清扫 + 指标统计（一次完整流程）：
#   1. slam_exploration.launch.py 原样启动：Gazebo、SLAM Toolbox、Nav2、frontier 自动探索建图；
#   2. coverage_cleaner.py 等 frontier_explorer 报告探索完成（兜底：导航长时间空闲）后发 /exploration_stop，
#      在 SLAM 地图上规划弓字形路线，先回充电座（出生点），再从充电座出发清扫，最后回充电座；
#   3. coverage_metrics.py 用 Gazebo 真值统计覆盖率、重复率、用时、碰撞、卡困、回充，
#      结果写到 ~/sweeplab-ros2/cleaning_runs/<时间>_boustrophedon/。
# 车型：robot:=car_chassis（默认，原麦轮车）或 robot:=vacuum（圆形扫地机），传给 Gazebo、Nav2 参数、
#   清扫和统计节点。扫地机的车道间距 = 0.35 − lane_overlap。
# 不要和其他带 TF/里程计的启动文件同时运行。
def generate_launch_description():
    pkg_share = get_package_share_directory('car_chassis')
    world_file = PathJoinSubstitution([pkg_share, 'worlds', LaunchConfiguration('world')])
    sim_time = {'use_sim_time': True}
    robot = LaunchConfiguration('robot')

    slam_exploration = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_share, 'launch', 'slam_exploration.launch.py')),
        launch_arguments={
            'gui': LaunchConfiguration('gui'),
            'rviz': LaunchConfiguration('rviz'),
            'rviz_config': os.path.join(pkg_share, 'config', 'cleaning_2d.rviz'),
            'world': LaunchConfiguration('world'),
            'robot': robot,
        }.items())

    cleaner = Node(
        package='car_chassis',
        executable='coverage_cleaner.py',
        name='coverage_cleaner',
        output='screen',
        parameters=[sim_time, {'robot': robot,
                               'freeze_map_to_odom': True,  # 仅圆车，Gazebo 真值 odom
                               'room_planning': LaunchConfiguration('room_planning'),
                               'dynamic_avoidance': LaunchConfiguration('dynamic_avoidance'),
                               'detour_touchup': LaunchConfiguration('detour_touchup'),
                               'blocked_timeout': LaunchConfiguration('blocked_timeout'),
                               'plan_margin': LaunchConfiguration('plan_margin'),
                               'lane_overlap': LaunchConfiguration('lane_overlap'),
                               'touchup_min_area': LaunchConfiguration('touchup_min_area'),
                               'stroke_axis': LaunchConfiguration('stroke_axis')}],
    )

    metrics = Node(
        package='car_chassis',
        executable='coverage_metrics.py',
        name='coverage_metrics',
        output='screen',
        parameters=[sim_time, {'robot': robot,
                               'world_file': world_file,
                               'output_dir': LaunchConfiguration('output_dir')}],
    )

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='car_world.sdf',
                              description='场景文件名（car_world.sdf 或 home.sdf），也可给绝对路径'),
        DeclareLaunchArgument('gui', default_value='true', description='是否打开 Gazebo 界面'),
        DeclareLaunchArgument('rviz', default_value='true', description='是否打开 RViz'),
        DeclareLaunchArgument('robot', default_value='car_chassis',
                              description='车型：car_chassis（原麦轮车）或 vacuum（圆形扫地机）'),
        # 0.05：12-11 第三次实跑用 0.03，建图结束时 SLAM 地图里圆柱 1 西侧画小了约 3 cm，车身擦到圆柱
        # （接触 1 s）。离线对比 0.03→0.05 覆盖率约 −1.6 个百分点，最小间距约 +2 cm。
        DeclareLaunchArgument('room_planning', default_value='true',
                              description='扫地机按空间分区优化访问顺序并针对漏扫贴边清扫'),
        DeclareLaunchArgument('dynamic_avoidance', default_value='true',
                              description='圆形扫地机在清扫、转场、回充时启用雷达避障'),
        DeclareLaunchArgument('detour_touchup', default_value='true',
                              description='清扫绕行后检查局部漏扫并在通路恢复时折返补扫'),
        DeclareLaunchArgument('blocked_timeout', default_value='10.0',
                              description='阻挡持续且无法绕行时的最大等待秒数'),
        DeclareLaunchArgument('plan_margin', default_value='0.05',
                              description='规划时车身离障碍格至少留多少米（要大于地图误差 + 跟线误差）'),
        DeclareLaunchArgument('lane_overlap', default_value='0.04',
                              description='相邻车道重叠多少米（车道间距 = 0.44 − 重叠）'),
        DeclareLaunchArgument('touchup_min_area', default_value='0.2',
                              description='补扫面积门槛 m²（圆车按漏扫连通块，麦轮车按单点收益）'),
        DeclareLaunchArgument('stroke_axis', default_value='auto',
                              description='车道方向 auto / x / y'),
        DeclareLaunchArgument('output_dir',
                              default_value=os.path.expanduser('~/sweeplab-ros2/cleaning_runs'),
                              description='统计结果目录'),
        slam_exploration,
        metrics,
        TimerAction(period=12.0, actions=[cleaner]),
    ])
