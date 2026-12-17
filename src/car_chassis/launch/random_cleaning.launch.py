import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


# 对照组：随机碰撞式清扫（不建图、不用 Nav2）。
#   Gazebo + 小车（麦轮插件发 odom->base_footprint）+ random_bounce.py + coverage_metrics.py。
#   duration 默认 1000 s，跑完后在 ~/sweeplab-ros2/cleaning_runs/<时间>_random_bounce/ 出结果。
#   想和弓字形比"同样时间扫多少"，把 duration 设成弓字形那次的 clean_time_s。
# 车型：robot:=car_chassis（默认）或 robot:=vacuum，与 slam_cleaning.launch.py 相同。
# 不要和其他带 TF/里程计的启动文件同时运行。
def generate_launch_description():
    pkg_share = get_package_share_directory('car_chassis')
    world_file = PathJoinSubstitution([pkg_share, 'worlds', LaunchConfiguration('world')])
    sim_time = {'use_sim_time': True}
    robot = LaunchConfiguration('robot')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg_share, 'launch', 'gazebo.launch.py')),
        launch_arguments={'world': LaunchConfiguration('world'),
                          'plugin_tf': 'true', 'gui': LaunchConfiguration('gui'),
                          'robot': robot}.items())

    bounce = Node(
        package='car_chassis',
        executable='random_bounce.py',
        name='random_bounce',
        output='screen',
        parameters=[sim_time, {'robot': robot,
                               'duration': LaunchConfiguration('duration'),
                               'seed': LaunchConfiguration('seed')}],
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

    # RViz 固定坐标系是 odom（cleaning_2d.rviz），这里没有 /map，只看小车和已清扫区域
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', os.path.join(pkg_share, 'config', 'cleaning_2d.rviz')],
        parameters=[sim_time],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='car_world.sdf',
                              description='场景文件名（car_world.sdf 或 home.sdf），也可给绝对路径'),
        SetEnvironmentVariable('FASTDDS_BUILTIN_TRANSPORTS', 'UDPv4'),
        DeclareLaunchArgument('gui', default_value='true', description='是否打开 Gazebo 界面'),
        DeclareLaunchArgument('rviz', default_value='true', description='是否打开 RViz'),
        DeclareLaunchArgument('robot', default_value='car_chassis',
                              description='车型：car_chassis（原麦轮车）或 vacuum（圆形扫地机）'),
        DeclareLaunchArgument('duration', default_value='1000.0',
                              description='清扫时长（仿真秒）'),
        DeclareLaunchArgument('seed', default_value='1', description='随机数种子'),
        DeclareLaunchArgument('output_dir',
                              default_value=os.path.expanduser('~/sweeplab-ros2/cleaning_runs'),
                              description='统计结果目录'),
        gazebo,
        rviz,
        metrics,
        # 等车落地站稳（spawn 在 3 s，从 0.2 m 高落下）
        TimerAction(period=10.0, actions=[bounce]),
    ])
