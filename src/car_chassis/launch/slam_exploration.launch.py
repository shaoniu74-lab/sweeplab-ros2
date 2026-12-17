import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


# SLAM Toolbox 版自主探索：与 exploration.launch.py 的区别只有两处
#   1. map -> odom 由 SLAM Toolbox 发布（不再用恒等静态 TF）；
#   2. /map 由 SLAM Toolbox 发布（不再启动 occupancy_grid_builder.py）。
# odom -> base_footprint 仍由麦轮插件发布（plugin_tf:=true，取 Gazebo 位姿），
# 因此里程计没有误差，SLAM 的 map -> odom 修正量预计接近零。
# exploration.launch.py 保持不变，作为对照基线；两者不要同时启动。
def generate_launch_description():
    pkg_share = get_package_share_directory('car_chassis')
    # 车型（robot:=car_chassis|vacuum，见 gazebo.launch.py）决定 Nav2 参数文件：扫地机用 nav2_params_vacuum.yaml
    robot = LaunchConfiguration('robot')
    nav2_params = PythonExpression([
        "'", os.path.join(pkg_share, 'config', 'nav2_params_vacuum.yaml'), "' if '", robot,
        "' == 'vacuum' else '", os.path.join(pkg_share, 'config', 'nav2_params.yaml'), "'"])
    # SLAM 参数同样按车型选：扫地机用 mapper_params_vacuum.yaml（关键帧更密，原因见该文件）
    slam_params = PythonExpression([
        "'", os.path.join(pkg_share, 'config', 'mapper_params_vacuum.yaml'), "' if '", robot,
        "' == 'vacuum' else '", os.path.join(pkg_share, 'config', 'mapper_params_online_async.yaml'), "'"])
    auto_explore = LaunchConfiguration('auto_explore')

    # 1. Gazebo + 小车 + robot_state_publisher + EKF（仅监控）+ /points -> /scan
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_share, 'launch', 'gazebo.launch.py')),
        launch_arguments={'world': LaunchConfiguration('world'),
                          'plugin_tf': 'true',
                          'gui': LaunchConfiguration('gui'),
                          'robot': robot}.items())

    # 2. SLAM Toolbox 在线异步建图：订阅 /scan，发布 /map 与 map -> odom。
    #    Humble 2.6.10 的 slam_toolbox 不是生命周期节点，启动后直接工作。
    #    map_update_interval 从 yaml 的 5 s 改为 1 s，与原栅格建图节点的发布频率一致，
    #    让 frontier 探索及时看到新区域（只在本启动文件覆盖，不改 yaml）。
    #    min_pass_through 默认 2：一个格子要被至少 2 条激光束穿过才会标成空闲/障碍。
    #    静止时 SLAM 只收第一帧（车要移动 0.5 m 或转 0.5 rad 才收新帧），而雷达只有
    #    360 束、相隔 1°，离车约 2 m 外的格子只有一束经过，全部停在"未知"；frontier
    #    据此判定探索完成、不发目标，车一直不动。改成 1 后第一帧就能画出整个房间。
    #    map_file_name 置空：yaml 里写了 car_world_map，启动时会尝试读取同名的旧位姿图
    #    （读不到就报 ERROR；万一当前目录有同名文件，会从旧地图继续建，而不是重新建图）。
    slam_toolbox = Node(
        package='slam_toolbox',
        executable='async_slam_toolbox_node',
        name='slam_toolbox',
        output='screen',
        parameters=[slam_params, {'use_sim_time': True,
                                  'map_update_interval': 1.0,
                                  'min_pass_through': 1,
                                  'map_file_name': ''}],
    )

    # 3. frontier 探索：圆车在普通目标耗尽时最多补观测三次，读 SLAM Toolbox 的 /map
    frontier_explorer = Node(
        package='car_chassis',
        executable='frontier_explorer.py',
        name='frontier_explorer',
        output='screen',
        parameters=[{'use_sim_time': True, 'planner_frequency': 0.0,
                     'probe_limit': PythonExpression(["3 if '", robot, "' == 'vacuum' else 0"]),
                     'no_progress_timeout': 25.0, 'nav_data_timeout': 2.0}],
    )

    # 4. Nav2 导航：global_costmap 的 static_layer 订阅 SLAM Toolbox 的 /map
    navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('nav2_bringup'),
                         'launch', 'navigation_launch.py')),
        launch_arguments={
            'params_file': nav2_params,
            'use_sim_time': 'true',
            'autostart': 'true',
        }.items())

    # 5. RViz：默认沿用二维探索视图；rviz_config 可换成别的视图（清扫版用它）
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', LaunchConfiguration('rviz_config')],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )

    # 时序与 exploration.launch.py 一致：等车落地、插件 TF 就绪后再起 SLAM，
    # 再起 frontier 与 Nav2。
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='car_world.sdf',
                              description='场景文件名（car_world.sdf 或 home.sdf），也可给绝对路径'),
        SetEnvironmentVariable('FASTDDS_BUILTIN_TRANSPORTS', 'UDPv4'),
        DeclareLaunchArgument('auto_explore', default_value='true',
                              description='是否自动 frontier 探索（false 则只导航、手动给目标）'),
        DeclareLaunchArgument('gui', default_value='true',
                              description='是否打开 Gazebo 图形界面'),
        DeclareLaunchArgument('robot', default_value='car_chassis',
                              description='车型：car_chassis（原麦轮车）或 vacuum（圆形扫地机）'),
        DeclareLaunchArgument('rviz', default_value='true',
                              description='是否打开 RViz'),
        DeclareLaunchArgument('rviz_config',
                              default_value=os.path.join(pkg_share, 'config', 'exploration_2d.rviz'),
                              description='RViz 配置文件'),
        gazebo,
        rviz,
        TimerAction(period=10.0, actions=[slam_toolbox]),
        TimerAction(period=12.0, actions=[frontier_explorer],
                    condition=IfCondition(auto_explore)),
        TimerAction(period=12.0, actions=[navigation]),
    ])
