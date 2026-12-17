import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('car_chassis')
    params_file = os.path.join(pkg_share, 'config', 'nav2_params.yaml')
    auto_explore = LaunchConfiguration('auto_explore')

    # 1. Gazebo + 小车 + robot_state_publisher + EKF + pointcloud_to_laserscan(/scan)
    #    plugin_tf:=true：麦轮插件发 odom->base_footprint TF，定位源=轮式里程计
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_share, 'launch', 'gazebo.launch.py')),
        launch_arguments={'plugin_tf': 'true'}.items())

    # 2. 定位源 = 麦轮插件轮式里程计 TF（上面 plugin_tf:=true）。不跑 FAST-LIO：
    #    仿真里轮式里程计=命令速度积分≈真值（SetLinearVel 直推模型），FAST-LIO 却会平滑
    #    漂移（10-02 实测与轮式里程计分叉 7m、yaw 半分钟跳 139°），位姿错让 /map 先重影
    #    （只增不减时）、开动态清除后又整片消失。真机栈定位仍走 FAST-LIO，不受影响。

    # 3. 探索建图时没有 ICP（ICP 需要已有地图做一次性全局定位），
    #    所以用 map -> odom 恒等静态 TF 顶替，让 Nav2 的 map 帧可用。
    map_to_odom = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='map_to_odom',
        arguments=['0', '0', '0', '0', '0', '0', 'map', 'odom'],
        parameters=[{'use_sim_time': True}],
    )

    # 4. 2D 栅格建图节点：/scan + TF -> 实时三态 /map（供 frontier 用）
    grid_builder = Node(
        package='car_chassis',
        executable='occupancy_grid_builder.py',
        name='occupancy_grid_builder',
        output='screen',
        # 开动态清除：巡逻多圈后 FAST-LIO 漂移画出的错位旧墙要能被 free 光线刷掉，
        # 否则重影随圈数单调堆积（迟滞已兜底误刷，与 brain.launch.py 一致）
        parameters=[{'use_sim_time': True, 'dynamic_clear': True}],
    )

    # 5. frontier 探索节点：读 /map 找未知边界，发 goal 给 Nav2
    frontier_explorer = Node(
        package='car_chassis',
        executable='frontier_explorer.py',
        name='frontier_explorer',
        output='screen',
        # 本课程仿真先走完当前探索目标；沿途障碍仍由 Nav2 每秒重规划路径。
        # 四分之一速度下允许较长的原地调头，避免把正常转向误判为卡住。
        parameters=[{'use_sim_time': True, 'planner_frequency': 0.0,
                     'no_progress_timeout': 25.0, 'nav_data_timeout': 2.0}],
    )

    # 6. Nav2 导航（navigation_launch：不启 AMCL/map_server，定位由轮式里程计 TF 提供）
    navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('nav2_bringup'),
                         'launch', 'navigation_launch.py')),
        launch_arguments={
            'params_file': params_file,
            'use_sim_time': 'true',
            'autostart': 'true',
        }.items())

    # 7. RViz：用 3D 建图视图（Fixed Frame=odom，显示 FAST-LIO 的 /Laser_map、/path）
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', os.path.join(pkg_share, 'config', 'exploration_2d.rviz')],
        parameters=[{'use_sim_time': True}],
    )

    # 时序：等 Gazebo 里车从 -z 0.2 落下站稳、插件 TF 就绪后，再起建图/frontier/Nav2。
    return LaunchDescription([
        # 同机反复启动时 Fast DDS 共享内存可能导致生命周期服务响应超时。
        # 所有子进程统一走 UDP，避免 Nav2 卡在配置阶段、frontier 一直等导航就绪。
        SetEnvironmentVariable('FASTDDS_BUILTIN_TRANSPORTS', 'UDPv4'),
        DeclareLaunchArgument('auto_explore', default_value='true',
                              description='是否自动 frontier 探索（false 则只导航、手动给目标）'),
        gazebo,
        map_to_odom,
        rviz,
        TimerAction(period=10.0, actions=[grid_builder]),
        TimerAction(period=12.0, actions=[frontier_explorer],
                    condition=IfCondition(auto_explore)),
        TimerAction(period=12.0, actions=[navigation]),
    ])
