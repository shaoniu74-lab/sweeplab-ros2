import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _model_nodes(context):
    urdf_file = os.path.expanduser(LaunchConfiguration('urdf_file').perform(context))
    with open(urdf_file, 'r') as f:
        description = {'robot_description': ParameterValue(f.read(), value_type=str)}

    return [
        Node(
            package='joint_state_publisher_gui',
            executable='joint_state_publisher_gui',
            name='joint_state_publisher_gui',
            parameters=[description],
        ),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            parameters=[description],
        ),
    ]


def generate_launch_description():
    pkg_share = get_package_share_directory('car_chassis')
    return LaunchDescription([
        DeclareLaunchArgument(
            'urdf_file',
            default_value=os.path.join(pkg_share, 'urdf', 'car_chassis.urdf'),
            description='要查看的 URDF 文件',
        ),
        OpaqueFunction(function=_model_nodes),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', os.path.join(pkg_share, 'config', 'model_view.rviz')],
        ),
    ])
