cmake_minimum_required(VERSION 3.8)
project(car_chassis)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

# Gazebo Classic 11 在 arm64（S100）上没有二进制包。这里把它设为可选：
#   找得到就编麦轮插件（仿真机），找不到就只装脚本/launch/config（大脑机 S100）。
find_package(gazebo_dev QUIET)
find_package(gazebo_ros QUIET)
if(gazebo_dev_FOUND AND gazebo_ros_FOUND)
  message(STATUS "car_chassis: 找到 Gazebo，编译 mecanum_drive_plugin")
  add_library(mecanum_drive_plugin SHARED src/mecanum_drive_plugin.cpp)
  ament_target_dependencies(mecanum_drive_plugin
    gazebo_dev gazebo_ros rclcpp geometry_msgs nav_msgs tf2_ros)

  install(TARGETS mecanum_drive_plugin
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin)
  ament_export_dependencies(gazebo_dev gazebo_ros)
else()
  message(WARNING "car_chassis: 未找到 Gazebo（gazebo_dev/gazebo_ros），跳过 mecanum_drive_plugin，仅安装脚本/launch/config")
endif()

install(PROGRAMS
  scripts/occupancy_grid_builder.py
  scripts/scan_sector_mask.py
  scripts/frontier_explorer.py
  scripts/coverage_cleaner.py
  scripts/coverage_metrics.py
  scripts/random_bounce.py
  scripts/compare_runs.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY launch meshes urdf config worlds maps
  DESTINATION share/${PROJECT_NAME}
)

ament_export_dependencies(rclcpp geometry_msgs nav_msgs)
ament_package()
