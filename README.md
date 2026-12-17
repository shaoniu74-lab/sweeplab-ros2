# SweepLab · ROS 2 扫地机器人住宅仿真

一台直径 35 cm 的圆形扫地机从玄关出发，使用激光雷达探索三卧住宅。在生成的地图上规划分区弓字形路线，途中遇到新障碍时停车、绕行或补扫，最后返回玄关。也可运行随机转向策略作对照。

仓库仅包含仿真源码、模型、配置和测试工具。住宅网格和纹理用于 Gazebo 加载场景。网站、演示视频、实验输出、真机程序及编译产物均已排除。

## 环境与构建

在 Ubuntu 22.04 x86_64、ROS 2 Humble Desktop、Gazebo Classic 11 环境下使用。需要 Git、colcon、已初始化的 rosdep 和可用的 ROS 软件源。建议在新终端中构建，避免加载其他同名包。

```bash
git clone https://github.com/shaoniu74-lab/sweeplab-ros2.git
cd sweeplab-ros2
source /opt/ros/humble/setup.bash
rosdep update
rosdep install --from-paths src --ignore-src -r -y
export CMAKE_BUILD_PARALLEL_LEVEL=2 MAKEFLAGS=-j2
colcon build --executor sequential --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
ros2 pkg prefix slam_toolbox
```

最后一条命令应指向本仓库的 `install/slam_toolbox`。如果系统已安装同名包，colcon 可能提示覆盖。这是为使用本仓库内的地图边界修复。每个新终端都要加载 ROS 与当前工作空间环境。

## 运行三卧住宅

在仓库根目录执行以下命令。Gazebo 显示物理场景，RViz 显示扫描、地图、路线与清扫足迹。

```bash
ros2 launch car_chassis slam_cleaning.launch.py \
  robot:=vacuum world:=home.sdf output_dir:="$PWD/cleaning_runs/home"
```

只运行一套仿真。需要降低图形负载时在命令后追加 `gui:=false rviz:=false`。统计节点写出结果后按 Ctrl+C 结束，再运行其他模式。

| 模式 | 启动命令 |
| --- | --- |
| 仅住宅和扫地机 | `ros2 launch car_chassis gazebo.launch.py robot:=vacuum world:=home.sdf plugin_tf:=true` |
| 自主探索建图 | `ros2 launch car_chassis slam_exploration.launch.py robot:=vacuum world:=home.sdf` |
| 随机转向对照 | `ros2 launch car_chassis random_cleaning.launch.py robot:=vacuum world:=home.sdf seed:=1 duration:=1800 output_dir:="$PWD/cleaning_runs/home"` |
| 早期麦轮小车与测试场 | `ros2 launch car_chassis exploration.launch.py` |

## 算法与评估

- [探索器](src/car_chassis/scripts/frontier_explorer.py)选择待观测区域。SLAM Toolbox 建图，Nav2 负责到点导航。
- [覆盖规划与执行](src/car_chassis/scripts/coverage_cleaner.py)按通行距离分区，安排间距 31 cm 的车道。规划余量为 5 cm，实际间隙需从轨迹单独测量。回充路线持续封闭时，机器人会停车并报告 `dock_blocked`。
- [统计节点](src/car_chassis/scripts/coverage_metrics.py)输出指标、轨迹和覆盖栅格。比较时区分清扫结束与回充结束。覆盖按机身投影计算，不能直接推断除尘效果。
- 使用 Gazebo 真值里程计和无噪声雷达。回充指返回目标点，未模拟充电触点。详见[场景设计、分区统计与放箱测试](src/car_chassis/worlds/home.md)。

## 离线测试

```bash
python3 -B -m pytest -q -p no:cacheprovider src/car_chassis/test
gz sdf -k src/car_chassis/worlds/home.sdf
```

## 依赖来源

- [SLAM Toolbox 2.6.10](https://github.com/SteveMacenski/slam_toolbox/tree/2.6.10) 随仓库保留[许可](src/slam_toolbox/LICENSE)。在 [Karto.h](src/slam_toolbox/lib/karto_sdk/include/karto_sdk/Karto.h) 中移植了地图宽、高各加一格的修复，避免最大边界激光点丢失。
- [pointcloud_to_laserscan](src/pointcloud_to_laserscan) 用于早期小车的点云转换，保留[原许可](src/pointcloud_to_laserscan/LICENSE)。
- 住宅布局参考 HDB Fernvale Plains 三卧户型，家具来自 AWS RoboMaker Small House World。参见[来源说明](src/car_chassis/worlds/home.md)和[家具许可](src/car_chassis/meshes/home/LICENSE)。
