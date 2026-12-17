# 家用扫地机的三卧住宅

`home.sdf` 用于测试从玄关出发，在多个房间自主建图、清扫、补扫和回充。原来的 `car_world.sdf` 仍是默认测试场景。

## 启动

在 ROS 2 Humble 和 Gazebo Classic 11 环境中，首次安装或新增资源后执行

```bash
cd ~/sweeplab-ros2
source /opt/ros/humble/setup.bash
CMAKE_BUILD_PARALLEL_LEVEL=2 colcon build --executor sequential --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

开启完整清扫流程

```bash
ros2 launch car_chassis slam_cleaning.launch.py robot:=vacuum world:=home.sdf output_dir:=$HOME/ros2_ws/cleaning_runs/home
```

只看场景时使用 `ros2 launch car_chassis gazebo.launch.py robot:=vacuum world:=home.sdf`。无窗口运行完整流程可追加 `gui:=false rviz:=false`。随机碰撞策略也接受同一组场景参数，将启动文件换成 `random_cleaning.launch.py` 即可，运行时间通过 `duration` 指定，单位为秒。

## 窄口补观测

圆车使用 SLAM 入口时，普通前沿仍按 0.75 m 过滤。探索器也会检查较短的开口。它沿八个方向查找一组平行视线，要求横向连续宽度至少 45 cm，近端约 40 cm 是已知空地，远端至少 80 cm 仍为未知。这样能区分床架拐角和紧贴墙面的窄条残差。视线只用于选择目标，不改写地图。

普通目标和补观测点都须与机器人连通，周围边长 45 cm 的方形区域全部已知且空闲，能容纳直径 35 cm 的机身和两侧各 5 cm 余量。普通落点代价上限仍为 50，补观测点允许最高 75 的膨胀代价，拒绝缺失或未知代价。沿途仍由 Nav2 规划和避障。圆车的导航到达容差从 30 cm 收紧到 7 cm，适用于该配置下的所有 Nav2 目标。

普通目标优先。若已知可通行区域中沿四邻域走到补观测点不超过 5.5 m，且比普通目标至少近 45 cm，则先补观测。路程估计综合 SLAM 图与全局代价图，只作排序。普通目标耗尽后仍可远距离补观测。仿真圆车的 SLAM 入图位移参数为 6 cm，时间门槛仍为 0.5 秒，雷达采样率不变。

使用 `slam_cleaning.launch.py` 时，仿真圆车在规划时读取与占据图时间戳一致的地图到里程计变换。后续清扫与回充固定使用这组坐标关系。机器人位置来自持续更新的真值里程计，激光投影使用测量时刻的变换。变换缺失、里程计过期或雷达失效会停车等待，超过时限则报告失败。清扫节点单独运行时 `freeze_map_to_odom` 默认关闭。该选项依赖无漂移仿真里程计。

日志包含前沿长度、目标坐标、落点代价、是否补观测、导航结果和到达时的全图空闲格变化。每个位置附近只尝试一次，每轮最多接受三个补观测目标。普通目标继续使用原有的退避、5 秒低增益确认与 120 秒停滞退出。探索是否补齐应结合规划时的地图核对，最后一次导航返回时仍可能有扫描在等待 SLAM 更新。

若没有可派发的普通目标和补观测点，圆车对已成功到达、仍在冷却且距离不足 1 m 的前沿增加收尾复核。要求前沿中心移动不超过三格，长度增加不超过两格，其余前沿都已确认低增益。栅格内容、尺寸、原点和分辨率连续 5 秒不变后才结束。取消和失败都不算到达。

## 户型与素材

- 房间布局参考[新加坡建屋发展局 Fernvale Plains 销售手册第 9 页的 4-room 户型](https://assets.hdb.gov.sg/residential/buying-a-flat/finding-a-flat/sales-brochure/25OCTBTO_pdf_selection/fernvale_plains.pdf#page=9)，原型为三卧、室内约 90 m²。此处根据平面图重新建模，简化了墙线、管井和外部设备区。模型外轮廓最大跨度约 12.5 × 8.45 m，实际为不规则形状。门洞、家具尺寸和摆放按仿真需要估算，未做实地测绘。
- 床、衣柜、餐桌椅、厨房设备等视觉模型及纹理取自 [AWS RoboMaker Small House World](https://github.com/aws-robotics/aws-robomaker-small-house-world/tree/ff9631ca6d1db9c1ba656498151464b5ab74aafe/models)，使用 [MIT-0 许可](../meshes/home/LICENSE)。本地保留 14 个 DAE 文件及配套纹理，调整了模型比例、纹理引用和 FloorB 的轮廓及贴图坐标。加载这些素材无需在线下载。
- 场景采用剖视，外墙封闭，室内门常开，走廊净宽约 1.08 m。家具固定，地毯和地砖只改变外观。地面连续，未模拟门槛、软质地毯阻力或活动门。
- 场景使用独立的简化碰撞体，供 Gazebo、激光雷达和地面统计共用。主卧和客卧床体落地，次卧床底净高 15 cm，茶几下方净高 32 cm。桌椅和架空床的腿单独建模，扫地机按 10 cm 高度计算通行净空。
- 建模平面以左上角为原点，向右为 u 正方向，向下为 v 正方向。玄关回充目标为 (9.55, 6.42) m，对应 Gazebo 的 (0, 0)。回充按到达目标附近判定，未模拟电气接触。

## 核对覆盖率

`metrics.json` 的 `at_clean_end` 用于比较清扫策略，`at_finish` 还包含回充路径。二者均从清扫开始计数，不计探索轨迹。地面分母取与出生点连通、扣除墙体和落地家具的地面，2.5 cm 栅格下约 59.23 m²。可扫面积进一步考虑机身几何约束，狭窄处未必存在从充电点通往该处的完整路径。规划阶段按 SLAM 地图预测的覆盖率不能替代地面实测值。

如需查看每个房间的漏扫面积，在工作空间根目录运行下列命令，示例会选取最近一次住宅弓字形实验的结果

```bash
runs=(cleaning_runs/home/*_boustrophedon)
python3 src/car_chassis/tools/home_rooms.py --plot "${runs[-1]}"
```

工具读取 `passes.npz`，生成 `room_coverage.csv` 和 `room_coverage.png`，按含回充的地面口径统计。开放区域按固定几何边界分区，12 个分区的并集覆盖整个连通地面。

## 修改与检查

编辑 [build_home.py](../tools/build_home.py) 后在工作空间根目录重新生成场景。改变分区或充电点时同步检查 [home_rooms.py](../tools/home_rooms.py) 和几何测试。

```bash
python3 src/car_chassis/tools/build_home.py
gz sdf -k src/car_chassis/worlds/home.sdf
python3 -m pytest -q src/car_chassis/test
```

## 分区规划与沿墙清扫

圆形扫地机默认使用 `room_planning:=true`。在完整清扫的启动命令末尾追加 `room_planning:=false` 可以切回原先的单元贪心排序。避障、超时保护、动态补扫和回充仍由各自的参数控制。这个开关不改变麦轮车和随机碰撞策略。

- 规划器仅读取 SLAM 栅格。先按机身和规划余量找出与玄关连通的车心可行区，在可行区内收 27 cm 后选取面积至少 0.05 m² 的区域作为分区核心。门口和狭窄处按可行路网距离分配给最近的核心。开阔相连的房间可能合并，狭窄的房间也可能并入走廊。统计工具中的 12 个固定分区不参与导航。
- 默认把 5 cm 的地图格子二等分。圆车分区规划以 2.5 cm 细格的角点为车心候选，按到障碍方格的最短距离筛选。机身半径 17.5 cm 加 5 cm 余量，车心离障碍至少 22.5 cm。这样能利用恰好 45 cm 宽的直通道。斜线还要复核线段到障碍角的距离，过近就沿可行路网重新连接。
- 保存的 `planning_map.npz` 仍是原始 SLAM 栅格。`run_info.corner_grid` 标记是否采用角点，旧记录无此字段时按格心换算。规划点和实时避障共用 `planning_origin` 变换。规划余量相对冻结地图，实际机身间隙需单看 `metrics.json` 中的 `min_clearance_m`。
- 每个弓字形单元有四种进出方式。规划器综合转场、回充距离和跨区次数，跨区一次计入相当于 40 cm 路程的代价。先生成多个候选顺序，再用动态规划选择进出方向，用 2-opt 反转其中的部分顺序以减少绕路。
- 沿墙清扫采用局部补边。程序先统计每段路线扫过的格子，合并共线段，去掉明显重复的小回路。然后从车心可行区的轮廓上寻找尚未覆盖的墙边和家具边，检查从原路线接入和接出的两段是否可行，比较新增面积和额外路程。若全程预计覆盖变少，就撤销这一步优化。此方法不要求沿所有墙面再绕一圈。默认规划余量仍为 5 cm。
- 对同端进出的窄长通道，规划器尝试沿两侧各走一趟。每个截面都需连通，保留阶梯状边界，逐段检查，比较替换前后的扫带、长度和停转次数。再尝试反向走部分车道，缩短交叉连接。无需住宅坐标或房间标签。
- `metrics.json` 的 `run_info.room_planning` 记录是否启用。 `edge_waypoints` 统计局部优化过程中接纳的边界点数，最后一次化简可能再合并部分点。`edge_gain_m2` 是整步优化在地图上的预计净增面积，实际结果以地面统计为准。

## 运行中避障和回充

用上面的完整清扫命令启动时，圆形扫地机默认启用动态避障。自主探索阶段仍由 Nav2 控制。清扫、补扫、转场和回充阶段，程序把每帧 `/scan` 按测量时刻的 TF 投影到规划地图。静态地图约束可通行范围，临时障碍层只会缩小它。已移走的物体可由穿过原位置的有效光束清除，被遮挡的新增障碍保留最多 30 秒。原地图已判为墙体或未知的位置不会因此开放。

- 对距车心 1.8 m 内的贴墙车道端点，如果激光命中显示间隙偏小，允许在原可行区内向内调整最多 5.5 cm。圆车分区模式复核连接线对障碍角的净距，近处有障碍时仍按雷达判定停车。原始规划与调整分别见 `plan.csv` 和 `wall_adjusted` 事件。
- 遇阻先停车，0.5 秒后仍受阻才尝试重规划。能绕行时接回原清扫目标，回充则直接重新规划到充电点。RViz 的橙线显示原计划，青色线显示当前绕行路线。
- 路线仍被挡且无法绕行时，约每秒复查一次。默认连续等待 10 秒，可通过 `blocked_timeout:=10.0` 调整。等待从每次停车开始计算，同一目标最多重规划 6 次。清扫目标持续不可达时记录跳过并重新规划到下一点，回充目标不能跳过。
- 雷达或位姿不可用时停车，超时报告失败。传感器只覆盖扫描平面，不能据此判断贴地电线、玻璃等物体一定可见。该功能不包含语义识别、充电触点对准或电量管理。
- `/cleaning_obstacle_event` 记录等待、恢复、绕行和不可达事件。`/cleaning_state` 终态为 `done` 或 `failed`。扫地机执行器要求地图坐标下距回充点不超过 0.10 m。另由统计节点核对仿真真值距离，原有评估容差为 0.30 m。结果文件中检查 `end_reason` 和 `returned_to_dock`，并在 `run_info` 中查看 `obstacle_stops`、`dynamic_replans` 和 `skipped_segments`。
- 静态对照实验可加 `dynamic_avoidance:=false`。这会关闭清扫阶段的雷达避障，不能用来做动态障碍试验。原麦轮车和随机碰撞策略不使用此功能。

### 复现住宅短程测试

下文中带时间戳和版本名的实验目录为示例。请先执行全屋清扫，使用自己生成的规划图和计划文件替换这些路径。

测试会重置仿真车位姿、生成并清除箱子。使用独立的仿真实例，两个终端分别执行下面的环境设置，确保测试域和端口空闲。此测试以已有规划地图和里程计 TF 隔离验证避障，省去每次全屋建图。

```bash
cd ~/sweeplab-ros2
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=82 GAZEBO_MASTER_URI=http://127.0.0.1:11482
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
```

第一个终端只启动 Gazebo

```bash
ros2 launch car_chassis gazebo.launch.py robot:=vacuum world:=home.sdf plugin_tf:=true gui:=false
```

等扫地机加载后，在第二个终端运行

```bash
python3 src/car_chassis/tools/run_dynamic_home.py \
    cleaning_runs/home/20261213_103353_boustrophedon \
    "cleaning_runs/home/dynamic_$(date +%Y%m%d_%H%M%S)"
```

可追加 `--cases detour closed removed` 只测指定场景。输入目录需保留对应的 `planning_map.npz` 和 `plan.csv`。测试运行时使用 Gazebo 真值独立核对机身到箱子和场景障碍的距离。常规 `coverage_metrics.py` 的碰撞统计基于 SDF 静态几何，不统计运行时加入的临时模型。

### 绕行后补扫与受阻保护

圆形扫地机默认启用 `detour_touchup:=true`。清扫开始后，执行器按定位结果把机身扫过的格子标在规划图上。清扫或原计划补扫发生绕行后，到达原车道目标时，程序用原车道清扫带减去已经扫过的格子。剩余至少 0.05 m²、单程不超过 2.5 m，且原路在静态图和实时障碍层中都可通行时，沿原车道折返补扫一次。这个局部阈值独立于规划阶段的 `touchup_min_area`。障碍仍在、迟到很久才移除或车道太长时，程序可能留下漏扫。再次遇阻不会递归补扫。

- 观察 `/cleaning_obstacle_event` 的 `touchup_start`、`touchup_done`、`touchup_skipped` 和 `touchup_interrupted`。这些面积是机器人用定位估算的局部结果。比较实际净收益应使用三组同地图实验的地面真值。
- 窄通道中，受阻的车道终点有时也正是下一次转场的起点。超时后若机器人尚未离开，在转场恢复时优先检查前一清扫终点。该终点距当前目标不超过 40 cm 且两段直线均畅通时，先接回原终点，记录 `lane_resumed`。超时的目标仍计入 `skipped_segments`，该计数和最终漏扫面积需要分开看。
- 当雷达发现已知墙面或家具距清扫、补扫或转场目标过近，程序可把目标在原可行区内移动至多两格，移动距离上限 5.5 cm，记录 `wall_adjusted`。对紧贴可行区边界的点，如果雷达命中位置和已知墙面带只差一两格，也允许尝试内移。命中点仍保留在实时障碍层，改道后照常检测前方阻挡。回充目标固定。连续三个目标在同一位置附近（10 cm 内）都无法执行时，程序停车并报告 `cleaning_blocked`，避免连续跳过剩余清扫任务。
- 用 `detour_touchup:=false` 关闭折返和受阻车道接续，仍保留实时避障、已知家具附近的端点调整和受阻保护。统计文件中 `detour_touchups` 和 `detour_touchups_completed` 分别记录折返启动、完成次数。

### 复现全屋动态对照

[全屋测试脚本](../tools/run_whole_home.py)读取同一份住宅 SLAM 规划图，从玄关执行全部车道并回充。此实验使用 Gazebo 里程计 TF，将保存的地图坐标按原值放到 odom 帧。每组都需要新启动的仿真，不能与正在运行的自主探索或清扫共用测试域。箱子坐标与下面的规划图配套。程序按当前车道与箱位的几何关系触发放箱，经过箱位 45 cm 或放置满 28 秒后移除。改变清扫顺序或车道方向不会改变箱子中心坐标。

每组用三个终端，分别运行前面住宅短程测试的环境设置。三个终端使用相同的测试域和 Gazebo 地址。在每个终端设置相同的新实验目录和组名。以下示例为开启补扫的一组。另两组把 `GROUP` 改成 `clear`、`boxes`，保持 `RUN` 相同。

```bash
RUN="$PWD/cleaning_runs/home/whole_test_01"
GROUP=repair
mkdir -p "$RUN/$GROUP"
```

终端一按短程测试的方式单独启动 Gazebo。终端二启动原统计节点。

```bash
python3 src/car_chassis/scripts/coverage_metrics.py --ros-args \
  -p use_sim_time:=true -p robot:=vacuum \
  -p world_file:="$PWD/src/car_chassis/worlds/home.sdf" -p output_dir:="$RUN/$GROUP"
```

等扫地机加载且统计节点打印地面面积后，终端三运行对应组。

```bash
case "$GROUP" in
    clear)  flags=() ;;
    boxes)  flags=(--boxes --no-repair) ;;
    repair) flags=(--boxes) ;;
esac
set -o pipefail
python3 -B src/car_chassis/tools/run_whole_home.py \
  cleaning_runs/home/20261213_103353_boustrophedon/planning_map.npz "${flags[@]}" \
  2>&1 | tee "$RUN/$GROUP/cleaner.log"
```

等统计节点打印结果目录后，在终端一和终端二分别按 Ctrl+C，再运行下一组。完成三组后，用[对照分析脚本](../tools/compare_whole_home.py)核对路径、地图及回充状态，生成全屋指标、分区表和箱子附近的漏扫对比图。

```bash
python3 -B src/car_chassis/tools/compare_whole_home.py "$RUN"
```

上述命令默认实时运行。加速复现实验时，复制 `home.sdf` 到临时目录，保持 1 ms 物理步长，修改副本的 `real_time_update_rate` 为 4500，并在 `gazebo_ros_state` 插件内设置 `<update_rate>80.0</update_rate>`。Gazebo 的 `world` 传入副本绝对路径，全屋测试脚本追加 `--factor 4.5`，同步提高墙钟控制频率。统计节点仍读取几何相同的原场景文件。所有用时都按仿真时钟记录。

### 比较两版规划

按上面的方法运行两轮三组对照。第一轮对三个组均追加 `--legacy` 并使用单独的结果目录，第二轮使用默认设置。也可直接比较已经保存的住宅实验。下面这条命令读取原版和新版的结果，在新版目录生成两版指标、分区对照、剩余漏扫分解和覆盖对照图。

```bash
python3 -B src/car_chassis/tools/compare_room_plans.py \
  cleaning_runs/home/whole_1214/final cleaning_runs/home/rooms_1214/final
```

[比较脚本](../tools/compare_room_plans.py)逐组核对规划图、真值地面栅格和箱位。地图上距最近非地面格中心不超过 20 cm 的地面归为边带，包含固定家具和墙边。全屋覆盖率、重复率、清扫时长截止开始回充。分区、边带和漏扫分析使用含回充的 `passes.npz`。漏扫分解按 2.5 cm 真值栅格计算，先区分机身几何上能否覆盖，再核对带规划余量的车心位置是否与玄关四连通。该分析仅作诊断，未把场景真值送给控制器。

对绕行并补扫组，脚本还会输出 `剩余漏扫分布.png`。红色表示在仿真中保留余量仍可扫、在规划范围外且原始地图标为未知的地面。橙色为其余规划范围外的可扫漏扫，含栅格边界偏差、障碍膨胀及连通性差异。紫色为规划范围内的漏扫。计算使用圆车、默认二倍细分及原始车身清扫半径，假定保存地图与仿真坐标系重合，按两套栅格的原点和分辨率换算格心。存在定位漂移时，需先配准再做这项比较。
