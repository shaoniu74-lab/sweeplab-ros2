#!/usr/bin/env bash
# 清理本工作区的仿真、建图、导航、遥控和 RViz 进程；无需 source ROS 或 sudo。
# 预览：./kill_sim.sh --dry-run    清理：./kill_sim.sh
set -euo pipefail
SIM_WORKSPACE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec python3 - "$SIM_WORKSPACE" "$@" <<'PY'
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import signal
import sys
import time


WORKSPACE = Path(sys.argv[1]).resolve()
PROC = Path('/proc')
UID = os.getuid()
SIM_LAUNCHES = {
    'gazebo.launch.py', 'exploration.launch.py', 'slam.launch.py',
    'nav2.launch.py', 'navigation2.launch.py', 'brain.launch.py',
    'sim_side.launch.py', 'display.launch.py',
    'slam_exploration.launch.py', 'slam_cleaning.launch.py', 'random_cleaning.launch.py',
}
NODES = {
    'gazebo', 'gzserver', 'gzclient', 'rviz2',
    'robot_state_publisher', 'joint_state_publisher', 'joint_state_publisher_gui',
    'ekf_node', 'static_transform_publisher', 'spawn_entity.py',
    'pointcloud_to_laserscan_node', 'laserscan_to_pointcloud_node',
    'occupancy_grid_builder.py', 'frontier_explorer.py', 'scan_sector_mask.py',
    'coverage_cleaner.py', 'coverage_metrics.py', 'random_bounce.py',
    'fastlio_mapping', 'icp_registration_node', 'pcd2pgm_node',
    'controller_server', 'planner_server', 'smoother_server', 'behavior_server',
    'bt_navigator', 'waypoint_follower', 'velocity_smoother', 'collision_monitor',
    'lifecycle_manager', 'map_server', 'map_saver_server',
    'async_slam_toolbox_node', 'sync_slam_toolbox_node',
    'component_container', 'component_container_isolated', 'component_container_mt',
    'teleop_twist_keyboard', 'teleop_twist_keyboard.py',
}


@dataclass
class Process:
    pid: int
    ppid: int
    started: str
    argv: list
    cwd: Path
    env: dict

    def command(self):
        if not self.argv:
            return '', []
        index = 0
        if re.fullmatch(r'python(?:\d+(?:\.\d+)*)?', Path(self.argv[0]).name):
            index = 1
            if len(self.argv) <= index or self.argv[index].startswith('-'):
                return '', []
        return Path(self.argv[index]).name, self.argv[index + 1:]


def under_workspace(path):
    try:
        return Path(path).resolve().is_relative_to(WORKSPACE)
    except (OSError, ValueError):
        return False


def read_process(pid):
    p = PROC / str(pid)
    try:
        if p.stat().st_uid != UID:
            return None
        fields = (p / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None  # 僵尸已退出，只能由其父进程回收，不能再发送信号结束。
        argv = [s.decode(errors='replace') for s in (p / 'cmdline').read_bytes().split(b'\0') if s]
        try:
            cwd = (p / 'cwd').resolve(strict=True)
        except OSError:
            cwd = Path('/')
        env = {}
        for item in (p / 'environ').read_bytes().split(b'\0'):
            key, sep, value = item.partition(b'=')
            if sep and key in (b'COLCON_PREFIX_PATH', b'AMENT_PREFIX_PATH'):
                env[key.decode()] = value.decode(errors='replace')
        return Process(int(pid), int(fields[1]), fields[19], argv, cwd, env)
    except (OSError, ValueError, IndexError):
        return None


def snapshot():
    records = {}
    for p in PROC.iterdir():
        if p.name.isdigit():
            item = read_process(int(p.name))
            if item is not None:
                records[item.pid] = item
    return records


def workspace_evidence(p):
    # 只检查独立的路径参数，不对整条命令做模糊匹配。
    for arg in p.argv:
        value = arg.split(':=', 1)[-1]
        if value.startswith('/') and under_workspace(value):
            return '参数引用本工作区'
    if under_workspace(p.cwd):
        return '工作目录属于本工作区'
    # 若后来又 source 了其他工作区，优先尊重最近的 overlay。
    for key in ('COLCON_PREFIX_PATH', 'AMENT_PREFIX_PATH'):
        first = next((s for s in p.env.get(key, '').split(':') if s), '')
        if first:
            return '使用本工作区环境' if under_workspace(first) else ''
    return ''


def launcher(p):
    name, args = p.command()
    if name != 'ros2' or len(args) < 3:
        return False
    if args[0] == 'launch':
        return args[1] == 'car_chassis' and args[2] in SIM_LAUNCHES
    if args[0] == 'run':
        return args[1] in ('car_chassis', 'fast_lio', 'icp_registration',
                           'pcd2pgm', 'teleop_twist_keyboard') and args[2] in NODES
    return False


def collect():
    records = snapshot()
    excluded = set()
    pid = os.getpid()
    while pid and pid not in excluded:
        excluded.add(pid)
        pid = records[pid].ppid if pid in records else 0
    chosen = {}
    for pid, p in records.items():
        if pid in excluded:
            continue
        name, _ = p.command()
        if name not in NODES and not launcher(p):
            continue
        reason = workspace_evidence(p)
        if reason:
            chosen[pid] = (p, reason)
    # 启动器或节点创建的子进程也需要一并退出，覆盖 launch 的 respawn/组件子进程。
    changed = True
    while changed:
        changed = False
        for pid, p in records.items():
            if pid not in excluded and pid not in chosen and p.ppid in chosen:
                chosen[pid] = (p, '本工作区进程的子进程')
                changed = True
    return chosen


def alive(p):
    current = read_process(p.pid)
    return current is not None and current.started == p.started


def show(targets):
    print(f"{'PID':>8} {'PPID':>8}  {'进程':<32}  识别依据")
    for pid, (p, reason) in sorted(targets.items()):
        print(f'{pid:>8} {p.ppid:>8}  {p.command()[0]:<32}  {reason}')


def send(targets, sig):
    for p, _ in list(targets.values()):
        if not alive(p):
            continue
        try:
            os.kill(p.pid, sig)
        except ProcessLookupError:
            pass
        except PermissionError:
            print(f'无法结束 PID {p.pid}：权限不足。', file=sys.stderr)


def wait_for_exit(targets, seconds):
    deadline = time.monotonic() + seconds
    while any(alive(p) for p, _ in targets.values()) and time.monotonic() < deadline:
        time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(
        prog='kill_sim.sh',
        description='结束当前用户在本工作区启动的仿真/建图/导航及查看器进程。正常运行的相关程序也会停止。')
    parser.add_argument('--dry-run', '--check', action='store_true',
                        help='只列出目标进程，不发送信号')
    parser.add_argument('--timeout', type=float, default=3.0,
                        help='每轮正常退出等待秒数（默认 3 秒）')
    args = parser.parse_args(sys.argv[2:])
    if not 0 < args.timeout <= 60:
        parser.error('--timeout 必须大于 0 且不超过 60')
    print(f'工作区：{WORKSPACE}')
    targets = collect()
    if not targets:
        print('未发现本工作区的仿真、建图、导航或查看器进程，无需清理。')
        return 0
    show(targets)
    if args.dry_run:
        print(f'预览：共 {len(targets)} 个目标，未结束任何进程。')
        return 0

    roots = {pid: item for pid, item in targets.items() if launcher(item[0])}
    if roots:
        print('先通知 ROS 启动器退出……')
        send(roots, signal.SIGINT)
        wait_for_exit(targets, args.timeout)
    for sig, delay in ((signal.SIGINT, args.timeout),
                       (signal.SIGTERM, args.timeout), (signal.SIGKILL, 1.0)):
        targets.update(collect())
        pending = {pid: item for pid, item in targets.items() if alive(item[0])}
        if not pending:
            break
        print(f'向 {len(pending)} 个进程发送 {signal.Signals(sig).name}……')
        send(pending, sig)
        wait_for_exit(pending, delay)
    remaining = {pid: item for pid, item in targets.items() if alive(item[0])}
    remaining.update(collect())
    if remaining:
        print('以下进程仍在运行：', file=sys.stderr)
        show(remaining)
        return 1
    print('清理完成，本工作区相关进程已退出。')
    return 0


sys.exit(main())
PY
