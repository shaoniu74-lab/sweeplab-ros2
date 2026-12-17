"""住宅场景的几何、资源和可达性回归，无需启动 Gazebo。"""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tools'))
import build_home
from compare_room_plans import mapped_floor
from home_rooms import report, room_masks
from coverage_cleaner import ROBOT_BODIES, body_kernel, cspace_free
from coverage_metrics import CoverageModel, body_clearance, rasterize, world_shapes

HOME = ROOT / 'worlds' / 'home.sdf'
VACUUM = ROBOT_BODIES['vacuum']


def test_installed_world_matches_generator():
    assert ET.tostring(ET.parse(HOME).getroot()) == ET.tostring(
        ET.fromstring(ET.tostring(build_home.build().getroot())))


def test_home_assets_and_shapes():
    world = ET.parse(HOME).find('world')
    assert world.find("plugin[@filename='libgazebo_ros_state.so']") is not None
    assert not world.findall('.//include')
    meshes = {e.text for e in world.findall('.//visual/geometry/mesh/uri')}
    assert meshes
    for scale in world.findall(".//visual/geometry/mesh/scale"):
        assert min(map(float, scale.text.split())) > 0
    for uri in meshes:
        path = ROOT / uri.removeprefix('model://car_chassis/')
        for ref in ET.parse(path).findall('.//{*}image/{*}init_from'):
            assert (path.parent / ref.text).is_file()
    shapes = world_shapes(HOME)
    assert len(shapes) == len(world.findall('.//collision')) - 1  # 仅排除地平面
    assert sum(s['name'].startswith('chair_') and s['z0'] < .1 for s in shapes) == 16
    assert min(body_clearance(0, 0, 0, s, VACUUM) for s in shapes if s['z0'] < .1) > .2


@pytest.mark.parametrize('world, area', [('home.sdf', 59.229), ('car_world.sdf', 84.265)])
def test_floor_enclosed_and_dock_clear(world, area):
    m = CoverageModel(world_shapes(ROOT / 'worlds' / world), (0, 0),
                      body=VACUUM, robot_height=.10)
    assert m.floor[m.cell(0, 0)] and not m.floor[0, 0]
    assert m.summary()['floor_area_m2'] == pytest.approx(area, abs=.005)


def test_room_access_and_under_bed_clearance():
    model = CoverageModel(world_shapes(HOME), (0, 0), body=VACUUM, robot_height=.1)
    mask = rasterize(model.collide, model.x0, model.y0, model.res, model.H, model.W)
    free = cspace_free(mask, *body_kernel(model.res, 0, VACUUM, .05))
    _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    dock_label = labels[model.cell(0, 0)]
    assert dock_label
    x, y = build_home.DOCK
    for u, v in [(2.45, 3.7), (4.05, .9), (7.68, 1.76), (10.2, 3.5),
                 (2.66, 4.97), (4.64, 4.94), (5.15, 7.), (7.25, 6.85), (11.48, 5.7)]:
        assert labels[model.cell(u-x, y-v)] == dock_label, (u, v)
    assert not free[model.cell(1.13-x, y-1.57)]  # 主卧落地床
    assert not mask[model.cell(4.05-x, y-.95)]  # 次卧床底


def test_room_masks_partition_connected_floor():
    model = CoverageModel(world_shapes(HOME), (0, 0), body=VACUUM, robot_height=.1)
    masks = room_masks(vars(model))
    assert len(masks) == 12
    assert all(mask.any() for mask in masks.values())
    np.testing.assert_array_equal(sum(masks.values()), model.floor)
    assert masks['玄关'][model.cell(0, 0)]


@pytest.mark.parametrize('corners', [False, True])
def test_map_projection_separates_unknown_disconnected_and_outside(tmp_path, corners):
    # 地图覆盖 [-1, 2) × [-1, 1)，真值图向左和向下各多 25 cm。
    data = np.zeros((40, 60), dtype=np.int8)
    data[:, 30] = 100
    data[25:35, :10] = -1
    np.savez(tmp_path/'planning_map.npz', data=data, ox=-1., oy=-1., res=.05)
    metrics = {'settings': {'dock': [0., 0.], 'body_shape': VACUUM},
               'run_info': {'plan_margin_m': .05}}
    grid = dict(floor=np.ones((90, 130), bool), res=.025, x0=-1.25, y0=-1.25)
    if corners:
        metrics['run_info']['corner_grid'] = True
    mapped, unknown = mapped_floor((tmp_path, metrics, [], grid))
    assert mapped[50, 50] and not mapped[50, 100]  # 充电点和隔墙对侧
    assert not mapped[70, 20] and unknown[70, 20]
    assert not mapped[:, :10].any() and not unknown[:, :10].any()
    assert unknown.sum() == 400
    assert unknown[60:80, 10:30].all()  # 规划图平移不影响原图未知格的位置


def test_room_report_counts_cover_once_and_distinguishes_unreachable(tmp_path):
    model = CoverageModel(world_shapes(HOME), (0, 0), body=VACUUM, robot_height=.1)
    (tmp_path / 'metrics.json').write_text('{"world_file":"home.sdf"}')
    masks = room_masks(vars(model))
    passes = 2 * masks['玄关'].astype(int)
    np.savez_compressed(tmp_path / 'passes.npz', floor=model.floor, reach=model.reach,
                        res=model.res, x0=model.x0, y0=model.y0, passes=passes)
    rows = {name: values for name, *values in report(tmp_path)}
    assert rows['玄关'][2:] == [0., 100., 0.]
    assert rows['次卧'][3] == 0.
    assert 0 < rows['次卧'][4] < rows['次卧'][2]
    assert sum(row[0] for row in rows.values()) == pytest.approx(
        model.floor.sum() * model.res**2, abs=.006)
