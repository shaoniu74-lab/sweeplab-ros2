#!/usr/bin/env python3
"""生成家用扫地机住宅场景。布局依据、尺寸假设见 worlds/home.md。

平面坐标以左上角为起点，u 向右、v 向下，单位米。模型内部仍用 Gazebo
右手系。房间和家具随充电点平移，保留项目所有入口的 (0,0) 出生点。
"""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DOCK = (9.55, 6.42)
PI = math.pi
WHITE, EDGE, OAK = 'f2efe5', '485862', 'a76b45'
JADE, TILE, GLASS = '337d79', 'b7d1cc', '91bfcc'


def xyz(*values):
    return ' '.join(f'{v:.7g}' for v in values)


def sub(parent, tag, text=None, **attrs):
    node = ET.SubElement(parent, tag, attrs)
    node.text = text
    return node


def paint(visual, color):
    mat = sub(visual, 'material')
    rgb = xyz(*(c/255 for c in bytes.fromhex(color)), 1)
    sub(mat, 'ambient', rgb)
    sub(mat, 'diffuse', rgb)
    sub(mat, 'specular', '0.08 0.08 0.08 1')


class Item:
    def __init__(self, world, name, u, v, yaw=0):
        model = sub(world, 'model', name=name)
        sub(model, 'static', 'true')
        sub(model, 'pose', xyz(u-DOCK[0], DOCK[1]-v, 0, 0, 0, yaw))
        self.link = sub(model, 'link', name='link')

    def mesh(self, key, scale=(1, 1, 1), z=0, dx=0, dy=0):
        name = f'aws_{key}_01_visual.DAE'
        assert (ROOT / 'meshes/home/meshes' / name).is_file()
        visual = sub(self.link, 'visual', name='aws_' + key)
        sub(visual, 'pose', xyz(dx, dy, z, 0, 0, 0))
        mesh = sub(sub(visual, 'geometry'), 'mesh')
        sub(mesh, 'uri', 'model://car_chassis/meshes/home/meshes/' + name)
        sub(mesh, 'scale', xyz(*scale))

    def box(self, x, y, bottom, w, d, h, color=None, solid=True, cylinder=False):
        # color=None 仅生成包围体，细节由 DAE 表现。地板、软装等可仅显示。
        for tag, enabled in [('visual', color), ('collision', solid)]:
            if not enabled:
                continue
            node = sub(self.link, tag, name=f'{tag}_{len(self.link)}')
            sub(node, 'pose', xyz(x, y, bottom+h/2, 0, 0, 0))
            geom = sub(node, 'geometry')
            if cylinder:
                cyl = sub(geom, 'cylinder')
                sub(cyl, 'radius', xyz(w/2))
                sub(cyl, 'length', xyz(h))
            else:
                sub(sub(geom, 'box'), 'size', xyz(w, d, h))
            if tag == 'visual':
                paint(node, color)

    def decor(self, x, y, z, w, d, h, color, tilt=0, yaw=0):
        # 仅做装饰，放在台面上方，远离扫地机通行高度。
        node = sub(self.link, 'visual', name=f'detail_{len(self.link)}')
        sub(node, 'pose', xyz(x, y, z, 0, tilt, yaw))
        sub(sub(sub(node, 'geometry'), 'box'), 'size', xyz(w, d, h))
        paint(node, color)

    def plant(self, x, y, z):
        self.box(x, y, z, .16, .16, .16, 'b46c51', False, True)
        for i in range(8):
            a = i*PI/4
            self.decor(x+.062*math.cos(a), y+.062*math.sin(a), z+.23,
                       .064, .028, .225, ['386947', '618c56', '739962'][i % 3],
                       .47 if i % 2 else .92, a)

    def legs(self, x, y, size, h, color=None):
        for a in (-x, x):
            for b in (-y, y):
                self.box(a, b, 0, size, size, h, color)


def shell(world):
    # 一整块物理平面跨越房间接缝；不同地板材质只做显示。
    base = ET.parse(ROOT / 'worlds/car_world.sdf').getroot().find('world')
    for tag in ('physics', 'plugin'):
        world.append(base.find(tag))
    ground = base.find("model[@name='ground_plane']")
    link = ground.find('link')
    link.remove(link.find('visual'))
    world.append(ground)
    scene = sub(world, 'scene')
    sub(scene, 'ambient', '0.56 0.57 0.59 1')
    sub(scene, 'background', '0.22 0.28 0.32 1')
    for flag in ('shadows', 'grid', 'origin_visual'):
        sub(scene, flag, 'false')
    sun = sub(world, 'light', name='daylight', type='directional')
    sub(sun, 'diffuse', '0.55 0.52 0.49 1')
    sub(sun, 'specular', '0.12 0.12 0.12 1')
    sub(sun, 'direction', '0.35 0.45 -1')
    cam = sub(sub(world, 'gui'), 'camera', name='gzclient_camera')
    sub(cam, 'pose', xyz(6.25-DOCK[0], DOCK[1]-4.2-4.0, 14.7, 0, 1.294, PI/2))

    floor = Item(world, 'floor_finishes', *DOCK)
    def panel(u, v, u2, v2, color):
        floor.box((u+u2)/2-DOCK[0], DOCK[1]-(v+v2)/2, -0.049,
                  u2-u, v2-v, 0.05, color, False)
    # FloorB 的三块网格与卧室、客厅和餐区边界相同。
    floor.mesh('FloorB', z=.001, dx=-DOCK[0], dy=DOCK[1])
    rug = Item(world, 'woven_rug', 10.77, 2.42)
    for i, color in enumerate(['907f6a', 'e7d8bd', 'a69a82', 'e0d4b9']):
        rug.box(0, 0, .002+i*.001, 1.78-i*.072, 2.40-i*.072, .001, color, False)
    for i in range(6):
        rug.box(0, (i-2.5)*.35, .006, 1.55, .014, .001, 'bcaa90', False)
    mat = Item(world, 'entrance_mat', 9.94, 6.65)
    mat.box(0, 0, .002, .94, .52, .002, 'ae7959', False)
    panel(8.9, 5.95, 11, 7.05, 'dfd5c4')
    panel(11, 4.3, 12.5, 7.05, 'd8d3c7')
    panel(1.45, 4.3, 5.95, 6.15, TILE)
    panel(4.55, 6.15, 5.95, 8.45, 'bacccb')
    panel(5.95, 5.95, 8.9, 8.45, 'e3dccb')

    # 湿区用视觉分缝，地面不增加实体台阶。
    for u, v, w, h, tint in [(1.45, 4.3, 4.50, 1.85, '8eb0ab'),
                             (4.55, 6.15, 1.40, 2.30, '90adac'),
                             (5.95, 5.95, 2.95, 2.50, 'c6bdad')]:
        for i in range(1, math.ceil(w/.55)):
            floor.decor(u+i*.55-DOCK[0], DOCK[1]-v-h/2, .002, .012, h, .001, tint)
        for i in range(1, math.ceil(h/.55)):
            floor.decor(u+w/2-DOCK[0], DOCK[1]-v-i*.55, .002, w, .012, .001, tint)

    # 剖视墙，去掉屋顶；墙帽和玻璃窗不改变地面可通行范围。
    def wall(label, x, y, a, b, t=.12, window=False):
        item = Item(world, label, (x+a)/2, (y+b)/2)
        w, d = a-x+t, b-y+t
        h = .78 if window else 1.12
        item.box(0, 0, 0, w, d, h, WHITE)
        item.box(0, 0, h, w, d, .028, EDGE, False)
        if window:
            item.mesh('RoomWindow', (1, math.hypot(a-x, b-y)/2.35, .55), h+.03)

    wall('north', 0, 0, 8.9, 0, .18)
    wall('west', 0, 0, 0, 4.3, .18)
    wall('master_south', 0, 4.3, 2.23, 4.3)
    wall('bath_divider_top', 3.27, 4.3, 4.48, 4.3)
    wall('bath_corner', 5.55, 4.3, 5.95, 4.3)
    wall('bedroom_1', 2.95, 0, 2.95, 3.1)
    wall('bedroom_2', 5.9, 0, 5.9, 3.1)
    wall('bedroom_3', 8.9, 0, 8.9, 3.1)
    wall('wardrobe_wall', 2.95, 3.1, 4.62, 3.1)
    wall('door_jamb', 5.76, 3.1, 6.08, 3.1)
    wall('study_wall', 7.22, 3.1, 8.9, 3.1)
    wall('bath_west', 1.45, 4.3, 1.45, 6.15, .18)
    wall('bath_divider', 3.86, 4.3, 3.86, 6.15)
    wall('bath_east', 5.95, 4.3, 5.95, 6.15)
    wall('bath_south', 1.45, 6.15, 5.95, 6.15, .16)
    wall('utility_west', 4.55, 6.15, 4.55, 8.45, .16)
    wall('utility_return', 5.95, 7.28, 5.95, 8.45)
    wall('kitchen_south', 4.55, 8.45, 8.9, 8.45, .18)
    wall('kitchen_side', 8.9, 5.95, 8.9, 8.45, .16)
    wall('entry_closed', 8.9, 7.05, 12.5, 7.05, .18)
    wall('store_top', 11, 4.48, 12.5, 4.48, .16)
    wall('store_jamb', 11, 4.48, 11, 5.16)
    wall('store_side', 11, 6.23, 11, 7.05)
    wall('living_north', 8.9, .85, 12.5, .85, .18)
    wall('living_window', 12.5, .85, 12.5, 4.48, .18, True)
    wall('store_east', 12.5, 4.48, 12.5, 7.05, .18)
    front = Item(world, 'entrance', 9.94, 6.95)
    front.box(0, 0, .01, 1.03, .035, 1.1, OAK, False)
    front.box(.36, .035, .82, .16, .045, .035, 'ead089', False)
    for i, u in enumerate([1.5, 4.47, 7.4, 10.7]):
        win = Item(world, f'window_{i}', u, .85 if i == 3 else 0, PI/2)
        win.mesh('RoomWindow', (1, .85, .48), 1.15)


def furnish(world):
    def cabinet(name, key, u, v, w, d, h, yaw=0, scale=(1, 1, 1)):
        obj = Item(world, name, u, v, yaw)
        obj.mesh(key, scale)
        obj.box(0, 0, 0, w, d, h)
        return obj

    # 主卧落地床架，次卧抬高 15 cm，扫地机能穿过床底。
    cabinet('master_bed', 'Bed', 1.13, 1.57, 1.75, 2.0, .48, PI/2, (.86, 1, 1))
    night = cabinet('nightstand', 'NightStand', .39, 2.92, .74, .48, .68, PI/2)
    night.plant(0, 0, .682)
    cabinet('wardrobe_1', 'Wardrobe', .96, 3.88, 1.6, .64, 2.14, PI, (1.6, 1, 1))
    bed = Item(world, 'raised_bed', 4.05, .95, PI/2)
    bed.mesh('Bed', (.63, .96, .83), .15)
    bed.legs(.51, .87, .105, .15, OAK)
    bed.box(0, 0, .15, 1.27, 1.92, .45)
    cabinet('wardrobe_2', 'Wardrobe', 3.8, 2.69, 1.4, .64, 2.14, PI, (1.4, 1, 1))
    cabinet('wardrobe_3', 'Wardrobe', 8.05, 2.69, 1.4, .64, 2.14, PI, (1.4, 1, 1))
    guest = Item(world, 'guest_bed', 7.85, .79, -PI/2)
    guest.mesh('Bed', (.51, .92, .85))
    guest.box(0, 0, 0, 1.04, 1.84, .46)

    def chair(name, u, v, yaw):
        obj = Item(world, name, u, v, yaw)
        obj.mesh('ChairA')
        obj.legs(.185, .203, .056, .39)
        obj.box(0, 0, .39, .44, .48, .05)

    desk = Item(world, 'desk', 6.25, 1.22)
    desk.mesh('ReadingDesk')
    desk.legs(.222, .536, .058, .714)
    desk.box(0, 0, .714, .53, 1.15, .03)
    chair('desk_chair', 6.65, 1.22, 0)

    desk.box(-.04, 0, .745, .30, .40, .025, EDGE, False)
    desk.box(-.18, 0, .77, .02, .40, .255, EDGE, False)
    desk.box(-.167, 0, .789, .009, .36, .214, GLASS, False)
    # 客厅低脚沙发、茶几、壁挂电视。茶几下面有 32 cm 净空。
    sofa = Item(world, 'sofa', 11.85, 2.47)
    sofa.box(0, 0, 0, .90, 2.46, .29, '28575a')
    sofa.box(.36, 0, .29, .18, 2.46, .58, JADE)
    for y in (-1.155, 1.155):
        sofa.box(-.06, y, .29, .76, .15, .32, JADE, False)
    for y in (-.72, 0, .72):
        sofa.box(-.09, y, .29, .71, .704, .15, '69aaa4', False)
        sofa.box(.21, y, .44, .16, .704, .35, '559894', False)
    for y, color in [(-.91, 'd59957'), (.91, 'f9ebcd')]:
        sofa.box(.055, y, .45, .14, .32, .29, color, False)
    coffee = Item(world, 'coffee', 10.72, 2.39)
    coffee.legs(.20, .46, .055, .32, EDGE)
    coffee.box(0, 0, .32, .55, 1.08, .055, OAK)
    coffee.box(0, .25, .375, .21, .29, .035, '325564', False)
    coffee.box(0, .25, .410, .18, .26, .025, 'efce93', False)
    coffee.box(0, -.23, .375, .105, .105, .105, WHITE, False, True)
    tv = Item(world, 'living_tv', 9.01, 2.00)
    tv.mesh('TV', z=.68)
    tv.box(.04, 0, .68, .08, 1.35, .8)
    console = cabinet('tv_console', 'ShoeRack', 9.15, 2, 1.65, .34, .5, PI/2, (1.84, 1.1, .44))
    console.plant(.61, 0, .50)
    cabinet('armchair', 'SofaB', 11.88, 3.98, .72, .84, .48, PI/2)

    # 餐桌与四把独立餐椅，雷达与统计都能看见单独的桌椅腿。
    dining = Item(world, 'dining_table', 8.70, 4.89)
    dining.mesh('KitchenTable', (1, .86, 1))
    dining.legs(.215, .597, .105, .74)
    dining.box(0, 0, .74, .70, 1.55, .06)
    for i, v in enumerate((4.48, 5.31)):
        for x in (-.2, .2):
            dining.box(x, 4.89-v, .80, .245, .245, .014, 'fdfcf9', False, True)
            dining.box(x, 4.89-v, .814, .195, .195, .005, 'a6c1c2', False, True)
        chair(f'chair_L{i}', 8.04, v, PI)
        chair(f'chair_R{i}', 9.36, v, 0)

    kitchen = Item(world, 'kitchen', 7.47, 7.26, PI)
    kitchen.mesh('KitchenCabinet', (.99, .68, 1))
    kitchen.box(-.98, 0, 0, .6, 2.19, .90)
    kitchen.box(.30, .89, 0, 1.96, .41, .90)
    kitchen.decor(-.98, -.42, .915, .46, .64, .025, '263336')
    for y in (-.57, -.27):
        kitchen.box(-.98, y, .929, .215, .215, .007, '879292', False, True)
        kitchen.box(-.98, y, .936, .188, .188, .003, '34393a', False, True)
    kitchen.plant(.98, .85, .916)
    hood = Item(world, 'extractor', 8.45, 6.88, PI)
    hood.mesh('Rangehood', (1, .75, .85), 1.34)
    cabinet('fridge', 'Refrigerator', 6.41, 4.97, .98, .75, 1.81,
            PI/2, (.94, .9, .92))
    cabinet('entry_shoes', 'ShoeRack', 10.73, 6.58, .61, .31, 1.14, -PI/2, (.68, 1, 1))
    cabinet('store_shelves', 'Wardrobe', 12.04, 5.74, 1.95, .64, 2.14,
            -PI/2, (1.95, 1, 1))
    washer = Item(world, 'washer', 5.15, 7.98)
    washer.box(0, 0, 0, .65, .65, .92, 'f9faf8')
    washer.box(0, .327, .10, .50, .02, .62, EDGE, False)
    washer.box(0, 0, .92, .54, .53, .01, '889fa8', False)
    for i, u in enumerate([1.88, 5.52]):
        sink = Item(world, f'basin_{i}', u, 5.56)
        sink.box(0, 0, 0, .58, .8, .78, OAK)
        sink.box(0, 0, .78, .62, .83, .08, WHITE)
        sink.box(0, 0, .86, .39, .56, .016, '8dacad', False)
        sink.decor(0, -.26, .94, .04, .04, .16, EDGE)
        sink.decor(0, -.19, 1.01, .04, .18, .03, EDGE)
        wc = Item(world, f'wc_{i}', u+(.79 if i == 0 else -.79), 5.66)
        wc.box(0, 0, 0, .405, .62, .4)
        wc.box(0, -.12, 0, .37, .37, .39, 'f4f5f0', False)
        wc.box(0, .07, 0, .404, .404, .40, 'fafbfa', False, True)
        wc.box(0, .07, .4, .28, .28, .01, 'a2bcc3', False, True)
        wc.box(0, -.24, .40, .40, .16, .35, WHITE)
    charger = Item(world, 'charger', 9.045, DOCK[1])
    charger.box(0, 0, 0, .12, .41, .24, EDGE)
    charger.box(.061, 0, .16, .01, .16, .03, '53efb0', False)


def build():
    sdf = ET.Element('sdf', version='1.6')
    sdf.append(ET.Comment(' Generated by tools/build_home.py. Sources and assumptions: worlds/home.md '))
    world = sub(sdf, 'world', name='home')
    shell(world)
    furnish(world)
    ET.indent(sdf)
    return ET.ElementTree(sdf)


if __name__ == '__main__':
    build().write(ROOT / 'worlds/home.sdf', encoding='utf-8', xml_declaration=True)
