# 生成静态地图（根据世界里的墙的位置）
# 布局：10m x 10m 房间，四面围墙 + 两道内部竖墙，形成 S 形过道
res = 0.05
xmin, xmax, ymin, ymax = -5.0, 5.0, -5.0, 5.0
w = int((xmax - xmin) / res)
h = int((ymax - ymin) / res)
grid = [[254] * w for _ in range(h)]


def mark(cx, cy, sx, sy):
    # 把世界坐标 (cx,cy) 为中心、尺寸 (sx,sy) 的矩形涂成障碍(0)
    x0 = max(0, int((cx - sx / 2 - xmin) / res))
    x1 = min(w, int((cx + sx / 2 - xmin) / res))
    y0 = max(0, int((ymax - (cy + sy / 2)) / res))
    y1 = min(h, int((ymax - (cy - sy / 2)) / res))
    for py in range(y0, y1):
        for px in range(x0, x1):
            grid[py][px] = 0


# 四面围墙（厚 0.3，长 10）
mark(0, 4.85, 10.0, 0.3)      # 北墙
mark(0, -4.85, 10.0, 0.3)     # 南墙
mark(-4.85, 0, 0.3, 10.0)     # 西墙
mark(4.85, 0, 0.3, 10.0)      # 东墙

# 内部两道竖墙（厚 0.3，长 6.4），形成 S 形过道
mark(-2.0, -1.5, 0.3, 6.4)    # 墙 A
mark(2.0, 1.5, 0.3, 6.4)      # 墙 B

with open('car_world_map.pgm', 'wb') as f:
    f.write(f'P5\n{w} {h}\n255\n'.encode())
    for row in grid:
        f.write(bytes(row))
print('map generated:', w, 'x', h)
