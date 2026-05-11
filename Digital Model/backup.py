import numpy as np
import trimesh
import matplotlib.pyplot as plt

from perlin_noise import PerlinNoise
from mpl_toolkits.mplot3d import Axes3D                    
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  
from collections import defaultdict, deque

from map import map, mesh, normals, triangles, X_verts, Y_verts, Z_verts, x_edges, y_edges, SIZE, STEP
from target import target
from node import node

def calculate_reflected_vectors(rays: np.array, normals: np.array):
    pass

# Вычисление лучей
rays = target.generate_rays()

# Источник 
source = np.array([target.x, target.y, target.h])

# Приемники
diff_x = np.abs(x_edges[0] - node.x)
diff_y = np.abs(y_edges[0] - node.y)
receiver_x = x_edges[diff_x.argmin()]
receiver_y = y_edges[diff_y.argmin()]
node.z = map[diff_x.argmin(), diff_y.argmin()]
receiver = np.array([node.x, node.y, node.z])

# Массив начал: все одинаковые
origins = np.tile(source, (len(rays), 1))

# Прямая видимость источника с приемником
vector = receiver - source
distance = np.linalg.norm(vector)
direction = vector / distance

loc_first, _, _ = mesh.ray.intersects_location(
    ray_origins=[source],
    ray_directions=[direction],
    multiple_hits=False
)

if len(loc_first) == 0:
    blocked = False
else:
    dist_to_hit = np.linalg.norm(loc_first[0] - source)
    if abs(dist_to_hit - distance) < STEP:
        blocked = False
    else:
        blocked = True

if not blocked:
    los_ray = direction
    detection_results = node.detect(source, direction, distance)
    print("Прямая видимость есть!")
    for ch, res in detection_results.items():
        if res['detected']:
            print(f"Канал {ch}: обнаружен, угол {res['angle_deg']:.2f}°")
    direct_hit = receiver
else:
    los_point = loc_first[0] if len(loc_first) > 0 else None
    print("Нет прямой видимости")
    print(los_point, receiver)

# Поиск первых пересечений
locations, index_ray, index_tri = mesh.ray.intersects_location(
    ray_origins=origins,
    ray_directions=rays,
    multiple_hits=False
)

# Векторы отражений
incident_dirs = rays[index_ray] # Выделяем попавшие лучи
hit_origins   = locations
hit_normals   = normals[index_tri] # Выделяем нормали

dot = np.sum(hit_normals * incident_dirs, axis=1, keepdims=True)
reflected_dirs = incident_dirs - 2.0 * dot * hit_normals
reflected_dirs = reflected_dirs / np.linalg.norm(reflected_dirs, axis=1, keepdims=True)

# Прямая видимость с первым отражением

if __name__ == '__main__':
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 1. Поверхность ландшафта (слегка прозрачная, чтобы видеть подземные лучи? Но они все над землёй)
    surf = ax.plot_surface(X_verts, Y_verts, Z_verts,
                        cmap='terrain', alpha=0.75, linewidth=0, antialiased=True)
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Высота (м)')

    # 2. Источник звука
    ax.scatter(source[0], source[1], source[2],
            color='red', s=100, marker='o', label='Источник', zorder=5)

    # 3. Лучи, которые достигли поверхности
    # Цвета для разных лучей можно взять из палитры
    num_hits = len(locations)
    colors = plt.cm.viridis(np.linspace(0, 1, num_hits))

    for i in range(num_hits):
        ray_idx = index_ray[i]
        dir_vec = rays[ray_idx]          
        hit_point = locations[i]
        
        # Рисуем отрезок от источника до точки удара
        ax.plot([source[0], hit_point[0]],
                [source[1], hit_point[1]],
                [source[2], hit_point[2]],
                color=colors[i], linewidth=0.8, alpha=1)
        
        # Можно поставить маленькую точку в месте удара
        ax.scatter(hit_point[0], hit_point[1], hit_point[2],
                color=colors[i], s=20, edgecolors='black', linewidth=0.3)

# ----- Визуализация приёмника и LOS (всегда) -----
    # Синяя точка — приёмник
    ax.scatter(receiver[0], receiver[1], receiver[2],
               color='blue', s=80, marker='o', zorder=6, label='Приёмник')

    # Луч прямой видимости (даже если заблокирован — рисуем для дебага)
    if not blocked:
        # Сплошная зелёная линия — LOS свободен
        ax.plot([source[0], receiver[0]],
                [source[1], receiver[1]],
                [source[2], receiver[2]],
                color='lime', linewidth=2.5, label='Прямой луч (LOS)')
    else:
        # Пунктирная красная линия — блокировка
        ax.plot([source[0], receiver[0]],
                [source[1], receiver[1]],
                [source[2], receiver[2]],
                color='red', linestyle='--', linewidth=2, label='Прямой луч (заблокирован)')
        # Дополнительно показываем точку первого препятствия (если найдена)
        if los_point is not None:
            ax.scatter(los_point[0], los_point[1], los_point[2],
                       color='orange', s=60, marker='x', label='Препятствие')

    ax.set_xlabel('X (м)')
    ax.set_ylabel('Y (м)')
    ax.set_zlabel('Z (м)')

    # Масштабируем оси одинаково? Необязательно, но можно задать пределы
    ax.set_xlim(0, SIZE)
    ax.set_ylim(0, SIZE)
    ax.set_zlim(0, max(300, source[2]+50))

    plt.tight_layout()
    plt.show()