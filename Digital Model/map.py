# Генерация ландшафта, стратегической карты и карты поверхностей для трассировки лучей

import trimesh
import numpy as np
import matplotlib.pyplot as plt

from perlin_noise import PerlinNoise

# Начальные настройки
SIZE = 5000
XMIN, XMAX, YMIN, YMAX = 0, SIZE, 0, SIZE

SIZE = 5000
STEP = 25
n = SIZE // STEP                 

x_edges = np.linspace(0, SIZE, n+1)
y_edges = np.linspace(0, SIZE, n+1)
X_verts, Y_verts = np.meshgrid(x_edges, y_edges)

values = np.empty((n, n), dtype=float)

# Параметры генерации ландшафта
N = 3    # Кол-во октав шума генерации ландшафта
H = 150   # Базовая высота
A = 850  # Примерный перепад высот 
p = 0.5  # Пресистенция

L = max(XMAX, YMAX) / 8 # Мера холмистости
f = 1/L

# Функция генерации ландшафта
noise = PerlinNoise(octaves=N, seed=4522) # Базовый шум

def perlin_noise_landscape(values: np.ndarray) -> np.ndarray:
    scales = [f * (2 ** octave) for octave in range(N)]
    for row in range(n):
        for col in range(n):
            noise_value = H
            for octave, scale in enumerate(scales):
                noise_value += A * (p ** octave) * noise([scale * row, scale * col])
            values[row, col] = noise_value
    return values

map = perlin_noise_landscape(values)


# Билинейная интерполяция Z_centers на углы
from scipy.interpolate import RegularGridInterpolator

# Координаты центров ячеек
x_centers = (x_edges[:-1] + x_edges[1:]) / 2
y_centers = (y_edges[:-1] + y_edges[1:]) / 2

# Интерполятор по сетке центров
interp = RegularGridInterpolator(
    (x_centers, y_centers), map.T,
    method='linear', bounds_error=False, fill_value=None
)

# Точки для интерполяции – вершины (углы)
points = np.array([X_verts.ravel(), Y_verts.ravel()]).T
Z_verts = interp(points).reshape(X_verts.shape)

# 3. Построение треугольников и вычисление нормалей
triangles = []
normals = []

def compute_normal(v1, v2, v3):
    """Нормаль к треугольнику (v1, v2, v3) с ориентацией: положительная Z-компонента"""
    a = np.array(v2) - np.array(v1)
    b = np.array(v3) - np.array(v1)
    n = np.cross(a, b)

    if n[2] < 0:
        n = -n
    norm = np.linalg.norm(n)
    if norm == 0:
        return np.array([0,0,1])
    return n / norm

# Преобразуем сетку вершин в плоский список для индексации
verts_x = X_verts.ravel()
verts_y = Y_verts.ravel()
verts_z = Z_verts.ravel()
num_verts = len(verts_x)

for i in range(n):      # По строкам вершин (0..n-1)
    for j in range(n):  # По столбцам вершин
        idx00 = i * (n+1) + j
        idx01 = i * (n+1) + (j+1)
        idx10 = (i+1) * (n+1) + j
        idx11 = (i+1) * (n+1) + (j+1)

        # Первый треугольник
        v1 = (verts_x[idx00], verts_y[idx00], verts_z[idx00])
        v2 = (verts_x[idx10], verts_y[idx10], verts_z[idx10])
        v3 = (verts_x[idx11], verts_y[idx11], verts_z[idx11])
        tri1 = [idx00, idx10, idx11]
        triangles.append(tri1)
        normals.append(compute_normal(v1, v2, v3))

        # Второй треугольник (общее ребро idx00 - idx11)
        v1 = (verts_x[idx00], verts_y[idx00], verts_z[idx00])
        v2 = (verts_x[idx11], verts_y[idx11], verts_z[idx11])
        v3 = (verts_x[idx01], verts_y[idx01], verts_z[idx01])
        tri2 = [idx00, idx11, idx01]
        triangles.append(tri2)
        normals.append(compute_normal(v1, v2, v3))

print(f"Создано {len(triangles)} треугольников")

# Формируем массив вершин (N, 3)
vertices = np.column_stack([X_verts.ravel(), Y_verts.ravel(), Z_verts.ravel()])
normals = np.array(normals)
faces = np.array(triangles)

# Создаём меш trimesh с упаковкой объемов в виде дерева BVH
mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

if __name__ == '__main__':
    # Построение контуров
    plt.figure(figsize=(12, 10))

    cs = plt.contour(X_verts, Y_verts, Z_verts, levels=20, colors='black', linewidths=0.8)
    plt.clabel(cs, inline=True, fontsize=8, fmt='%d')
    plt.contourf(X_verts, Y_verts, Z_verts, cmap='terrain', levels=20, alpha=0.92)
    plt.colorbar(label='Высота (м)')
    plt.gca().set_aspect('equal')
    plt.title('Карта высот')

    plt.show()