import numpy as np
import trimesh

class Node:
    def __init__(self, x, y, sensitivity=1e-12):
        # Координаты микрофона
        self.x = x
        self.y = y
        self.z = 0

        # Направленность микрофона, телесный угол
        self.d = np.pi / 3

        # Чувствительность
        self.sensitivity = sensitivity

        # Единичные векторы каналов
        self.channels = {
            'N': np.array([0, 1, 0]),
            'S': np.array([0,-1, 0]),
            'E': np.array([1, 0, 0]),
            'W': np.array([-1,0, 0])
        }
        
        self.logs = [] # Логи по данным

    def detect(self, source, direction, distance, eps=1e-6):
        """
        Проверяет для каждого канала, попал ли прямой луч (от source к точке source + direction*distance) 
        в его диаграмму направленности и достаточен ли уровень.
        Возвращает словарь с результатами.
        """
        # Мощность в точке приёма (пропорциональна 1/distance^2)
        power = 1.0 / (distance ** 2)   # нормированная, без учёта поглощения

        results = {}
        for name, axis in self.channels.items():
            # Угол между направлением прихода (direction) и осью канала
            cos_angle = np.dot(direction, axis)

            # Избегаем ошибок округления
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.arccos(cos_angle)

            # Попадание в конус (основной лепесток)
            in_cone = (angle <= self.d)

            # Проверка энергетического порога
            detected = in_cone and (power >= self.sensitivity)

            results[name] = {
                'detected': detected,
                'angle_deg': np.degrees(angle),
                'power': power,
                'in_cone': in_cone
            }
        return results
    
    def write(self, results):
        self.logs.append(results)
    
    def build_sensor_mesh(self, radius=250.0, sphere_subdivisions=3):
        """
        Создаёт сферу вокруг приёмника и определяет для каждой грани,
        к какому каналу (или None) она относится.
        Возвращает:
            sensor_mesh : trimesh.Trimesh
            face_to_channel : dict {face_index: channel_name}
        """
        center = np.array([self.x, self.y, self.z])  

        # Базовая сфера
        sensor = trimesh.creation.icosphere(subdivisions=sphere_subdivisions, radius=radius)

        # Переносим в точку приёмника
        sensor.apply_translation(center)
        
        face_centers = sensor.triangles_center  # (N_faces, 3)

        # Направления от центра к центрам граней (единичные)
        dirs = face_centers - center
        dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        
        face_to_channel = {}
        for face_idx, d in enumerate(dirs):
            best_channel = None
            max_cos = -1.0
            for ch_name, axis in self.channels.items():
                cos_ang = np.dot(d, axis)
                if cos_ang > max_cos and cos_ang >= np.cos(self.d):  # попадает в конус
                    max_cos = cos_ang
                    best_channel = ch_name
            if best_channel is not None:
                face_to_channel[face_idx] = best_channel
                
        return sensor, face_to_channel

nodes = [Node(1653, 3750), Node(4045, 1970), Node(2160, 930)]