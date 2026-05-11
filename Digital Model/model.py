# model.py (исправленный, минимальные изменения)

import numpy as np
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from map import mesh, normals, X_verts, Y_verts, Z_verts, SIZE, STEP
from target import target
from node import nodes


class Simulation:
    def __init__(self, origin, ending, resolution=12):
        self.resolution = resolution
        self.origin = np.array(origin)
        self.ending = np.array(ending)
        self.motion = self.ending - self.origin
        self.trajectory = [self.origin.copy()]
        self.build_straight_trajectory()
        self.initiate_receivers()
        self.results = {i: [] for i in range(len(self.receivers))}

    def build_straight_trajectory(self):
        step = self.motion / (self.resolution - 1) if self.resolution > 1 else np.zeros(3)
        for _ in range(1, self.resolution):
            self.trajectory.append(self.trajectory[-1] + step)

    def initiate_receivers(self):
        receivers = []
        for node in nodes:
            ix = np.argmin(np.abs(X_verts[0] - node.x))
            iy = np.argmin(np.abs(Y_verts[:, 0] - node.y))
            node.z = Z_verts[iy, ix]
            receivers.append(np.array([node.x, node.y, node.z]))
            print(f'Приёмник: x={node.x:.1f} y={node.y:.1f} z={node.z:.1f}')
        self.receivers = np.array(receivers)

    def check_visibility(self, source_pt):
        for i, rec in enumerate(self.receivers):
            vec = rec - source_pt
            dist = np.linalg.norm(vec)
            if dist < 1e-6:
                continue
            dir_vec = vec / dist
            loc, _, _ = mesh.ray.intersects_location(
                ray_origins=[source_pt],
                ray_directions=[dir_vec],
                multiple_hits=False
            )
            blocked = len(loc) > 0 and np.linalg.norm(loc[0] - source_pt) < dist - STEP
            if not blocked:
                det = nodes[i].detect(source_pt, dir_vec, dist)
                self.results[i].append({'type': 'direct', 'detection': det})
                for ch, res in det.items():
                    if res['detected']:
                        print(f"  Приёмник {i}: прямой {ch}, угол {res['angle_deg']:.2f}°")

    def reflection_scene(self, source_pt, rays, locations, index_ray, index_tri):
        if len(locations) == 0:
            return
        incident = rays[index_ray]
        norms = normals[index_tri]
        dot = np.sum(norms * incident, axis=1, keepdims=True)
        reflected = incident - 2.0 * dot * norms
        reflected /= np.linalg.norm(reflected, axis=1, keepdims=True)
        start_pts = locations + 1e-3 * norms

        for rec_idx, rec in enumerate(self.receivers):
            sensor_mesh, f2ch = nodes[rec_idx].build_sensor_mesh(radius=350.0)
            full_scene = trimesh.util.concatenate([mesh, sensor_mesh])
            num_land = len(mesh.faces)
            sec_loc, sec_ray_idx, sec_face = full_scene.ray.intersects_location(
                ray_origins=start_pts,
                ray_directions=reflected,
                multiple_hits=False
            )
            mask = sec_face >= num_land
            for pt, fid, rid in zip(sec_loc[mask], sec_face[mask], sec_ray_idx[mask]):
                ch = f2ch.get(fid)
                if ch is None:
                    continue
                hit = locations[rid]
                total_path = np.linalg.norm(hit - source_pt) + np.linalg.norm(rec - hit)
                power = 1.0 / (total_path * total_path)
                arrival = (rec - hit) / np.linalg.norm(rec - hit)
                axis = nodes[rec_idx].channels[ch]
                angle = np.arccos(np.clip(np.dot(arrival, axis), -1, 1))
                if power >= nodes[rec_idx].sensitivity and angle <= nodes[rec_idx].d:
                    det = {ch: {'detected': True, 'angle_deg': np.degrees(angle), 'power': power}}
                    self.results[rec_idx].append({'type': 'reflected', 'detection': det})
                    print(f"  Приёмник {rec_idx}: отражённый {ch}, угол {np.degrees(angle):.2f}°")

    def run_simulation(self):
        for step, src in enumerate(self.trajectory):
            print(f"\n--- Шаг {step}: источник {src.round(1)} ---")
            rays = target.generate_rays()
            origins = np.tile(src, (len(rays), 1))
            self.check_visibility(src)
            loc, idx_ray, idx_tri = mesh.ray.intersects_location(
                ray_origins=origins, ray_directions=rays, multiple_hits=False
            )
            print(f"  Первичных пересечений: {len(loc)}")
            if len(loc):
                self.reflection_scene(src, rays, loc, idx_ray, idx_tri)
        self.write_logs()

    def write_logs(self):
        for i, node in enumerate(nodes):
            with open(f"receiver_{i}_logs.txt", 'w') as f:
                for ev in self.results[i]:
                    f.write(str(ev) + '\n')
            print(f"Логи приёмника {i} сохранены")

    def visualize_last_step(self):
        if not self.trajectory:
            return
        
        trajectory = np.array(self.trajectory)

        src = self.trajectory[0]
        fig = plt.figure(figsize=(14, 10))

        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(X_verts, Y_verts, Z_verts, cmap='terrain', alpha=0.75)
        ax.scatter(*src, color='red', s=100, label='Источник')

        for i, rec in enumerate(self.receivers):
            ax.scatter(*rec, color='blue', s=80)
            # Прямая видимость (если была)
            vec = rec - src
            dist = np.linalg.norm(vec)
            if dist > 1e-6:
                dir_vec = vec / dist
                loc, _, _ = mesh.ray.intersects_location(
                    ray_origins=[src], ray_directions=[dir_vec], multiple_hits=False
                )
                blocked = len(loc) > 0 and np.linalg.norm(loc[0] - src) < dist - STEP
                color = 'lime' if not blocked else 'red'
                linestyle = '-' if not blocked else '--'
                ax.plot([src[0], rec[0]], [src[1], rec[1]], [src[2], rec[2]],
                        color=color, linestyle=linestyle, linewidth=2)
                
        ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], color='red', linestyle='--')
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.set_xlim(0, SIZE); ax.set_ylim(0, SIZE)

        plt.show()


if __name__ == '__main__':
    origin = np.array([250, 250, 725])
    ending = np.array([2850, 1910, 725])
    sim = Simulation(origin, ending, resolution=6)
    sim.run_simulation()
    sim.visualize_last_step()