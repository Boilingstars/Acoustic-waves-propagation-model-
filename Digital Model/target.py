import numpy as np

class Target:
    def __init__(self, x, y, h, f: list, p: list, phase: list, resolution: int):
        self.x = x
        self.y = y
        self.h = h
        self.f = f
        self.p = p
        self.phase = phase
        self.resolution = resolution

    def generate_rays(self) -> np.ndarray:
        """
        Генерация единичных направлений, равномерно заполняющих нижнюю полусферу.
        Возвращает массив (N_rays, 3) с нормализованными векторами.
        """
        n_phi = self.resolution          # число азимутальных лучей
        n_mu  = self.resolution          # число шагов по cos(θ)

        phi_vals = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
        # μ = cosθ для нижней полусферы: от -1 (вниз) до 0 (горизонталь)
        mu_vals = np.linspace(-1, 0, n_mu, endpoint=False)   # не включаем -1, чтобы избежать вырождения

        directions = []
        for mu in mu_vals:
            sin_theta = np.sqrt(1 - mu * mu)   # sinθ ≥ 0 для θ ∈ [π/2, π]
            for phi in phi_vals:
                dx = sin_theta * np.cos(phi)
                dy = sin_theta * np.sin(phi)
                dz = mu
                directions.append([dx, dy, dz])

        return np.array(directions)

x = 2849
y = 1909
h = 725

f = [200, 450, 700, 1200, 3600, 5800, 7200, 9000, 12000, 16000, 18900, 21200, 24500]
p = []
phase = []

target = Target(x=x, y=y, h=h, f=f, p=p, phase=phase, resolution=36)

if __name__ == '__main__':
    print(target.generate_rays())