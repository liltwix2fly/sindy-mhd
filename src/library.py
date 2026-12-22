import numpy as np

#numerical first and second derivative formulas derived from taylor series expansion (with some truncated error)

def d1_periodic(f:np.ndarray, h:float, axis:int) -> np.ndarray:
    return (np.roll(f, -1, axis=axis) - np.roll(f, 1, axis=axis)) / (2.0*h)

def d2_periodic(f:np.ndarray, h:float, axis:int) -> np.ndarray:
    return (np.roll(f, -1, axis=axis) - 2.0*f + np.roll(f, 1, axis=axis)) / (h**2)

def build_continuity_library(rho:np.ndarray, vel:np.ndarray, dx:float, dy:float, dz:float, dt:float = 0.01, n_sample:int | None = 100_000, seed: int = 42) -> tuple[np.ndarray, np.ndarray, list[str]]:
    drho_dt = (rho[2:] - rho[:-2]) / (2.0*dt)
    rho_c = rho[1:-1]
    vx = vel[1:-1,...,0]
    vy = vel[1:-1,...,1]
    vz = vel[1:-1,...,2]

    rho_x = d1_periodic(rho_c, dx, axis=1)
    rho_y = d1_periodic(rho_c, dy, axis=2)
    rho_z = d1_periodic(rho_c, dz, axis=3)

    vx_x = d1_periodic(vx, dx, axis=1)
    vy_y = d1_periodic(vy, dy, axis=2)
    vz_z = d1_periodic(vz, dz, axis=3)

    lap_rho = d2_periodic(rho_c, dx, axis=1) + d2_periodic(rho_c, dy, axis=2) + d2_periodic(rho_c, dz, axis=3)

    total_pts = drho_dt.size

    if n_sample is not None and n_sample < total_pts:
        rng = np.random.default_rng(seed)
        index = rng.choice(total_pts, size=n_sample, replace=False)
    else:
        index = slice(None)

    def _col(arr: np.ndarray) -> np.ndarray:
        return arr.ravel()[index]

    names_and_cols = [
        ("vx*rho_x", _col(vx*rho_x)),
        ("vy*rho_y", _col(vy*rho_y)),
        ("vz*rho_z", _col(vz*rho_z)),
        ("rho*vx_x", _col(rho_c*vx_x)),
        ("rho*vy_y", _col(rho_c*vy_y)),
        ("rho*vz_z", _col(rho_c*vz_z)),
        ("1", _col(np.ones_like(rho_c))),
        ("rho", _col(rho_c)),
        ("rho^2", _col(rho_c**2)),
        ("vx_x", _col(vx_x)),
        ("vy_y", _col(vy_y)),
        ("vz_z", _col(vz_z)),
        ("lap_rho", _col(lap_rho)),
    ]

    names = [name for name, col in names_and_cols]
    Theta = np.column_stack([col for name, col in names_and_cols])
    y = _col(drho_dt)

    return Theta, y, names