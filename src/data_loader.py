import h5py
import numpy as np

#originally wanted to opt for an automated data loading workflow but it takes up more space for a single use case
#displays file structure .hdf5 data so we can visibly change load_mhd_trajectory args if needed
def file_reader(path:str) -> None:
    def _visitor(name, obj):
        #if an obj we visit is structurally a dataset then we display its properties, if not it's a folder (group) and display it as such
        if isinstance(obj, h5py.Dataset):
            print(f"Dataset:  {name:40s} shape={obj.shape} dtype={obj.dtype}")
        else:
            print(f"Group:  {name}")
        if obj.attrs:
            print(f"attrs={dict(obj.attrs)}")
    with h5py.File(path, "r") as f:
        #check through each item and display their metadata like type of smimulation
        f.visititems(_visitor)
        print("Root attrs:", dict(f.attrs))

#take in keys for dicts belonging to a dataset's attributes and obtain density and velocity and, if existent, magnetic field at the correct time step (traj_i)
def load_mhd_trajectory(path:str, rho_key:str, vel_key:str, b_key:str | None = None, traj_i: int | None = 0) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as f:
        time_slice = traj_i if traj_i is not None else slice(None)
        rho = np.asarray(f[rho_key][time_slice], dtype=np.float64)
        vel = np.asarray(f[vel_key][time_slice], dtype=np.float64)
        x = f["dimensions/x"][:].astype(np.float64)
        y = f["dimensions/y"][:].astype(np.float64)
        z = f["dimensions/z"][:].astype(np.float64)
        t = f["dimensions/time"][:].astype(np.float64)

        dx_arr, dy_arr, dz_arr, dt_arr = np.diff(x), np.diff(y), np.diff(z), np.diff(t)
        dx = float(np.median(dx_arr))
        dy = float(np.median(dy_arr))
        dz = float(np.median(dz_arr))
        dt = float(np.median(dt_arr))

        print(f"dx={dx:.6g} (min/max diff: {dx_arr.min():.6g}/{dx_arr.max():.6g})")
        print(f"dy={dy:.6g} (min/max diff: {dy_arr.min():.6g}/{dy_arr.max():.6g})")
        print(f"dz={dz:.6g} (min/max diff: {dz_arr.min():.6g}/{dz_arr.max():.6g})")
        print(f"dt={dt:.6g} (min/max diff: {dt_arr.min():.6g}/{dt_arr.max():.6g})")
        
        out = {"rho":rho, "vel":vel, "dx":dx, "dy":dy, "dz":dz, "dt":dt}
        if b_key is not None:
            out["B"] = np.asarray(f[b_key][time_slice], dtype=np.float64)
        #returns dict of pairs 'prop':prop_at_time_step (traj_i) with prop being density, velocity and if applicable magnetic field
        return out

