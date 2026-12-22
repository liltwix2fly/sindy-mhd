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
        out = {"rho":rho, "vel":vel}
        if b_key is not None:
            out["B"] = np.asarray(f[b_key][time_slice], dtype=np.float64)
        #returns dict of pairs 'prop':prop_at_time_step (traj_i) with prop being density, velocity and if applicable magnetic field
        return out

