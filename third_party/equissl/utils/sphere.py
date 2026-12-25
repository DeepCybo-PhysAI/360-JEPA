import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from .paths import add_sphere_uformer_to_path

add_sphere_uformer_to_path()
from trimesh_utils import IcoSphereRef, asSpherical


def sample_so3_rotation_bounded(max_angle_deg: float = 35.0) -> np.ndarray:
    axis = np.random.randn(3)
    axis = axis / np.linalg.norm(axis)
    angle = np.random.uniform(0, max_angle_deg) * np.pi / 180.0
    return R.from_rotvec(axis * angle).as_matrix()


def erp_to_icosphere_grid(icosphere_ref: IcoSphereRef, rank: int) -> torch.Tensor:
    normals = icosphere_ref.get_normals(rank)
    rphitheta = asSpherical(normals)
    theta = rphitheta[:, 2]
    phi = rphitheta[:, 1]
    w_norm = theta / 180.0
    h_norm = phi / 180.0 * 2 - 1
    grid = np.stack([w_norm, h_norm], axis=1)
    grid = torch.tensor(grid, dtype=torch.float32).reshape(1, 1, -1, 2)
    return grid
