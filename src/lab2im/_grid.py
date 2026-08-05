import typing as ty
import torch


def create_identity_grid(spatial_shape: tuple | torch.Tensor, indexing: ty.Literal['ij', 'xy']):
    spatial_shape = tuple(spatial_shape)
    half_size = [(spatial_shape[i] - 1) / 2 for i in range(len(spatial_shape))]
    space = [torch.linspace(-half_size[i], half_size[i], steps=spatial_shape[i]) for i in range(len(spatial_shape))]
    grid = torch.meshgrid(*space, indexing=indexing)
    return torch.stack(grid, dim=-1)

def convert_grid_to_grid_for_grid_sample(grid: torch.Tensor, original_shape, indexing: ty.Literal['ij', 'xy']):
    """
    :param indexing: whether the grid was constructed using `ij` or `xy` indexing. `torch.functional.grid_sample`
    requires `xy` indexing, so there's that.
    """
    original_shape = torch.tensor(original_shape, dtype=grid.dtype, device=grid.device)
    grid = grid / (original_shape / 2)
    if indexing == "ij":
        grid = torch.flip(grid, (grid.ndim - 1,))
    return grid

def get_permutation_mappings(spatial_shape) -> tuple[tuple, tuple]:
    """
    Given a spatial shape of [B H W D], the deformation grid shape will be [B H W D 3].

    This function provides the tuples to be passed on to torch.Tensor.permute to map from [B H W D 3] to [B 3 H W D],
    as required by `grid_sample` or `interpolate`.
    """
    ndim = len(spatial_shape)
    fwd_map = (0, ndim+1, *list(range(1, ndim+1))) # 0 4 1 2 3
    bwd_map = (0, *list(range(2, ndim+2)), 1) # 0 2 3 4 1
    return fwd_map, bwd_map
