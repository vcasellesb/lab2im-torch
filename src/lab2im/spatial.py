import typing as ty
from numbers import Number
import torch
import torch.nn.functional as F

from .base import BaseTransform
from ._small_shape import get_small_shape

from ._grid import (
    create_identity_grid,
    convert_grid_to_grid_for_grid_sample,
    get_permutation_mappings
)


def create_affine_matrix_2d():
    pass

def create_rotation_matrix_3d(rotation_angles: torch.Tensor) -> torch.Tensor:
    B = rotation_angles.shape[0]
    rotx, roty, rotz = rotation_angles.T.flatten().split(B)

    identity = torch.eye(3, device=rotation_angles.device, dtype=rotation_angles.dtype).unsqueeze(0).repeat(B, 1, 1)

    Rx = identity.clone()
    Rx[:, 1, 1] = torch.cos(rotx)
    Rx[:, 1, 2] = -torch.sin(rotx)
    Rx[:, 2, 1] = torch.sin(rotx)
    Rx[:, 2, 2] = torch.cos(rotx)

    Ry = identity.clone()
    Ry[:, 0, 0] = torch.cos(roty)
    Ry[:, 0, 2] = torch.sin(roty)
    Ry[:, 2, 0] = -torch.sin(roty)
    Ry[:, 2, 2] = torch.cos(roty)

    Rz = identity.clone()
    Rz[:, 0, 0] = torch.cos(rotz)
    Rz[:, 0, 1] = -torch.sin(rotz)
    Rz[:, 1, 0] = torch.sin(rotz)
    Rz[:, 1, 1] = torch.cos(rotz)

    # Matrix multiplication naturally broadcasts across the batch dimension!
    return Rz @ Ry @ Rx


def create_scaling_matrix_3d(scaling_factors: torch.Tensor) -> torch.Tensor:
    B = scaling_factors.shape[0]
    scaling_matrix = torch.zeros((B, 3, 3), dtype=scaling_factors.dtype, device=scaling_factors.device)

    scx, scy, scz = scaling_factors.T.flatten().split(B)
    scaling_matrix[:, 0, 0] = scx
    scaling_matrix[:, 1, 1] = scy
    scaling_matrix[:, 2, 2] = scz
    return scaling_matrix


def create_shearing_matrix_3d(shearing_factors: torch.Tensor) -> torch.Tensor:
    B = shearing_factors.shape[0]
    # I follow Synthseg's specification, which maximizes randomness and not so much mathematical convention
    # I am transversing the 3x3 affine matrix row-first (omitting 1s, of course)
    (
        kxy,
        kxz,
        kyx,
        kyz,
        kzx,
        kzy
    ) = shearing_factors.T.flatten().split(B)

    shearing_matrix = (
        torch.eye(3, dtype=shearing_factors.dtype, device=shearing_factors.device).unsqueeze(0).repeat(B, 1, 1)
    )

    shearing_matrix[:, 0, 1] = kxy
    shearing_matrix[:, 0, 2] = kxz
    shearing_matrix[:, 1, 0] = kyx
    shearing_matrix[:, 1, 2] = kyz
    shearing_matrix[:, 2, 0] = kzx
    shearing_matrix[:, 2, 1] = kzy
    return shearing_matrix


def create_affine_matrix_3d(rotation_angles, scaling_factors, shearing_factors):
    """
    Now all are batched tensors: [B, WHATEVER]
    """
    rotation_matrix = create_rotation_matrix_3d(rotation_angles)
    shearing_matrix = create_shearing_matrix_3d(shearing_factors)
    scaling_matrix = create_scaling_matrix_3d(scaling_factors)
    A = rotation_matrix @ shearing_matrix @ scaling_matrix
    return A


def sss(svf: torch.Tensor, num_steps: int,
        mode: str, padding_mode: str,
        identity_grid: torch.Tensor,
        indexing: str = 'ij'
        ):
    """
    :param svf: input stationary velocity field of shape [`B`, *`spatial_dims`, `ndims`]
    """
    # some sexy songs 4 u
    # Scale and square algorithm
    # we compose the num_step times downscaled (in magnitude) SVF with itself num_step times
    # to approximate its integration or exponential map
    _, *spatial_shape, ndims = svf.shape
    if ndims != len(spatial_shape):
        msg = (
            'Please provide the svf with shape [B, SPATIAL_DIM_1, SPATIAL_DIM_2, ..., SPATIAL_DIM_N, N].\n'
            f'Got a tensor of shape: {svf.shape}'
        )
        raise ValueError(msg)

    # we map identity grid to [-1, 1] as grid_sample wants
    identity_grid = convert_grid_to_grid_for_grid_sample(identity_grid, spatial_shape, indexing)

    # F.grid_sample requires scaled/input to be [N, C, *(spatial dims)]
    # while the flow field grid to be: [N, *(spatial dims), Ndims(len(spatial dims))]
    # these will allow us to bring num channels/dimensions to front and back of tensor
    permute_mapping_fwd, permute_mapping_bwd = get_permutation_mappings(spatial_shape)

    # start the party.
    # Let's say num_steps is 6. We scale SVF by dividing it by 2**6 to approximate its integration with a Taylor Series
    # we do: step 1 - exp(v/64) o exp(v/64) = exp(v/32)
    #        step 2 - exp(v/32) o exp(v/32) = exp(v/16)
    #            ...
    # until we end up getting something very close to exp(v) = u (displacement field, or offsets)
    scaled = svf / (2 ** num_steps)
    for _ in range(num_steps):
        # identity_grid is already converted to [-1, 1], now we have to convert our SVF/displacement field
        # to [-1, 1]
        for_grid_sample = convert_grid_to_grid_for_grid_sample(scaled, spatial_shape, indexing=indexing)

        scaled = scaled.permute(permute_mapping_fwd)
        scaled += F.grid_sample(
            scaled,
            (identity_grid + for_grid_sample),
            mode=mode,
            padding_mode=padding_mode,
            align_corners=False
        )
        scaled = scaled.permute(permute_mapping_bwd)

    return scaled



class SpatialTransform(BaseTransform):

    def __init__(self,
                 rotation_bounds: tuple[Number, Number],
                 scaling_bounds: tuple[Number, Number],
                 shearing_bounds: tuple[Number, Number],
                 translation_bounds: tuple[Number, Number],
                 svf_std_bounds: tuple[Number, Number],
                 small_svf_size: Number | ty.Iterable[Number] | None,
                 small_svf_factor: float | ty.Sequence[float] | None,
                 sss_num_steps: int
                 ):
        """
        :param rotation_bounds: has to be in radians
        """

        super().__init__()

        self.rotation_bounds = rotation_bounds
        self.scaling_bounds = scaling_bounds
        self.shearing_bounds = shearing_bounds
        self.translation_bounds = translation_bounds

        self.svf_std_bounds = svf_std_bounds

        self.small_svf_size = small_svf_size
        self.small_svf_factor = small_svf_factor

        self.sss_num_steps = sss_num_steps

        self._cache: dict[tuple[int, ...], torch.Tensor] = {}
        self._grid_indexing: ty.Literal['ij', 'xy'] = 'ij'

        self.mapping_zoom = {2: 'bilinear',
                             3: 'trilinear'}


    def _get_identity_grid(self, shape: list | tuple | torch.Size):
        """
        Returns grid that is centered around `shape` center.
        """
        key = tuple(shape)
        try:
            grid = self._cache[key]
        except KeyError:
            grid = create_identity_grid(shape, self._grid_indexing)
            self._cache[key] = grid
        # important! return copy, as we don't want to mess up the cache
        return grid.clone()


    def sample_random_deformation_field(self, B: int, spatial_shape: ty.Sequence[int], device, dtype) -> torch.Tensor:
        ndim = len(spatial_shape)
        std = torch.empty((B, *tuple(1 for _ in range(ndim+1))), dtype=dtype, device=device).uniform_(*self.svf_std_bounds)
        small_svf_size = (
            get_small_shape(B, ndim, spatial_shape=spatial_shape, small_shape_absolute=self.small_svf_size, small_shape_factor=self.small_svf_factor)
        )
        small_svf = (
            torch.randn(small_svf_size, dtype=dtype, device=device) * std
        )
        # def zoom(data: torch.Tensor, size, mode: str = 'trilinear'):
        #     *spatial_shape, ndim = data.shape
        #     permute_fwd, permute_bwd = get_permutation_mappings(spatial_shape)
        #     # bring num dimensions/channels to front of tensor and make 5D to appease torch's interpolate
        #     data = data.permute(permute_fwd)[None]
        #     data = F.interpolate(data, size=size, mode=mode, align_corners=False)[0]
        #     return data.permute(permute_bwd)
        # Before I intiialized small_svf as [x, y, z, ndims]
        # now initialize it directly as [ndims, x, y, z] (as interpolate requires) and then bring it to what grid_sample requires
        svf_full_size = F.interpolate(small_svf, size=spatial_shape, mode=self.mapping_zoom[ndim], align_corners=False)
        svf_full_size = svf_full_size.permute(0, *list(range(2, ndim+2)), 1) # [B C H W D] -> [B H W D C]

        # get identity grid and duplicate it B times
        identity_grid = self._get_identity_grid(spatial_shape).to(device=device, dtype=dtype)
        identity_grid = identity_grid.unsqueeze(0).repeat(B, *tuple(1 for _ in range(ndim+1)))
        # from Gemini: use trilinear interpolation and border padding mode for interpolating
        # the deformation field. padding = border essentially means that points outside of original
        # grid are given the value of the border/edge
        # WHYY WHY THE FUCK DOES GRID_SAMPLE REQUIRE BILINEAR INTERPOLATION WHEN INTERPOLATING
        # A 3D IMAGE??
        offsets = sss(svf_full_size, self.sss_num_steps,
                      mode=self.mapping_zoom[ndim-1], padding_mode='border',
                      identity_grid=identity_grid, indexing=self._grid_indexing)
        return offsets

    def get_affine_parameters(self, B: int, ndim: int) -> dict:
        rotation_angles = torch.empty((B, ndim)).uniform_(*self.rotation_bounds)
        shearing_factors = torch.empty((B, ndim * (ndim-1))).uniform_(*self.shearing_bounds)
        scaling_factors = torch.empty((B, ndim)).uniform_(*self.scaling_bounds)
        translation = torch.empty((B, ndim)).uniform_(*self.translation_bounds)

        affine_matrix_params = {
            'rotation_angles': rotation_angles,
            'shearing_factors': shearing_factors,
            'scaling_factors': scaling_factors
        }
        return affine_matrix_params, translation

    def create_affine_matrix(self, B, spatial_shape) -> tuple[torch.Tensor, torch.Tensor]:
        ndim = len(spatial_shape)
        affine_params, translation = self.get_affine_parameters(B, ndim)
        if ndim == 3:
            return create_affine_matrix_3d(**affine_params), translation
        return create_affine_matrix_2d(**affine_params), translation

    def get_parameters(self, data):
        seg = data.get(self.segmentation_key)
        B, *spatial_shape = seg.shape
        device = seg.device
        # the following code introduced a bug:
        # dtype = seg.dtype
        # do not generate a SVF inheriting dtype from a segmentation, dummy
        dtype = torch.float32

        identity_grid = self._get_identity_grid(spatial_shape).to(device=device, dtype=dtype)
        # turn from H W D, 3 to B H W D 3
        identity_grid = identity_grid.unsqueeze(0).repeat(B, *tuple(1 for _ in range(len(spatial_shape)+1)))

        offsets = self.sample_random_deformation_field(B, spatial_shape, device, dtype)
        # we subtract the mean displacement field so that its mean is 0
        # since we model translations separately this should be more correct - source: Gemini
        offsets -= offsets.mean(dim=tuple(range(1, len(spatial_shape)+1)), keepdim=True) # offsets is of dimension [B, X, Y, Z, 3]
        grid = identity_grid + offsets

        # now get affine transform and apply it to current grid
        affine_mat, translation_vector = self.create_affine_matrix(B, spatial_shape)
        affine_mat = affine_mat.to(device=device, dtype=dtype)
        # grid stores each voxel's vector as a row vector, [x, y,(, z)]
        # then we have to manipulate affine's dimensionality to take that into account
        # instead of dealing manually with affine grid dimensionality mismatches, we rely
        # on einsum. Essentially, we multiply each row vector in grid with the rows of affine matrix
        # As we sum over c dimension, we are summing over the last dimension of affine, i.e., its columns.
        grid = torch.einsum('b...c, bkc -> b...k', grid, affine_mat)
        grid = convert_grid_to_grid_for_grid_sample(grid, original_shape=spatial_shape, indexing=self._grid_indexing)

        translation_vector = (
            translation_vector.view(B, *tuple(1 for _ in range(len(spatial_shape))), len(spatial_shape)).to(device=device, dtype=dtype)
        )
        # since grid_sample requires xy indexing, if we generated the identity_grid with ij sampling, we
        # have to flip the translation_vector last dimension order (from x y z to z y x)
        # this does not matter, as all axes share the same uniform bounds, but we want to be as mathematically
        # correct as my brain allows
        if self._grid_indexing == "ij":
            translation_vector = translation_vector.flip(dims=(-1,))
        grid += translation_vector
        return {'grid': grid}

    def apply(self, data, **params):
        seg = data.get(self.segmentation_key).clone()
        assert seg.ndim == 4, (
            f'Please pass your input data as 4D dimensional tensors. Got shape: {tuple(seg.shape)}'
        )
        grid = params.get('grid')

        # Add dummy channel dimension to make 5D
        seg = seg.unsqueeze(1)

        # mps has not implemented nearest neighbor interpolation...
        original_device = seg.device
        if original_device.type == "mps":
            seg = seg.cpu()
            grid = grid.cpu()

        # out_of_bounds_pct = ((grid < -1) | (grid > 1)).float().mean().item() * 100
        # print(f"Warning: {out_of_bounds_pct:.2f}% of the patch is sampling outside the bounds!")
        # from Gemini as well, use nearest for interpolating the segmentation,
        # with out-of-bounds points being given a zero value
        seg = F.grid_sample(
            seg.float(),
            grid,
            mode='nearest',
            padding_mode='zeros',
            align_corners=False
        )
        data[self.segmentation_key] = seg.squeeze(1).to(device=original_device, dtype=torch.long)
        return data


if __name__ == "__main__":
    import math
    import nibabel as nib
    import numpy as np

    def to_radians(degrees):
        return degrees * math.pi / 180

    spatial_transf = SpatialTransform(rotation_bounds=(to_radians(-15), to_radians(15)),
                                      scaling_bounds=(0.8, 1.2),
                                      shearing_bounds=(-0.02, 0.02),
                                      translation_bounds=(-5, 5),
                                      small_svf_size=(10, 10, 10),
                                      small_svf_factor=None,
                                      svf_std_bounds=(0, 2),
                                      sss_num_steps=6
                                      )

    shape = (4, 128, 128, 128)
    seg = torch.randint(0, 6, shape)

    try:
        spatial_transf(seg=seg)
    except Exception as e:
        raise

    # print(spatial_transf.sample_random_deformation_field(4, (128, 128, 128), 'cpu', torch.float32).shape)
    # print(spatial_transf.create_affine_matrix(4, (128, 128, 128)))

    # label = nib.load('/Users/vicentcaselles/work/research/project_MARCOS/Multiple-Sclerosis-TIMILS/subj5/flair_bfc_filled_NeuroMorph_Parcellation_cleaned.nii.gz')
    # data = torch.from_numpy(np.asarray(label.dataobj))[None]
    # transformed = spatial_transf(**{'seg': data})['seg'][0].numpy().astype(np.uint16)

    # nib.save(nib.Nifti1Image(transformed, affine=label.affine), 'test_1.nii.gz')
