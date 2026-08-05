import torch
import torch.nn.functional as F

from .base import BaseTransform
from ._small_shape import get_small_shape



class BiasFieldTransform(BaseTransform):

    def __init__(self,
                 std_bounds: tuple,
                 small_bias_field_shape: int | tuple[int, ...] | None,
                 small_bias_field_factor: float | tuple[float, ...] | None,
                 same_bias_field_per_channel: bool,
                 p: float
                 ):

        super().__init__()

        self.std_bounds = std_bounds

        if small_bias_field_shape is None and small_bias_field_factor is None:
            msg = (
                'Both "small_bias_field_shape" and "small_bias_field_factor" cannot be None.'
            )
            raise ValueError(msg)

        self.small_bias_field_shape = small_bias_field_shape
        self.small_bias_field_factor = small_bias_field_factor

        self.same_bias_field_per_channel = same_bias_field_per_channel

        self.p = p

        self.mapping_interpolate = {2: 'bilinear', 3: 'trilinear'}


    def get_parameters(self, data: dict):
        img = data.get(self.image_key)
        B, C, *spatial_shape = img.shape
        n_spatial_dims = len(spatial_shape)
        device = img.device
        dtype = img.dtype

        do_transform = torch.rand(B, device=device) < self.p
        Bprime = do_transform.sum().item()
        if Bprime == 0:
            return {'bias_field': None, 'batch_indices': None}

        std_shape = [Bprime, C] + [1] * n_spatial_dims
        if self.same_bias_field_per_channel:
            std_shape[1] = 1
        std = torch.empty(std_shape, dtype=dtype, device=device).uniform_(*self.std_bounds)

        small_bias_shape = get_small_shape(
            Bprime,
            1 if self.same_bias_field_per_channel else C,
            spatial_shape=spatial_shape,
            small_shape_absolute=self.small_bias_field_shape,
            small_shape_factor=self.small_bias_field_factor
        )
        small_bias_field = torch.randn(small_bias_shape, dtype=dtype, device=device) * std

        bias_field_full_shape = F.interpolate(
            small_bias_field,
            size=spatial_shape,
            mode=self.mapping_interpolate[n_spatial_dims],
            align_corners=False
        )
        return {'bias_field': bias_field_full_shape, 'batch_indices': do_transform}

    def apply(self, data, **params):
        batch_indices = params['batch_indices']
        if batch_indices is None:
            return data

        bias_field = params.get('bias_field')
        bias_field.exp_()
        data[self.image_key][batch_indices] *= bias_field
        return data


if __name__ == "__main__":
    bfc = BiasFieldTransform(std_bounds=(0, 20),
                             small_bias_field_factor=0.1,
                             small_bias_field_shape=None,
                             same_bias_field_per_channel=False,
                             p=0.5)

    data = torch.randn(size=(2, 2, 128, 128, 128))
    assert (bfc(im=data)['im'].shape) == data.shape

    bfc = BiasFieldTransform(std_bounds=(0, 20),
                             small_bias_field_factor=0.1,
                             small_bias_field_shape=(13, 13, 13),
                             same_bias_field_per_channel=False,
                             p=0.5)

    data = torch.randn(size=(2, 2, 128, 128, 128))
    assert (bfc(im=data)['im'].shape) == data.shape

    bfc = BiasFieldTransform(std_bounds=(0, 20),
                             small_bias_field_factor=0.1,
                             small_bias_field_shape=None,
                             same_bias_field_per_channel=True,
                             p=0.5)

    data = torch.randn(size=(2, 2, 128, 128, 128))
    assert (bfc(im=data)['im'].shape) == data.shape
