import typing as ty
import torch


def get_small_shape(*prefix_dims: int,
                    spatial_shape: ty.Sequence[int] | torch.Size,
                    small_shape_absolute: None | int | ty.Sequence[int] | torch.Tensor,
                    small_shape_factor: None | float | ty.Sequence[float] | torch.Tensor
                    ) -> tuple[int, ...]:
    """
    Useful for generating small cute SVFs and then bringing them to big boy size.

    :param prefix_dims: Number of dimensions that precede the spatial ones. Usually, `batch`, `channel`...
    """

    n_spatial_dims = len(spatial_shape)

    if small_shape_absolute is not None:
        if isinstance(small_shape_absolute, int):
            return prefix_dims + (small_shape_absolute,) * n_spatial_dims

        small_shape_absolute = tuple(small_shape_absolute)
        if len(small_shape_absolute) == n_spatial_dims:
            small_shape_absolute = prefix_dims + small_shape_absolute
        return small_shape_absolute

    if isinstance(small_shape_factor, float):
        small_shape_factor = (small_shape_factor,) * n_spatial_dims

    spatial_shape = torch.as_tensor(spatial_shape)
    small_shape_factor = torch.as_tensor(small_shape_factor)
    small_bias_field_spatial_shape = torch.ceil(spatial_shape * small_shape_factor).long().tolist()
    small_bias_field_spatial_shape = tuple(small_bias_field_spatial_shape)
    return prefix_dims + small_bias_field_spatial_shape


if __name__ == "__main__":
    tensor_shape = [2, 128, 128, 128]
    small_shape_absolute = [32, 32, 32]
    small_shape_factor = None

    small_shape1 = get_small_shape(2, spatial_shape=tensor_shape[1:], small_shape_absolute=small_shape_absolute, small_shape_factor=small_shape_factor)
    small_shape2 = get_small_shape(2, spatial_shape=tensor_shape[1:], small_shape_absolute=32, small_shape_factor=3)
    assert small_shape1 == small_shape2 == (2, 32, 32, 32)

    tensor_shape = [2, 128, 128, 128]
    small_shape_absolute = None
    small_shape_factor = [0.5, 0.5, 0.5]

    small_shape1 = get_small_shape(2, spatial_shape=tensor_shape[1:], small_shape_absolute=small_shape_absolute, small_shape_factor=small_shape_factor)
    small_shape2 = get_small_shape(2, spatial_shape=tensor_shape[1:], small_shape_absolute=small_shape_absolute, small_shape_factor=0.5)
    assert small_shape1 == small_shape2 == (2, 64, 64, 64)


    tensor_shape = [2, 3, 128, 128, 128]
    small_shape_absolute = [32, 32, 32]
    small_shape_factor = None

    small_shape1 = get_small_shape(*tensor_shape[:2], spatial_shape=tensor_shape[2:], small_shape_absolute=small_shape_absolute, small_shape_factor=small_shape_factor)
    small_shape2 = get_small_shape(*tensor_shape[:2], spatial_shape=tensor_shape[2:], small_shape_absolute=32, small_shape_factor=3)
    assert small_shape1 == small_shape2 == (2, 3, 32, 32, 32)

    tensor_shape = [2, 4, 128, 128, 128]
    small_shape_absolute = None
    small_shape_factor = [0.5, 0.5, 0.5]

    small_shape1 = get_small_shape(*tensor_shape[:2], spatial_shape=tensor_shape[2:], small_shape_absolute=small_shape_absolute, small_shape_factor=small_shape_factor)
    small_shape2 = get_small_shape(*tensor_shape[:2], spatial_shape=tensor_shape[2:], small_shape_absolute=small_shape_absolute, small_shape_factor=0.5)
    assert small_shape1 == small_shape2 == (2, 4, 64, 64, 64)
