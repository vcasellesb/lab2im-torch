import typing as ty
import torch

from .base import BaseTransform



class NormalizationTransform(BaseTransform):

    def __init__(self,
                 method: ty.Literal["zscore", "nonorm", "minmax", "perc"] | None
                 ):

        if method is not None:
            method = method.lower()

        mapping = {
            'zscore': self._zscore_norm,
            'minmax': self._minmax_norm,
            'perc': self._perc_norm,
            'nonorm': self._no_norm,
            None: self._no_norm
        }

        self.fn = mapping[method]

        self.epsilon = 1e-8

    def _no_norm(self, data, axis):
        return data

    def _zscore_norm(self, data: torch.Tensor, axis: tuple[int, ...]):
        mean = data.mean(dim=axis, keepdim=True)
        std = data.std(dim=axis, keepdim=True)
        std.clamp_(min=self.epsilon)
        return (data - mean) / std

    def _minmax_norm(self, data: torch.Tensor, axis: tuple[int, ...]):
        _min = data.amin(dim=axis, keepdim=True)
        denom = data.amax(dim=axis, keepdim=True) - _min
        denom.clamp_(min=self.epsilon)
        return (data - _min) / denom

    def _perc_norm(self, data: torch.Tensor, axis: tuple[int, ...]):
        start_dim, *_, end_dim = axis
        batched_flattened = data.flatten(start_dim, end_dim)
        batched_flattened, _ = torch.sort(batched_flattened, dim=-1)

        B, C, all_voxels = batched_flattened.shape
        low_perc = max(0.01 * all_voxels, 0)
        high_perc = min(0.99 * all_voxels, all_voxels-1)

        _min = batched_flattened[..., int(low_perc)]
        _max = batched_flattened[..., int(high_perc)]
        denom = _max - _min
        denom.clamp_(min=self.epsilon)

        view_shape = (B, C, *(1,) * len(axis))
        denom = denom.view(view_shape)
        _min = _min.view(view_shape)

        data.sub_(_min)
        data.div_(denom)

        data.clamp_(0, 1)
        return data


    def get_parameters(self, data):
        return {}

    def apply(self, data, **params):
        img = data[self.image_key]
        data[self.image_key] = self.fn(img, tuple(range(2, img.ndim)))
        return data


if __name__ == "__main__":
    data = torch.randn((2, 128, 128, 128))

    transf = NormalizationTransform('zscore')

    data = torch.randn((2, 128, 128, 128))

    transf2 = NormalizationTransform(None)
    assert (transf(**{'im': data})['im'].shape) == (transf2(**{'im': data})['im'].shape)

    transf3 = NormalizationTransform('perc')
    assert (transf(**{'im': data})['im'].shape) == (transf2(**{'im': data})['im'].shape)
