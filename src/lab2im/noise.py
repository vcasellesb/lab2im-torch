import torch

from .base import BaseTransform


class NoiseAdditionTransform(BaseTransform):

    def __init__(self,
                 noise_std_bounds,
                 same_std_per_channel: bool,
                 p: float
                 ):

        self.noise_std_bounds = noise_std_bounds
        self.same_std_per_channel = same_std_per_channel
        self.p = p

    def get_parameters(self, data):
        img = data.get(self.image_key)
        B, C, *spatial_shape = img.shape
        device = img.device

        do_transform = torch.rand(B, device=device) < self.p
        Bprime = do_transform.sum().item()
        if Bprime == 0:
            return {'noise': None, 'batch_indices': None}

        std_shape = [Bprime, C] + [1] * len(spatial_shape)
        if self.same_std_per_channel:
            std_shape[1] = 1

        std = torch.empty(std_shape, dtype=torch.float32, device=device).uniform_(*self.noise_std_bounds)
        noise_shape = [Bprime, *img.shape[1:]]
        noise = torch.randn(noise_shape, device=device, dtype=img.dtype) * std
        return {'noise': noise, 'batch_indices': do_transform}

    def apply(self, data, **params):
        batch_indices = params['batch_indices']
        if batch_indices is None:
            return data

        data[self.image_key][batch_indices] += params.get('noise')
        return data


if __name__ == "__main__":
    data = torch.randn(size=(2, 128, 128, 128))
    transf = NoiseAdditionTransform((0, 30), same_std_for_all_channels=False, p=1.)
    print(transf(**{'im': data})['im'].shape)

    data = torch.randn(size=(2, 128, 128, 128))
    transf = NoiseAdditionTransform((0, 30), same_std_for_all_channels=True, p=0.5)
    print(transf(**{'im': data})['im'].shape)
