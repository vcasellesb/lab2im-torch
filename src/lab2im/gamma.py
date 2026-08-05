import torch

from .base import BaseTransform


FullBatch = object()

class GammaTransform(BaseTransform):

    def __init__(self,
                 gamma_std,
                 same_gamma_per_channel: bool,
                 p: float
                 ):
        """
        ## WARNING
        Assumes that the step prior to this transform has normalized `image` to **strictly positive** values!
        Otherwise NaNs will be generated!
        """

        self.gamma_std = gamma_std
        self.same_gamma_per_channel = same_gamma_per_channel
        self.p = p


    def get_parameters(self, data):
        img = data.get(self.image_key)
        B, C, *spatial_shape = img.shape
        device = img.device

        if self.p == 1:
            do_transform = FullBatch
            Bprime = B
        else:
            do_transform = torch.rand(B, device=device) < self.p
            Bprime = do_transform.sum().item()

        if Bprime == 0:
            return {'gammas': None, 'batch_indices': None}

        gamma_shape = [Bprime, C] + [1] * len(spatial_shape)
        if self.same_gamma_per_channel:
            gamma_shape[1] = 1

        gammas = torch.empty(gamma_shape, device=img.device).normal_(std=self.gamma_std)
        gammas.exp_()
        return {'gammas': gammas, 'batch_indices': do_transform}


    def apply(self, data, **params):
        batch_indices = params['batch_indices']
        if batch_indices is None:
            return data

        if batch_indices is FullBatch:
            data[self.image_key].pow_(params['gammas'])
        else:
            data[self.image_key][batch_indices] **= params['gammas']

        return data


if __name__ == "__main__":
    gamma = GammaTransform(2, True, 1)

    data = torch.randn((2, 128, 128, 128))
    print(gamma(**{'im': data})['im'].shape)
    gamma = GammaTransform(2, False, 0.5)
    print(gamma(**{'im': data})['im'].shape)

    gamma = GammaTransform(2, False, 0.5)
    # Use rand (strictly [0, 1]) instead of randn
    data = torch.rand((2, 128, 128, 128)) 

    out = gamma(**{'im': data})['im']
    print(out.shape)

    # Quick sanity check that bounds are preserved
    print(f"Min: {out.min().item()}, Max: {out.max().item()}")
