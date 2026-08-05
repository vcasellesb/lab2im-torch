import torch

from .base import BaseTransform


class SampleGMM(BaseTransform):

    def __init__(self,
                 labels,
                 means,
                 stds,
                 num_channels: int,
                 means_bounds,
                 stds_bounds,
                 p_black_background: float,
                 p_dark_background: float
                 ):

        self.num_channels = num_channels
        self.means_bounds = means_bounds
        self.stds_bounds = stds_bounds

        self.p_black_bg = p_black_background
        self.p_dark_bg = p_dark_background
        self.dark_means_bounds = (0, 15)
        self.dark_stds_bounds = (0, 5)


    def get_parameters(self, data):
        seg = data.get(self.segmentation_key)
        device = seg.device
        B = seg.shape[0]

        class_vals = torch.unique(seg.ravel(), sorted=True).long()
        max_label = int(class_vals[-1])
        means_lut = torch.zeros(size=(B, self.num_channels, max_label+1), device=device, dtype=torch.float32)
        stds_lut = torch.zeros(size=(B, self.num_channels, max_label+1), device=device, dtype=torch.float32)

        nlabels = len(class_vals)
        means = torch.empty((B, self.num_channels, nlabels), device=device).uniform_(*self.means_bounds)
        stds = torch.empty((B, self.num_channels, nlabels), device=device).uniform_(*self.stds_bounds)

        means_lut[..., class_vals] = means
        stds_lut[..., class_vals] = stds

        # simulate dark or black background
        bg_samples = torch.rand(B, device=device)
        black_bg_samples = bg_samples < self.p_black_bg
        dark_bg_samples = ~black_bg_samples & (bg_samples < (self.p_black_bg + self.p_dark_bg))

        # void-like bg
        means_lut[black_bg_samples, :, 0] = 0
        stds_lut[black_bg_samples, :, 0] = 0

        # dark bg
        n_dark = dark_bg_samples.sum().item()
        if n_dark > 0:
            means_lut[dark_bg_samples, :, 0] = (
                torch.empty((n_dark, self.num_channels), device=device).uniform_(*self.dark_means_bounds)
            )
            stds_lut[dark_bg_samples, :, 0] = (
                torch.empty((n_dark, self.num_channels), device=device).uniform_(*self.dark_stds_bounds)
            )

        return {'means': means_lut, 'stds': stds_lut}


    def apply(self, data, **params):
        # coerce to int64 for indexing
        seg = data.get(self.segmentation_key).long()
        device = seg.device
        B, *spatial_dims = seg.shape
        n_spatial_dims = len(spatial_dims)
        C = self.num_channels

        means_lut, stds_lut = params.get('means'), params.get('stds')

        B_idx = torch.arange(B, device=device).view(B, 1, *((1,) * n_spatial_dims))
        C_idx = torch.arange(C, device=device).view(1, C, *((1,) * n_spatial_dims))

        seg = seg.unsqueeze(1)
        means_map = means_lut[B_idx, C_idx, seg]
        stds_map = stds_lut[B_idx, C_idx, seg]
        data[self.image_key] = torch.randn_like(means_map) * stds_map + means_map
        return data


if __name__ == "__main__":
    seg = torch.randint(0, 6, size=(4, 128, 128, 128))
    # label = label.long() # same as to(int64)
    # means = torch.tensor([23.0, -10., 69.0, 67.0, 47.0])
    # print(means[label])
    gmm = SampleGMM(labels=None, means=None, stds=None, num_channels=1, means_bounds=(0, 250), stds_bounds=(0, 50), p_black_background=1., p_dark_background=0.25)
    data = gmm(seg=seg)['im']
    assert torch.all(data[seg.unsqueeze(1) == 0] == 0)
