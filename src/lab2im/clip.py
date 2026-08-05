from .base import BaseTransform


class ClipTransform(BaseTransform):

    def __init__(self, clip_bounds: tuple):

        if all(x is None for x in clip_bounds):
            raise ValueError('Both clip_bounds cannot be None.')

        self.clip_bounds = clip_bounds


    def get_parameters(self, data):
        return {}

    def apply(self, data, **params):
        data[self.image_key].clamp_(*self.clip_bounds)
        return data


if __name__ == "__main__":
    import torch
    transform = ClipTransform((0, None))
    data = torch.randn((4, 2, 128, 128, 128))
    mask = data < 0

    transf = transform(im=data.clone())['im']
    assert torch.all(transf[mask] == 0)
    assert torch.all(data[~mask] == transf[~mask])
