import typing as ty
import warnings
import torch

from .base import BaseTransform


class FlipTransform(BaseTransform):


    def __init__(self,
                 flip_axes: str | tuple[str, ...],
                 p_per_axis: float,
                 labels: ty.Sequence[int] | None,
                 right_labels: ty.Sequence[int] | None,
                 left_labels: ty.Sequence[int] | None
                 ):

        if isinstance(flip_axes, str):
            flip_axes = (flip_axes, )

        # I am so fucking stupid...
        axis_map = {'L': 'R', 'R': 'R', 'P': 'A', 'A': 'A', 'I': 'S', 'S': 'S'}
        try:
            flip_axes = tuple(axis_map[ax] for ax in flip_axes)
        except KeyError as e:
            msg = (
                f'Got unrecognized flip_axes values. The allowed values are: {" ".join(axis_map.keys())}.'
                f'\nGot the following values: {" ".join(flip_axes)}'
            )
            raise ValueError(msg) from e

        self.flip_axes = flip_axes
        self.axis_map = axis_map

        self.p_per_axis = p_per_axis

        self.labels = torch.as_tensor(labels or [], dtype=torch.long)
        self.right_labels = torch.as_tensor(right_labels or [], dtype=torch.long)
        self.left_labels = torch.as_tensor(left_labels or [], dtype=torch.long)

        if self.right_labels.numel() != self.left_labels.numel():
            msg = 'If left_labels and right_labels are provided, they have to be of the same length!'
            raise ValueError(msg)


    def get_max_label(self,
                      class_vals: torch.Tensor
                      ):
        return max(
            class_vals.max().item(),
            self.right_labels.max().item() if len(self.right_labels) else 0,
            self.left_labels.max().item() if len(self.left_labels) else 0,
            self.labels.max().item() if len(self.labels) else 0
        )


    def get_parameters(self, data):
        seg = data[self.segmentation_key]
        B = seg.shape[0]

        # by default assume that the segmentation is in RAS. This is not good, I know.
        ax_codes = data.get('axis_codes')
        if ax_codes is None:
            warnings.warn('axis_codes not provided. Assuming input data is in RAS orientation.')
            ax_codes = tuple('RAS')

        # We have to map the input ax_codes, dummy
        try:
            ax_codes = tuple(self.axis_map[ax] for ax in ax_codes)
        except KeyError as e:
            raise ValueError(f'Unrecognized input axis codes. Got {ax_codes}, expected:\n{self.axis_map.keys()}') from e

        candidate_axes = [ax_codes.index(v) for v in self.flip_axes]

        lut = swap_labels = None
        flip = torch.rand(B, len(candidate_axes)) < self.p_per_axis
        if not flip.any():
            return {'flip_axes': None, 'lut': lut, 'swap_labels': swap_labels}

        # if right/left labels have not been specified or we do an odd number of flips –
        # e.g. two flips is essentially doing a 180 rotation – therefore we no need to swap labels
        # and can skip computations
        right_labels = self.right_labels
        left_labels = self.left_labels
        has_lateral_labels = (
            torch.as_tensor(len(right_labels) > 0 and len(left_labels) > 0).repeat(B)
        )
        swap_labels = has_lateral_labels & (flip.sum(dim=-1) % 2 != 0)
        # if any of the batch elements requires label swapping, create lut
        if swap_labels.any():
            # we construct lut
            seg_vals = torch.unique(seg.ravel())
            max_label = self.get_max_label(seg_vals)
            lut = torch.arange(0, max_label+1, dtype=torch.long, device=seg.device)
            right_labels = right_labels.to(seg.device)
            left_labels = left_labels.to(seg.device)
            lut[right_labels] = left_labels
            lut[left_labels] = right_labels

        flip_axes = [
            [candidate_axes[i] for i in range(len(candidate_axes)) if flip[b][i]]
            for b in range(B)
        ]
        return {'flip_axes': flip_axes, 'lut': lut, 'swap_labels': swap_labels}


    def apply(self, data, **params):
        flip_axes = params['flip_axes']
        if flip_axes is None:
            return data

        seg = data[self.segmentation_key].clone()
        lut = params['lut']
        if lut is not None:
            seg = seg.long()
            swap_labels = params['swap_labels']
            seg[swap_labels] = lut[seg[swap_labels]]

        for b in range(seg.shape[0]):
            these_flip_axes = flip_axes[b]
            if len(these_flip_axes):
                seg[b] = torch.flip(seg[b], dims=these_flip_axes)

        data[self.segmentation_key] = seg
        return data


if __name__ == "__main__":
    # flip = FlipTransform(('R', 'A', 'S'))
    # try:
    #     flip = FlipTransform(('D', 'U', 'M', 'M', 'Y'))
    # except ValueError as e:
    #     print(e.args[0])
    pass
