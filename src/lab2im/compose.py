from .base import BaseTransform, RandomTransform


class ComposeTransforms:

    def __init__(self,
                 transforms: list[BaseTransform | RandomTransform]
                 ):

        self.transforms = transforms

    def __call__(self, **data):
        for transform in self:
            data = transform.__call__(**data)
        return data

    def insert(self, idx: int, transform: BaseTransform):
        self.transforms.insert(idx, transform)

    def append(self, transform: BaseTransform):
        self.transforms.append(transform)

    def __add__(self, other):
        if isinstance(other, ComposeTransforms):
            return ComposeTransforms(self.transforms + other.transforms)
        elif isinstance(other, list):
            return ComposeTransforms(self.transforms + other)
        return NotImplemented

    def __radd__(self, other):
        if isinstance(other, list):
            return ComposeTransforms(other + self.transforms)
        return NotImplemented

    def __iter__(self):
        return self.transforms.__iter__()
