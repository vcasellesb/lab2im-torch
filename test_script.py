import nibabel as nib
import torch
import numpy as np

from lab2im import (
    GenerationParams,
    LabelsToImage
)


label: nib.Nifti1Image = nib.load('data/example_seg_MNI_152.nii.gz')
# Important: pass segmentations as 4D pytorch tensors
seg = np.asanyarray(label.dataobj)
seg = torch.from_numpy(seg)[None].to(dtype=torch.int16)

# cool trick: replicate the same segmentation B times!
B = 4
seg = seg.repeat(B, 1, 1, 1)


# Also, either reorient your image to RAS, or pass the following parameter to the pipeline.
# It is used to determine which axis to do flips on (since the human body tends to be only)
# symmetric in the R/L axis
axis_codes = nib.aff2axcodes(label.affine)
input_resolution = label.header.get_zooms()

lab2im = LabelsToImage(GenerationParams(normalization_method='zscore'))
device = 'cpu'

data = lab2im(seg=seg.to(device), input_resolution=input_resolution, axis_codes=axis_codes)

ims = data['im']
segs = data['seg']

for b in range(B):
    im = ims[b, 0].cpu().numpy().astype(np.float32)
    seg = segs[b].cpu().numpy().astype(np.uint8)
    nib.Nifti1Image(im, label.affine).to_filename(f'test_image_{b}.nii.gz')
    nib.Nifti1Image(seg, label.affine).to_filename(f'test_seg_{b}.nii.gz')
