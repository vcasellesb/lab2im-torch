from . import (
    spatial,
    flip,
    gmm,
    bias_field as bf,
    noise,
    lowres,
    normalize,
    gamma,
    clip
)

from .gen_params import GenerationParams

from .compose import ComposeTransforms


class LabelsToImage:

    def __init__(self, generation_parameters: GenerationParams):
        self.transforms = self.build_transforms(generation_parameters)
        self.generation_parameters = generation_parameters

    def build_transforms(self, generation_parameters: GenerationParams):
        transforms = []

        transforms.append(spatial.SpatialTransform(
            rotation_bounds=generation_parameters.rotation_bounds,
            scaling_bounds=generation_parameters.scaling_bounds,
            shearing_bounds=generation_parameters.shearing_bounds,
            translation_bounds=generation_parameters.translation_bounds,
            svf_std_bounds=generation_parameters.svf_std_bounds,
            small_svf_size=generation_parameters.small_svf_size,
            small_svf_factor=generation_parameters.small_svf_factor,
            sss_num_steps=generation_parameters.sss_num_steps
        ))

        transforms.append(flip.FlipTransform(
            flip_axes=generation_parameters.flip_axes,
            p_per_axis=generation_parameters.p_per_axis,
            labels=generation_parameters.labels,
            right_labels=generation_parameters.right_labels,
            left_labels=generation_parameters.left_labels
        ))

        transforms.append(gmm.SampleGMM(
            labels=generation_parameters.labels,
            means=generation_parameters.means,
            stds=generation_parameters.stds,
            num_channels=generation_parameters.num_channels,
            means_bounds=generation_parameters.means_bounds,
            stds_bounds=generation_parameters.stds_bounds,
            p_black_background=generation_parameters.p_black_background,
            p_dark_background=generation_parameters.p_dark_background
        ))

        transforms.append(bf.BiasFieldTransform(
            std_bounds=generation_parameters.bias_field_std_bounds,
            small_bias_field_shape=generation_parameters.small_bias_field_shape,
            small_bias_field_factor=generation_parameters.small_bias_field_factor,
            same_bias_field_per_channel=generation_parameters.same_bias_field_per_channel,
            p=generation_parameters.p_bias_field
        ))

        transforms.append(noise.NoiseAdditionTransform(
            noise_std_bounds=generation_parameters.noise_std_bounds,
            same_std_per_channel=generation_parameters.same_noise_std_per_channel,
            p=generation_parameters.p_noise
        ))

        # very important, normalize to [0, 1] before Gaussian Blurring
        # in LowRes, otherwise we can create massive artifacts.
        # This simulates an intensity clipping+normalization step prior to resampling.
        transforms.append(
            clip.ClipTransform(clip_bounds=generation_parameters.clip_bounds)
        )

        # perc 30 returns image in [0, 1] range using .01 and .99 percentiles
        transforms.append(normalize.NormalizationTransform(
            method='perc'
        ))

        # now, since image is strictly in positive values, we can apply gamma
        if generation_parameters.gamma_std:
            transforms.append(gamma.GammaTransform(
                generation_parameters.gamma_std,
                same_gamma_per_channel=generation_parameters.same_gamma_per_channel,
                p=generation_parameters.p_gamma
            ))

        transforms.append(lowres.LowResolutionTransform(
            isotropic_upper_bounds=generation_parameters.isotropic_upper_bounds,
            anisotropic_upper_bounds=generation_parameters.anisotropic_upper_bounds,
            aniso_dim=generation_parameters.aniso_dim,
            prob_input_resolution=generation_parameters.p_input_resolution,
            prob_isotropic=generation_parameters.prob_isotropic,
            prob_anisotropic=generation_parameters.prob_anisotropic,
            prob_fully_random=generation_parameters.prob_fully_random
        ))

        # optional normalization prior to feeding the image to the neural net
        if (
            (norm_meth:=generation_parameters.normalization_method) is not None
            and norm_meth != "nonorm"
        ):
            transforms.append(normalize.NormalizationTransform(norm_meth))

        return ComposeTransforms(transforms)


    def __call__(self, **data):
        return self.transforms.__call__(**data)



if __name__ == "__main__":
    import numpy as np
    import nibabel as nib
    import torch

    label = nib.load('/Users/vicentcaselles/work/research/project_MARCOS/Multiple-Sclerosis-TIMILS/subj5/flair_bfc_filled_NeuroMorph_Parcellation_cleaned.nii.gz')
    input_resolution = label.header.get_zooms()
    data = torch.from_numpy(np.asarray(label.dataobj))[None]
    lab2im = LabelsToImage(GenerationParams())
    data = lab2im(**{'seg': data, 'input_resolution': input_resolution})
    image = data.get('im')
    seg = data.get('seg')
    image = image.squeeze(0).numpy()
    seg = seg.squeeze(0).numpy().astype(np.uint16)

    new_data = nib.Nifti1Image(image, label.affine)
    new_seg = nib.Nifti1Image(seg, label.affine)
    new_data.to_filename('test_im.nii.gz')
    new_seg.to_filename('test_seg.nii.gz')

