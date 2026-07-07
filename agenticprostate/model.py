"""3D U-Net segmentation model for prostate zone segmentation."""

from monai.networks.nets import UNet


def build_unet(in_channels: int, num_classes: int, spatial_size: tuple[int, int, int]):
    return UNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=num_classes,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    )
