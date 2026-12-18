from .baseline_v1 import FusionV1
from .gcaf import GCAFNet


def build_model(cfg: dict, backbone=None):
    """Instantiate a model from the ``model`` section of a config."""
    m = dict(cfg["model"])
    arch = m.pop("arch")
    if arch == "v1":
        return FusionV1(backbone=backbone)
    if arch == "gcaf":
        return GCAFNet(img_size=cfg["data"]["img_size"], backbone=backbone, **m)
    raise ValueError(f"Unknown arch: {arch}")


__all__ = ["FusionV1", "GCAFNet", "build_model"]
