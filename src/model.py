"""DeiT-Tiny model factory, reused across all parallelism strategies."""

import timm


def create_model(cfg):
    """Create a DeiT-Tiny model for CIFAR-100.

    Args:
        cfg: Config dict with keys model_name, pretrained, num_classes.

    Returns:
        A timm model instance (not yet moved to a device).
    """
    model_name = cfg.get("model_name", "deit_tiny_patch16_224")
    pretrained = cfg.get("pretrained", False)
    num_classes = cfg.get("num_classes", 100)

    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )
    return model
