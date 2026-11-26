"""Small, explicit compatibility fixes for the pinned Anomalib release."""


def patch_mvtec_split_enum() -> None:
    """Fix Anomalib 2.0 MVTec split filtering with newer pandas releases."""
    import anomalib.data.datasets.image.mvtecad as mvtecad
    from anomalib.data.utils import Split

    current = mvtecad.make_mvtec_ad_dataset
    if getattr(current, "_industrial_inspection_fixed", False):
        return

    def fixed(root, split=None, extensions=None):
        if isinstance(split, Split):
            split = split.value
        return current(root, split=split, extensions=extensions)

    fixed._industrial_inspection_fixed = True
    mvtecad.make_mvtec_ad_dataset = fixed
