"""Saved feature files: the boundary between feature extraction (GPU, data) and analysis (CPU).

Every analysis reads only ``FeatureSet`` files, so it can be developed on synthetic FeatureSets
before any images are available.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class FeatureSet:
    features: np.ndarray      # (n, N) float32
    image_ids: np.ndarray     # (n,) str, unique
    concept_ids: np.ndarray   # (n,) str
    meta: dict = field(default_factory=dict)  # model, layer, weights, preprocessing, projection seed, versions

    def __post_init__(self):
        n = len(self.features)
        if self.features.ndim != 2:
            raise ValueError("features must be 2-d (n, N)")
        if len(self.image_ids) != n or len(self.concept_ids) != n:
            raise ValueError("features, image_ids and concept_ids must have the same length")
        if len(np.unique(self.image_ids)) != n:
            raise ValueError("image_ids must be unique")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            features=self.features,
            image_ids=self.image_ids.astype(str),
            concept_ids=self.concept_ids.astype(str),
            meta=np.array(json.dumps(self.meta, sort_keys=True)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "FeatureSet":
        with np.load(path, allow_pickle=False) as f:
            return cls(
                features=f["features"],
                image_ids=f["image_ids"],
                concept_ids=f["concept_ids"],
                meta=json.loads(str(f["meta"])),
            )

    def by_concept(self) -> dict[str, np.ndarray]:
        """Map concept id -> (P_c, N) features, in order of first appearance."""
        order = dict.fromkeys(self.concept_ids.tolist())
        return {c: self.features[self.concept_ids == c] for c in order}


def random_projection(X: np.ndarray, out_dim: int, seed: int) -> np.ndarray:
    """Project (n, N) features to out_dim using U ~ N(0, 1/out_dim), as Sorscher et al. do.

    Unlike their code, U is seeded (record the seed in FeatureSet.meta). Returns X unchanged
    when N <= out_dim, matching their rule. Whether to project *every* model to a common
    width is an open design decision (see docs/data_requirements.md).
    """
    N = X.shape[1]
    if N <= out_dim:
        return X
    U = np.random.default_rng(seed).standard_normal((N, out_dim)) / np.sqrt(out_dim)
    return (X @ U).astype(X.dtype)


def drop_duplicates(X: np.ndarray, decimals: int = 6) -> np.ndarray:
    """Indices of rows to keep after removing exact duplicate feature vectors (first kept).

    Sorscher et al. deduplicate by vector norm, which can also drop distinct images with
    equal norms; this compares whole rows instead.
    """
    _, keep = np.unique(np.round(X, decimals), axis=0, return_index=True)
    return np.sort(keep)


# Models that timm does not provide; they come from torchvision with these weights.
TORCHVISION_WEIGHTS = {
    "alexnet": "AlexNet_Weights.IMAGENET1K_V1",
    "googlenet": "GoogLeNet_Weights.IMAGENET1K_V1",
    "mobilenet_v2": "MobileNet_V2_Weights.IMAGENET1K_V1",
}
CLIP_SUFFIX = ".openai"  # timm's OpenAI CLIP image encoders, e.g. resnet50_clip.openai
PIXELS = "pixels"  # raw-pixel accuracy floor (no network)
PIXEL_SIZE = 32    # pixels per side: 32 x 32 x 3 = 3,072 values, within the range of model widths


def parse_model_name(model_name: str) -> tuple[str, bool, int | None]:
    """Split an inventory name into (architecture name, pretrained, init seed).

    "resnet50.untrained_s1" -> ("resnet50", False, 1)   random init with seed 1
    "resnet50.tv_in1k"      -> ("resnet50.tv_in1k", True, None)
    "alexnet"               -> ("alexnet", True, None)
    """
    base, _, tag = model_name.partition(".")
    if tag.startswith("untrained_s"):
        return base, False, int(tag.removeprefix("untrained_s"))
    return model_name, True, None


class _ImageFiles:
    """Map-style dataset for torch's DataLoader: item i is image i, preprocessed."""

    def __init__(self, paths, transform):
        self.paths = [str(p) for p in paths]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB"))


def _build_model(model_name: str):
    """Load a model and its own eval preprocessing. Returns (model, transform, meta dict).

    The model's output is the layer we keep:
      - ImageNet models: the penultimate layer (the input to the final classifier).
      - CLIP: the final image embedding (the output of CLIP's image encoder).
    Untrained models are built with torch.manual_seed(seed) right before construction.
    """
    import timm
    import torch
    import torchvision

    arch, pretrained, seed = parse_model_name(model_name)
    if seed is not None:
        torch.manual_seed(seed)

    if arch == PIXELS:
        # Accuracy floor: the image itself, no network. Shorter side resized to
        # PIXEL_SIZE (antialiased), center crop, RGB values in [0, 1], flattened.
        model = torch.nn.Flatten()
        transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize(PIXEL_SIZE, antialias=True),
            torchvision.transforms.CenterCrop(PIXEL_SIZE),
            torchvision.transforms.ToTensor(),
        ])
        meta = {"model": model_name, "architecture": PIXELS, "library": "torchvision",
                "pretrained": None, "weights": None, "init_seed": None,
                "layer": f"raw pixels, {PIXEL_SIZE}x{PIXEL_SIZE}x3 flattened",
                "preprocessing": repr(transform)}
        return model.eval(), transform, meta

    if arch in TORCHVISION_WEIGHTS:
        enum_name, member = TORCHVISION_WEIGHTS[arch].split(".")
        weights = getattr(torchvision.models, enum_name)[member]
        if arch == "googlenet" and pretrained:
            # With weights, torchvision loads and then drops the auxiliary classifiers itself;
            # it rejects an explicit aux_logits=False.
            model = torchvision.models.googlenet(weights=weights)
        elif arch == "googlenet":
            # Untrained: no auxiliary classifiers; same main network either way.
            model = torchvision.models.googlenet(weights=None, aux_logits=False,
                                                 init_weights=True)
        else:
            model = getattr(torchvision.models, arch)(weights=weights if pretrained else None)
        # Replace the final classifier layer with "pass through", so the output is the
        # layer before it: fc7 (4096) for AlexNet, the pooled 1024 / 1280 for the others.
        if arch == "alexnet":
            model.classifier[6] = torch.nn.Identity()
        elif arch == "googlenet":
            model.fc = torch.nn.Identity()
        else:  # mobilenet_v2: classifier = [Dropout, Linear]
            model.classifier = torch.nn.Identity()
        # Same preprocessing for trained and untrained copies: the weights' own transform
        # (resize 256, center crop 224, ImageNet mean and std).
        transform = weights.transforms()
        preprocessing = repr(transform)
        library, weights_name = "torchvision", TORCHVISION_WEIGHTS[arch]
        layer = "penultimate (final classifier layer removed)"
    else:
        is_clip = arch.endswith(CLIP_SUFFIX)
        # num_classes=0 removes timm's classifier, so the output is the pooled penultimate
        # layer (for VGG, fc7 after its ReLU). CLIP keeps its default head, which is the
        # projection into the image embedding.
        kwargs = {} if is_clip else {"num_classes": 0}
        model = timm.create_model(arch, pretrained=pretrained, **kwargs)
        # The model's own eval preprocessing (size, crop, interpolation, mean, std).
        data_config = timm.data.resolve_model_data_config(model)
        transform = timm.data.create_transform(**data_config, is_training=False)
        preprocessing = {k: list(v) if isinstance(v, tuple) else v for k, v in data_config.items()}
        library = "timm"
        weights_name = (model.pretrained_cfg.get("hf_hub_id") or arch) if pretrained else None
        layer = "CLIP image embedding" if is_clip else "penultimate (pooled, classifier removed)"

    meta = {
        "model": model_name,
        "architecture": arch,
        "library": library,
        "pretrained": pretrained,
        "weights": weights_name if pretrained else None,
        "init_seed": seed,
        "layer": layer,
        "preprocessing": preprocessing,
    }
    return model.eval(), transform, meta


def extract_features(model_name: str, image_paths, concept_ids, *, layer: str = "penultimate",
                     batch_size: int = 64, device: str = "cuda",
                     num_workers: int | None = None) -> FeatureSet:
    """Run a model over images and return a FeatureSet. Needs the features extra (torch, timm).

    model_name: a name from docs/model_inventory.csv (e.g. resnet50.tv_in1k,
    resnet50.untrained_s0, alexnet, resnet50_clip.openai), or "pixels" for the raw-pixel floor.
    image_paths, concept_ids: one entry per image, in the order to keep.
    layer: only "penultimate" is supported (CLIP: its final image embedding).
    num_workers: processes decoding images; default = CPUs given to the job.

    Each image gets the model's own eval preprocessing. Features are computed in float32 and
    returned in input order. meta records model, weights, layer, preprocessing, seed, device
    and library versions.
    """
    import timm
    import torch
    import torchvision

    if layer != "penultimate":
        raise ValueError("only layer='penultimate' is implemented")
    image_paths = [Path(p) for p in image_paths]
    if len(image_paths) != len(concept_ids):
        raise ValueError("image_paths and concept_ids must have the same length")

    model, transform, meta = _build_model(model_name)
    model = model.to(device)
    if num_workers is None:
        num_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))

    # shuffle=False keeps the output rows in the same order as image_paths.
    loader = torch.utils.data.DataLoader(_ImageFiles(image_paths, transform),
                                         batch_size=batch_size, shuffle=False,
                                         num_workers=num_workers)
    chunks = []
    with torch.inference_mode():
        for batch in loader:
            out = model(batch.to(device))
            chunks.append(out.float().flatten(1).cpu().numpy())
    features = np.concatenate(chunks)

    meta.update({
        "feature_width": int(features.shape[1]),
        "n_images": int(features.shape[0]),
        "device": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else str(device),
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                     "timm": timm.__version__, "numpy": np.__version__},
    })
    return FeatureSet(
        features=features.astype(np.float32),
        # wnid/filename: unique, and says where each image came from.
        image_ids=np.array([f"{p.parent.name}/{p.name}" for p in image_paths]),
        concept_ids=np.asarray(concept_ids, dtype=str),
        meta=meta,
    )
