"""PyTorch integration for RadFiled3D.

Requires the optional ``pytorch`` extra::

    pip install "RadFiled3D[pytorch]"

The rest of :mod:`radfiled3d` works without PyTorch.
"""

try:
    import torch as _torch  # noqa: F401
except ModuleNotFoundError as exc:  # pragma: no cover - depends on the environment
    raise ModuleNotFoundError(
        "radfiled3d.pytorch requires PyTorch, which is an optional dependency. "
        'Install it with: pip install "RadFiled3D[pytorch]"  (or: pip install torch). '
        "The core package radfiled3d does not need PyTorch."
    ) from exc

from .radiationfieldloader import DataLoaderBuilder, RadiationFieldDataset
from .types import RadiationField, RadiationFieldChannel, DirectionalInput, PositionalInput, TrainingInputData
