from typing import NamedTuple, Union
from torch import Tensor


class RadiationFieldChannel(NamedTuple):
    spectrum: Tensor
    flux: Tensor
    error: Union[Tensor, None] = None
    #: von-Mises-Fisher lobes, flattened to one component axis of ``lobes * 5``.
    #: The five values per lobe are ``(weight, mean.x, mean.y, mean.z, kappa)``, so a
    #: field-shaped tensor ``(25, x, y, z)`` reshapes to ``(5, 5, x, y, z)`` to recover
    #: the lobe structure. ``None`` when the field has no ``vmf_lobes`` layer.
    vmf_lobes: Union[Tensor, None] = None


class RadiationField(NamedTuple):
    scatter_field: RadiationFieldChannel
    direct_beam: RadiationFieldChannel


class DirectionalInput(NamedTuple):
    direction: Tensor
    origin: Tensor
    spectrum: Tensor
    geometry: Union[Tensor, None] = None
    beam_shape_type: Union[Tensor, None] = None
    beam_shape_parameters: Union[Tensor, None] = None


class TranslationalInput(NamedTuple):
    direction: Tensor
    origin: Tensor
    spectrum: Tensor
    translation: Tensor
    geometry: Union[Tensor, None] = None
    beam_shape_type: Union[Tensor, None] = None
    beam_shape_parameters: Union[Tensor, None] = None


class PositionalInput(NamedTuple):
    direction: Tensor
    origin: Tensor
    spectrum: Tensor
    position: Tensor
    geometry: Union[Tensor, None] = None
    beam_shape_type: Union[Tensor, None] = None
    beam_shape_parameters: Union[Tensor, None] = None


class TrainingInputData(NamedTuple):
    input: Union[DirectionalInput, PositionalInput]
    ground_truth: Union[RadiationField, RadiationFieldChannel]
