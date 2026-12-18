from .cartesian import CartesianFieldDataset
from ... import CartesianRadiationField, VoxelCollectionRequest, VoxelCollection, VoxelCollectionAccessor, FieldShape
from ...glm import vec2
from ...metadata.v1 import Metadata
from .base import MetadataLoadMode
from ..types import RadiationField, TrainingInputData, DirectionalInput, RadiationFieldChannel, PositionalInput, TranslationalInput
from ..helpers import RadiationFieldHelper
import torch
from torch import Tensor
from typing import Union
from .processing import DataProcessing


class RadField3DDataset(CartesianFieldDataset):
    """
    A dataset for radiation fields generated with the RadField3D generator.
    This dataset is a subclass of CartesianFieldDataset and provides methods to access radiation fields.
    It is designed to work with the RadField3D format, which includes metadata and radiation fields.
    The dataset can be initialized with a list of file paths or a zip file containing the radiation fields.
    It supports loading radiation fields and their metadata, and provides a method to access the radiation field data as PyTorch tensors.
    The dataset returns instances of TrainingInputData, which contains the input as a DirectionalInput as well as the ground truth as a RadiationField.
    The shape of the ground truth tensors is (c, x, y, z) c is the number of channels (typically 32 for spectra and 1 for all other layers), and (x, y, z) are the dimensions of the radiation field.
    The shape of the input tensor is (3,) for the tube direction and (n,) for the tube spectrum, where n is the number of bins in the tube spectrum.
    The dataset can apply data processing techniques to the input data.
    The dataset respects beam shape parameters, if available in the metadata.
    """
    GROUND_TRUTH_CHANNELS = ["scatter_field", "direct_beam"]
    GROUND_TRUTH_LAYERS = ["spectrum", "flux", "error"]
    #: Optional directional layer. Loaded only when the stored fields actually carry it,
    #: so datasets written before vMF support keep working unchanged.
    VMF_LAYER = "vmf_lobes"
    JOINED_CHANNEL = "radiation"

    def __init__(self, file_paths: list[str] = None, zip_file: str = None, data_processings: list[DataProcessing] = None, joined_channels: Union[bool, None] = None):
        super().__init__(file_paths=file_paths, zip_file=zip_file, metadata_load_mode=MetadataLoadMode.FULL)
        self.data_processings = data_processings if data_processings is not None else []
        self._field_dimensions = None
        self._has_geometry = None
        self._has_vmf = None
        # None -> auto-detect from the stored channels; True/False -> forced.
        self._joined_channels = joined_channels

    @property
    def field_dimensions(self) -> tuple[float, float, float]:
        if self._field_dimensions is None:
            field = self._get_field(0)
            self._field_dimensions = (
                field.get_voxel_counts().x * field.get_voxel_dimensions().x,
                field.get_voxel_counts().y * field.get_voxel_dimensions().y,
                field.get_voxel_counts().z * field.get_voxel_dimensions().z
            )
        return self._field_dimensions

    @property
    def has_geometry(self) -> bool:
        if self._has_geometry is None:
            self._has_geometry = self._get_field(0).has_channel("geometry")
        return self._has_geometry

    @property
    def has_vmf(self) -> bool:
        """True if the stored fields carry a ``vmf_lobes`` layer in their ground-truth
        channels. Auto-detected once from the first field."""
        if self._has_vmf is None:
            field = self._get_field(0)
            channel = self._joined_channel_name() if self.joined_channels else self.GROUND_TRUTH_CHANNELS[0]
            self._has_vmf = field.has_channel(channel) and field.get_channel(channel).has_layer(self.VMF_LAYER)
        return self._has_vmf

    @property
    def ground_truth_layers(self) -> list[str]:
        """The layers actually loaded as ground truth, including ``vmf_lobes`` where present."""
        return [*self.GROUND_TRUTH_LAYERS, self.VMF_LAYER] if self.has_vmf else list(self.GROUND_TRUTH_LAYERS)

    @property
    def joined_channels(self) -> bool:
        """True if the dataset stores a single joined ground-truth channel, False if it stores the
        separate scatter_field + direct_beam channels. Auto-detected from the field structure unless
        set explicitly at construction (joined_channels=...)."""
        if self._joined_channels is None:
            names = self._get_field(0).get_channel_names()
            self._joined_channels = not all(c in names for c in self.GROUND_TRUTH_CHANNELS)
        return self._joined_channels

    def _joined_channel_name(self) -> str:
        names = [c for c in self._get_field(0).get_channel_names() if c != "geometry"]
        if self.JOINED_CHANNEL in names:
            return self.JOINED_CHANNEL
        return names[0] if len(names) == 1 else self.JOINED_CHANNEL

    def _access_field_arrays(self, idx: int, channels: list[str], layers: list[str]) -> dict:
        if self.is_dataset_zipped:
            return self.field_accessor.access_field_arrays_from_buffer(self.load_file_buffer(idx), channels, layers, True)
        return self.field_accessor.access_field_arrays(self.file_paths[idx], channels, layers, True)

    def _load_ground_truth(self, idx: int) -> Union[RadiationField, RadiationFieldChannel]:
        layers = self.ground_truth_layers
        if self.joined_channels:
            channel = self._joined_channel_name()
            arrays = self._access_field_arrays(idx, [channel], layers)
            return RadiationFieldChannel(
                spectrum=torch.from_numpy(arrays[channel]["spectrum"]),
                flux=torch.from_numpy(arrays[channel]["flux"]),
                error=torch.from_numpy(arrays[channel]["error"]),
                vmf_lobes=torch.from_numpy(arrays[channel][self.VMF_LAYER]) if self.has_vmf else None
            )

        arrays = self._access_field_arrays(idx, self.GROUND_TRUTH_CHANNELS, layers)

        def t(channel: str, layer: str) -> Tensor:
            return torch.from_numpy(arrays[channel][layer])

        def channel_of(name: str) -> RadiationFieldChannel:
            return RadiationFieldChannel(
                spectrum=t(name, "spectrum"),
                flux=t(name, "flux"),
                error=t(name, "error"),
                vmf_lobes=t(name, self.VMF_LAYER) if self.has_vmf else None
            )

        return RadiationField(
            scatter_field=channel_of("scatter_field"),
            direct_beam=channel_of("direct_beam")
        )

    def _maybe_add_geometry(self, input: DirectionalInput, idx: int) -> DirectionalInput:
        return input

    def __len__(self):
        dataset_size = super().__len__()
        multiplicator = 1.0
        if self.data_processings is not None:
            for aug in self.data_processings:
                multiplicator *= aug.dataset_multiplier()
        return int(dataset_size * multiplicator)

    def __getitem__(self, idx: int) -> TrainingInputData:
        idx = idx % len(self.file_paths)
        metadata = self._get_metadata(idx)
        assert isinstance(metadata, Metadata), "Metadata must be of type RadiationFieldMetadataV1."
        with torch.no_grad():
            input = self._maybe_add_geometry(self._build_input(metadata), idx)
            return TrainingInputData(input=input, ground_truth=self._load_ground_truth(idx))

    def _build_input(self, metadata: Metadata) -> DirectionalInput:
        metadata_header = metadata.get_header()
        abc = (
            metadata_header.simulation.tube.radiation_direction.x,
            metadata_header.simulation.tube.radiation_direction.y,
            metadata_header.simulation.tube.radiation_direction.z
        )
        tube_origin = (
            metadata_header.simulation.tube.radiation_origin.x,
            metadata_header.simulation.tube.radiation_origin.y,
            metadata_header.simulation.tube.radiation_origin.z
        )
        tube_direction = torch.tensor([abc[0], abc[1], abc[2]], dtype=torch.float32)
        tube_origin = torch.tensor([tube_origin[0], tube_origin[1], tube_origin[2]], dtype=torch.float32)
        field_dimensions = torch.tensor([self.field_dimensions[0], self.field_dimensions[1], self.field_dimensions[2]], dtype=torch.float32)
        tube_origin = (tube_origin + (0.5 * field_dimensions)) / field_dimensions  # Normalize to [0, 1], assuming the origin is at the center of the field
        tube_spectrum = metadata.simulation.tube.spectrum
        if tube_spectrum is not None:
            tube_spectrum = torch.tensor(tube_spectrum[:, 1], dtype=torch.float32)  # Only take the counts, not the bin edges

        field_shape = metadata.simulation.tube.field_shape
        field_shape_params = None
        if field_shape is not None:
            if field_shape == FieldShape.CONE:
                field_shape_params = torch.tensor([metadata.simulation.tube.opening_angle_deg], dtype=torch.float32)
            elif field_shape == FieldShape.RECTANGLE:
                rect: vec2 = metadata.simulation.tube.field_rect_dimensions_m
                field_shape_params = torch.tensor([rect.x, rect.y], dtype=torch.float32)
            elif field_shape == FieldShape.ELLIPSIS:
                angles: vec2 = metadata.simulation.tube.field_ellipsis_opening_angles_deg
                field_shape_params = torch.tensor([angles.x, angles.y], dtype=torch.float32)
            else:
                raise RuntimeError(f"Unsupported field shape: {field_shape}")
            field_shape = torch.tensor([int(field_shape)], dtype=torch.float32)

        return DirectionalInput(
            direction=tube_direction,
            origin=tube_origin,
            spectrum=tube_spectrum,
            beam_shape_parameters=field_shape_params,
            beam_shape_type=field_shape
        )

    def transform2training_input(self, field: CartesianRadiationField, metadata: Metadata) -> TrainingInputData:
        with torch.no_grad():
            def channel_of(name: str) -> RadiationFieldChannel:
                load = RadiationFieldHelper.load_tensor_from_field
                return RadiationFieldChannel(
                    spectrum=load(field, name, "spectrum"),
                    flux=load(field, name, "flux"),
                    error=load(field, name, "error"),
                    vmf_lobes=load(field, name, self.VMF_LAYER) if self.has_vmf else None
                )

            if self.joined_channels:
                rad_field = channel_of(self._joined_channel_name())
            else:
                rad_field = RadiationField(
                    scatter_field=channel_of("scatter_field"),
                    direct_beam=channel_of("direct_beam")
                )
            return TrainingInputData(input=self._build_input(metadata), ground_truth=rad_field)
        
    def apply_processings(self, input: TrainingInputData) -> TrainingInputData:
        """
        Apply all data processing modules to the input data.
        :param input: The input data to process.
        :return: The processed input data.
        """
        for processing in self.data_processings:
            input = processing(input)
        return input


class RadField3DTranslationDataset(RadField3DDataset):
    """
    A RadField3DDataset that also exposes the patient translation as part of the model input.

    The translation is the value sampled during dataset generation and stored in each field's dynamic
    metadata under 'patient_translation' (a vec3, in metres). This dataset returns a TranslationalInput
    (a DirectionalInput extended with the translation vector) instead of a DirectionalInput. Use it for
    datasets generated with patient translation enabled; the metadata key must be present.
    """

    def _build_input(self, metadata: Metadata) -> TranslationalInput:
        base = super()._build_input(metadata)
        translation = metadata.simulation.patient_translation
        if translation is None:
            raise ValueError(
                "RadField3DTranslationDataset requires a 'patient_translation' entry in the field's "
                "dynamic metadata (generate the dataset with patient translation enabled)."
            )
        return TranslationalInput(
            direction=base.direction,
            origin=base.origin,
            spectrum=base.spectrum,
            translation=torch.tensor([translation.x, translation.y, translation.z], dtype=torch.float32),
            geometry=base.geometry,
            beam_shape_type=base.beam_shape_type,
            beam_shape_parameters=base.beam_shape_parameters,
        )


class RadField3DVoxelwiseDataset(RadField3DDataset):
    """
    A dataset for radiation fields generated with the RadField3D generator that loads single voxels.
    This dataset is a subclass of RadField3DDataset and interates a RadField3D datasets per voxel.
    It provides methods to access radiation fields and their metadata, and provides a method to access the radiation field data as PyTorch tensors.
    The dataset returns instances of TrainingInputData, which contains the input as a PositionalInput as well as the ground truth as a RadiationField.
    The shape of the ground truth tensors is (c, x, y, z) c is the number of channels (typically 32 for spectra and 1 for all other layers), and (x, y, z) are the dimensions of the radiation field.
    The shape of the input tensor is (3,) for the voxel position in normalized world space [0..1] as well as the tube direction and (n,) for the tube spectrum, where n is the number of bins in the tube spectrum.
    The dataset respects beam shape parameters, if available in the metadata.
    The dataset respects geometry information, if available in the .rf3 files.
    """

    def __init__(self, file_paths: list[str] = None, zip_file: str = None, data_processings: list[DataProcessing] = None):
        super().__init__(file_paths=file_paths, zip_file=zip_file, data_processings=data_processings)
        self._field_dimensions = None
        self.cached_metadata: DirectionalInput = None
        self.cached_fields: RadiationField = None
        self._has_geometry = None

    @property
    def field_dimensions(self) -> tuple[float, float, float]:
        if self._field_dimensions is None:
            field = self._get_field(0)
            self._field_dimensions = (
                field.get_voxel_counts().x * field.get_voxel_dimensions().x,
                field.get_voxel_counts().y * field.get_voxel_dimensions().y,
                field.get_voxel_counts().z * field.get_voxel_dimensions().z
            )
        return self._field_dimensions
    
    @property
    def has_geometry(self) -> bool:
        if self._has_geometry is None:
            field = self._get_field(0)
            self._has_geometry = field.has_channel("geometry")
        return self._has_geometry

    def fetch_data2cache(self, files: list[str], external_fields_cache: RadiationField = None, external_metadata_cache: DirectionalInput = None) -> tuple[DirectionalInput, RadiationField]:
        """
        Fetches the data for a single voxel and returns it as a TrainingInputData instance.
        This method is used to load the data for a single voxel from the dataset.
        :param files: List of file paths to the radiation fields.
        :param external_fields_cache: Optional external cache for the radiation fields. Default: None, which means the internal cache will be used.
        :param external_metadata_cache: Optional external cache for the metadata. Default: None, which means the internal cache will be used.
        :return: A tuple containing the metadata and the radiation fields as RadiationField and DirectionalInput instances.
        """
        fields_cache = self.cached_fields if external_fields_cache is None else external_fields_cache
        metadata_cache = self.cached_metadata if external_metadata_cache is None else external_metadata_cache
        for i, file in enumerate(files):
            field = self._get_field_by_path(file)
            metadata = self._get_metadata_by_path(file)
            data = self.transform2training_input(field, metadata)
            metadata_cache.direction[i] = data.input.direction.detach()
            metadata_cache.origin[i] = data.input.origin.detach()
            metadata_cache.spectrum[i] = data.input.spectrum.detach()
            if metadata_cache.geometry is not None and data.input.geometry is not None:
                metadata_cache.geometry[i] = data.input.geometry.detach()
            if metadata_cache.beam_shape_parameters is not None and data.input.beam_shape_parameters is not None:
                metadata_cache.beam_shape_parameters[i] = data.input.beam_shape_parameters.detach()
            if metadata_cache.beam_shape_type is not None and data.input.beam_shape_type is not None:
                metadata_cache.beam_shape_type[i] = data.input.beam_shape_type.detach()
            for cache_channel, gt_channel in (
                (fields_cache.scatter_field, data.ground_truth.scatter_field),
                (fields_cache.direct_beam, data.ground_truth.direct_beam),
            ):
                cache_channel.spectrum[i] = gt_channel.spectrum.detach()
                cache_channel.flux[i] = gt_channel.flux.detach()
                cache_channel.error[i] = gt_channel.error.detach()
                if cache_channel.vmf_lobes is not None and gt_channel.vmf_lobes is not None:
                    cache_channel.vmf_lobes[i] = gt_channel.vmf_lobes.detach()
        metadata_cache.direction.requires_grad_(False)
        metadata_cache.origin.requires_grad_(False)
        metadata_cache.spectrum.requires_grad_(False)
        if metadata_cache.geometry is not None:
            metadata_cache.geometry.requires_grad_(False)
        if metadata_cache.beam_shape_parameters is not None:
            metadata_cache.beam_shape_parameters.requires_grad_(False)
        if metadata_cache.beam_shape_type is not None:
            metadata_cache.beam_shape_type.requires_grad_(False)
        for cache_channel in (fields_cache.scatter_field, fields_cache.direct_beam):
            cache_channel.spectrum.requires_grad_(False)
            cache_channel.flux.requires_grad_(False)
            cache_channel.error.requires_grad_(False)
            if cache_channel.vmf_lobes is not None:
                cache_channel.vmf_lobes.requires_grad_(False)

        return metadata_cache, fields_cache

    def prefetch_data(self):
        """
        Prefetches all data in the dataset to speed up training.
        This method loads all radiation fields and their metadata into memory.
        """
        if self.cached_metadata is not None and self.cached_fields is not None:
            raise RuntimeError("Data has already been prefetched. Please create a new dataset instance to reload the data.")
        if len(self.file_paths) == 0:
            raise RuntimeError("No files found in the dataset. Please check the file paths or zip file.")
        first_data = super().__getitem__(0)
        with torch.no_grad():
            field_voxel_counts = first_data.ground_truth.scatter_field.spectrum.shape[1:4]
            scatter_spectrum_bins = first_data.ground_truth.scatter_field.spectrum.shape[0]
            direct_spectrum_bins = first_data.ground_truth.direct_beam.spectrum.shape[0]

            def vmf_cache(gt_channel) -> Union[Tensor, None]:
                if gt_channel.vmf_lobes is None:
                    return None
                return torch.empty(
                    (len(self.file_paths), gt_channel.vmf_lobes.shape[0], *field_voxel_counts),
                    dtype=torch.float32
                ).share_memory_()
            self.cached_metadata = DirectionalInput(
                direction=torch.empty((len(self.file_paths), 3), dtype=torch.float32).share_memory_(),
                origin=torch.empty((len(self.file_paths), 3), dtype=torch.float32).share_memory_(),
                spectrum=torch.empty((len(self.file_paths), first_data.input.spectrum.shape[0]), dtype=torch.float32).share_memory_(),
                geometry=torch.empty((len(self.file_paths), *first_data.input.geometry.shape), dtype=torch.float32).share_memory_() if first_data.input.geometry is not None else None,
                beam_shape_parameters=torch.empty((len(self.file_paths), first_data.input.beam_shape_parameters.shape[0]), dtype=torch.float32).share_memory_() if first_data.input.beam_shape_parameters is not None else None,
                beam_shape_type=torch.empty((len(self.file_paths), 1), dtype=torch.float32).share_memory_() if first_data.input.beam_shape_type is not None else None
            )

            self.cached_fields = RadiationField(
                scatter_field=RadiationFieldChannel(
                    spectrum=torch.empty((len(self.file_paths), scatter_spectrum_bins, *field_voxel_counts), dtype=torch.float32).share_memory_(),
                    flux=torch.empty((len(self.file_paths), 1, *field_voxel_counts), dtype=torch.float32).share_memory_(),
                    error=torch.empty((len(self.file_paths), 1, *field_voxel_counts), dtype=torch.float32).share_memory_(),
                    vmf_lobes=vmf_cache(first_data.ground_truth.scatter_field)
                ),
                direct_beam=RadiationFieldChannel(
                    spectrum=torch.empty((len(self.file_paths), direct_spectrum_bins, *field_voxel_counts), dtype=torch.float32).share_memory_(),
                    flux=torch.empty((len(self.file_paths), 1, *field_voxel_counts), dtype=torch.float32).share_memory_(),
                    error=torch.empty((len(self.file_paths), 1, *field_voxel_counts), dtype=torch.float32).share_memory_(),
                    vmf_lobes=vmf_cache(first_data.ground_truth.direct_beam)
                )
            )

            self.cached_metadata, self.cached_fields = self.fetch_data2cache(self.file_paths)
    
    def load_voxel_training_data_from_cache(self, idx: Union[int, Tensor], xyz: Union[Tensor, tuple[int, int, int]], external_fields_cache: RadiationField = None, external_metadata_cache: DirectionalInput = None) -> TrainingInputData:
        cached_fields = self.cached_fields if external_fields_cache is None else external_fields_cache
        cached_metadata = self.cached_metadata if external_metadata_cache is None else external_metadata_cache
        xyz = torch.tensor(xyz, dtype=torch.float32, device=cached_fields.scatter_field.flux.device, requires_grad=False) if not isinstance(xyz, Tensor) else xyz
        xyz_idx = xyz.long()
        # xyz is either a single (3,) voxel or a batch of (n, 3). Taking xyz_idx[0..2] works only
        # in the first case; for a batch it picks the first three *rows*, which silently happens to
        # broadcast when the batch size is exactly 3 and raises an IndexError otherwise.
        if xyz_idx.ndim == 1:
            vx, vy, vz = xyz_idx[0], xyz_idx[1], xyz_idx[2]
        else:
            vx, vy, vz = xyz_idx[:, 0], xyz_idx[:, 1], xyz_idx[:, 2]

        def voxel_of(cache_channel: RadiationFieldChannel) -> RadiationFieldChannel:
            def pick(t: Union[Tensor, None]) -> Union[Tensor, None]:
                return t[idx, :, vx, vy, vz].clone() if t is not None else None
            return RadiationFieldChannel(
                spectrum=pick(cache_channel.spectrum),
                flux=pick(cache_channel.flux),
                error=pick(cache_channel.error),
                vmf_lobes=pick(cache_channel.vmf_lobes)
            )

        field = RadiationField(
            scatter_field=voxel_of(cached_fields.scatter_field),
            direct_beam=voxel_of(cached_fields.direct_beam)
        ) if cached_fields is not None else None
        # normalize xyz to 0 to 1
        field_voxel_counts = torch.tensor([self.field_voxel_counts.x, self.field_voxel_counts.y, self.field_voxel_counts.z], dtype=torch.float32, device=xyz.device, requires_grad=False)
        xyz = xyz / (field_voxel_counts - 1.0) # Normalize xyz to [0, 1]

        input = PositionalInput(
            position=xyz,
            direction=cached_metadata.direction[idx].clone(),
            origin=cached_metadata.origin[idx].clone(),
            spectrum=cached_metadata.spectrum[idx].clone(),
            geometry=cached_metadata.geometry[idx].clone() if cached_metadata.geometry is not None else None,
            beam_shape_parameters=cached_metadata.beam_shape_parameters[idx].clone() if cached_metadata.beam_shape_parameters is not None else None,
            beam_shape_type=cached_metadata.beam_shape_type[idx].clone() if cached_metadata.beam_shape_type is not None else None
        ) if cached_metadata is not None else None

        return TrainingInputData(
            input=input,
            ground_truth=field
        )

    def __getitem__(self, idx: int) -> TrainingInputData:
        voxel_idx = idx % self.voxels_per_field
        file_idx = idx // self.voxels_per_field
        xyz = (
            voxel_idx % self.field_voxel_counts.x,
            (voxel_idx // self.field_voxel_counts.x) % self.field_voxel_counts.y,
            voxel_idx // (self.field_voxel_counts.x * self.field_voxel_counts.y)
        )
        xyz = torch.tensor([xyz[0], xyz[1], xyz[2]], dtype=torch.float32, requires_grad=False)

        if self.cached_metadata is not None:
            return self.load_voxel_training_data_from_cache(file_idx, xyz)
        else:
            scatter_spectrum = self._get_voxel_flat(file_idx=file_idx, vx_idx=voxel_idx, channel_name="scatter_field", layer_name="spectrum").get_histogram()
            scatter_flux = self._get_voxel_flat(file_idx=file_idx, vx_idx=voxel_idx, channel_name="scatter_field", layer_name="flux").get_data()
            scatter_error = self._get_voxel_flat(file_idx=file_idx, vx_idx=voxel_idx, channel_name="scatter_field", layer_name="error").get_data()
            xray_spectrum = self._get_voxel_flat(file_idx=file_idx, vx_idx=voxel_idx, channel_name="direct_beam", layer_name="spectrum").get_histogram()
            xray_flux = self._get_voxel_flat(file_idx=file_idx, vx_idx=voxel_idx, channel_name="direct_beam", layer_name="flux").get_data()
            xray_error = self._get_voxel_flat(file_idx=file_idx, vx_idx=voxel_idx, channel_name="direct_beam", layer_name="error").get_data()
            geometry = self._get_voxel_flat(file_idx=file_idx, vx_idx=voxel_idx, channel_name="geometry", layer_name="density").get_data() if self.has_geometry else None
            field = RadiationField(
                scatter_field=RadiationFieldChannel(
                    spectrum=torch.tensor(scatter_spectrum, dtype=torch.float32, device=xyz.device, requires_grad=False),
                    flux=torch.tensor(scatter_flux, dtype=torch.float32, device=xyz.device, requires_grad=False),
                    error=torch.tensor(scatter_error, dtype=torch.float32, device=xyz.device, requires_grad=False)
                ),
                direct_beam=RadiationFieldChannel(
                    spectrum=torch.tensor(xray_spectrum, dtype=torch.float32, device=xyz.device, requires_grad=False),
                    flux=torch.tensor(xray_flux, dtype=torch.float32, device=xyz.device, requires_grad=False),
                    error=torch.tensor(xray_error, dtype=torch.float32, device=xyz.device, requires_grad=False)
                )
            )
            metadata: Metadata = self._get_metadata(file_idx)
            metadata_header = metadata.get_header()
            abc = (
                metadata_header.simulation.tube.radiation_direction.x,
                metadata_header.simulation.tube.radiation_direction.y,
                metadata_header.simulation.tube.radiation_direction.z
            )
            tube_origin = (
                metadata_header.simulation.tube.radiation_origin.x,
                metadata_header.simulation.tube.radiation_origin.y,
                metadata_header.simulation.tube.radiation_origin.z
            )
            tube_direction = torch.tensor([abc[0], abc[1], abc[2]], dtype=torch.float32, device=xyz.device, requires_grad=False)
            tube_origin = torch.tensor([tube_origin[0], tube_origin[1], tube_origin[2]], dtype=torch.float32, device=xyz.device, requires_grad=False)
            field_dimensions = torch.tensor([self.field_dimensions[0], self.field_dimensions[1], self.field_dimensions[2]], dtype=torch.float32)
            tube_origin = (tube_origin + (0.5 * field_dimensions)) / field_dimensions # Normalize to [0, 1], assuming the origin is at the center of the field
            tube_spectrum = metadata.simulation.tube.spectrum
            if tube_spectrum is not None:
                tube_spectrum = torch.tensor(tube_spectrum[:, 1], dtype=torch.float32, device=xyz.device, requires_grad=False)

            field_shape = metadata.simulation.tube.field_shape
            beam_shape_params = None
            if field_shape is not None:
                if field_shape == FieldShape.CONE:
                    beam_shape_params = torch.tensor([metadata.simulation.tube.opening_angle_deg], dtype=torch.float32)
                elif field_shape == FieldShape.RECTANGLE:
                    rect: vec2 = metadata.simulation.tube.field_rect_dimensions_m
                    beam_shape_params = torch.tensor([rect.x, rect.y], dtype=torch.float32)
                elif field_shape == FieldShape.ELLIPSIS:
                    angles: vec2 = metadata.simulation.tube.field_ellipsis_opening_angles_deg
                    beam_shape_params = torch.tensor([angles.x, angles.y], dtype=torch.float32)
                else:
                    raise RuntimeError(f"Unsupported field shape: {field_shape}")
                field_shape = torch.tensor([int(field_shape)], dtype=torch.float32)

            field_voxel_counts = torch.tensor([self.field_voxel_counts.x, self.field_voxel_counts.y, self.field_voxel_counts.z], dtype=torch.float32, device=xyz.device, requires_grad=False)
            xyz = xyz / (field_voxel_counts - 1.0) # Normalize xyz to [0, 1]

            input = PositionalInput(
                position=xyz,
                origin=tube_origin,
                direction=tube_direction,
                spectrum=tube_spectrum,
                geometry=geometry,
                beam_shape_parameters=beam_shape_params,
                beam_shape_type=field_shape
            )
            return TrainingInputData(
                input=input,
                ground_truth=field
            )

    def __len__(self):
        return super().__len__() * self.voxels_per_field

    def __getitems__(self, indices) -> Union[TrainingInputData, list[TrainingInputData]]:
        indices = torch.tensor(
            indices,
            dtype=torch.int64,
            device=self.cached_fields.scatter_field.flux.device if self.cached_fields is not None else None,
            requires_grad=False
        ) if not isinstance(indices, Tensor) else indices
        file_indices = indices // self.voxels_per_field
        voxel_indices = indices % self.voxels_per_field
        xyz = torch.empty((len(indices), 3), dtype=torch.float32, requires_grad=False, device=indices.device)
        xyz[:, 0] = voxel_indices % self.field_voxel_counts.x
        xyz[:, 1] = (voxel_indices // self.field_voxel_counts.x) % self.field_voxel_counts.y
        xyz[:, 2] = voxel_indices // (self.field_voxel_counts.x * self.field_voxel_counts.y)

        if self.cached_metadata is not None and self.cached_fields is not None:
            return self.load_voxel_training_data_from_cache(file_indices, xyz)
        else:
            accessor = VoxelCollectionAccessor(
                self.field_accessor,
                [
                    "scatter_field",
                    "direct_beam"
                ],
                self.ground_truth_layers
            )
            geom_accessor = VoxelCollectionAccessor(self.field_accessor, ["geometry"], ["density"]) if self.has_geometry else None
            field_voxel_counts = torch.tensor([self.field_voxel_counts.x, self.field_voxel_counts.y, self.field_voxel_counts.z], dtype=torch.float32, device=xyz.device, requires_grad=False)

            requests = []
            unique_file_indices = torch.unique(file_indices)
            metadata: PositionalInput = None
            vx_count = 0
            for file_idx in unique_file_indices:
                voxel_request = VoxelCollectionRequest(
                    self.file_paths[file_idx.item()],
                    voxel_indices=voxel_indices[file_indices == file_idx].cpu().numpy()
                )
                requests.append(voxel_request)
                raw_metadata: Metadata = self._get_metadata(file_idx.item())
                metadata_header = raw_metadata.get_header()
                abc = (
                    metadata_header.simulation.tube.radiation_direction.x,
                    metadata_header.simulation.tube.radiation_direction.y,
                    metadata_header.simulation.tube.radiation_direction.z
                )
                tube_origin = (
                    metadata_header.simulation.tube.radiation_origin.x,
                    metadata_header.simulation.tube.radiation_origin.y,
                    metadata_header.simulation.tube.radiation_origin.z
                )
                tube_spectrum = torch.tensor(raw_metadata.simulation.tube.spectrum[:, 1], dtype=torch.float32, device=xyz.device, requires_grad=False)
                tube_origin = torch.tensor([tube_origin[0], tube_origin[1], tube_origin[2]], dtype=torch.float32, device=xyz.device, requires_grad=False)
                field_dimensions = torch.tensor([self.field_dimensions[0], self.field_dimensions[1], self.field_dimensions[2]], dtype=torch.float32)
                tube_origin = (tube_origin + (0.5 * field_dimensions)) / field_dimensions # Normalize to [0, 1], assuming the origin is at the center of the field
                field_shape = raw_metadata.simulation.tube.field_shape
                beam_shape_params = None
                if field_shape is not None:
                    if field_shape == FieldShape.CONE:
                        beam_shape_params = torch.tensor([raw_metadata.simulation.tube.opening_angle_deg], dtype=torch.float32)
                    elif field_shape == FieldShape.RECTANGLE:
                        rect: vec2 = raw_metadata.simulation.tube.field_rect_dimensions_m
                        beam_shape_params = torch.tensor([rect.x, rect.y], dtype=torch.float32)
                    elif field_shape == FieldShape.ELLIPSIS:
                        angles: vec2 = raw_metadata.simulation.tube.field_ellipsis_opening_angles_deg
                        beam_shape_params = torch.tensor([angles.x, angles.y], dtype=torch.float32)
                    else:
                        raise RuntimeError(f"Unsupported field shape: {field_shape}")
                    field_shape = torch.tensor([int(field_shape)], dtype=torch.float32)

                if metadata is None:
                    metadata: PositionalInput = PositionalInput(
                        position=xyz / (field_voxel_counts - 1.0),  # Normalize xyz to [0, 1]
                        direction=torch.empty((len(indices), 3), dtype=torch.float32, device=xyz.device, requires_grad=False),
                        origin=torch.empty((len(indices), 3), dtype=torch.float32, device=xyz.device, requires_grad=False),
                        spectrum=torch.empty((len(indices), tube_spectrum.shape[-1]), dtype=torch.float32, device=xyz.device, requires_grad=False),
                        geometry=None,
                        beam_shape_parameters=torch.empty((len(indices), 1), dtype=torch.float32, device=xyz.device, requires_grad=False) if raw_metadata.simulation.tube.field_shape is not None else None,
                        beam_shape_type=torch.empty((len(indices), 1), dtype=torch.float32, device=xyz.device, requires_grad=False) if raw_metadata.simulation.tube.field_shape is not None else None
                    )

                metadata.direction[vx_count:vx_count + len(voxel_request.voxel_indices), 0] = abc[0]
                metadata.direction[vx_count:vx_count + len(voxel_request.voxel_indices), 1] = abc[1]
                metadata.direction[vx_count:vx_count + len(voxel_request.voxel_indices), 2] = abc[2]
                
                metadata.spectrum[vx_count:vx_count + len(voxel_request.voxel_indices), :] = tube_spectrum
                if field_shape is not None:
                    metadata.beam_shape_parameters[vx_count:vx_count + len(voxel_request.voxel_indices), :] = beam_shape_params
                    metadata.beam_shape_type[vx_count:vx_count + len(voxel_request.voxel_indices), :] = field_shape
                metadata.origin[vx_count:vx_count + len(voxel_request.voxel_indices), :] = tube_origin
                vx_count += len(voxel_request.voxel_indices)

            collection: VoxelCollection = accessor.access(requests)
            geom_collection: VoxelCollection = geom_accessor.access(requests) if geom_accessor is not None else None

            group_to_request = torch.cat([
                torch.nonzero(file_indices == f, as_tuple=True)[0]
                for f in unique_file_indices
            ])
            restore = torch.argsort(group_to_request)

            def _gt(channel: str, layer: str) -> "torch.Tensor":
                t = torch.tensor(collection.get_as_ndarray(channel, layer), device=xyz.device, requires_grad=False)
                return t[restore]

            return TrainingInputData(
                input=PositionalInput(
                    position=metadata.position,
                    direction=metadata.direction[restore],
                    origin=metadata.origin[restore],
                    spectrum=metadata.spectrum[restore],
                    beam_shape_parameters=metadata.beam_shape_parameters[restore] if metadata.beam_shape_parameters is not None else None,
                    beam_shape_type=metadata.beam_shape_type[restore] if metadata.beam_shape_type is not None else None,
                    geometry=(
                        torch.tensor(geom_collection.get_as_ndarray("geometry", "density"), device=xyz.device, requires_grad=False)[restore].unsqueeze(-1)
                        if geom_collection is not None else None
                    )
                ),
                ground_truth=RadiationField(
                    scatter_field=RadiationFieldChannel(
                        spectrum=_gt("scatter_field", "spectrum"),
                        flux=_gt("scatter_field", "flux").unsqueeze(-1),
                        error=_gt("scatter_field", "error").unsqueeze(-1),
                        vmf_lobes=_gt("scatter_field", self.VMF_LAYER) if self.has_vmf else None
                    ),
                    direct_beam=RadiationFieldChannel(
                        spectrum=_gt("direct_beam", "spectrum"),
                        flux=_gt("direct_beam", "flux").unsqueeze(-1),
                        error=_gt("direct_beam", "error").unsqueeze(-1),
                        vmf_lobes=_gt("direct_beam", self.VMF_LAYER) if self.has_vmf else None
                    )
                )
            )


class RadField3DDatasetWithGeometry(RadField3DDataset):
    """
    A 3D dataset class for RadField3D with additional geometric information.
    If an .rf file contains a channel named "geometry", its "density" layer will be loaded as a tensor of shape (1, D, W, H).
    """

    def __init__(self, file_paths: list[str] = None, zip_file: str = None, data_processings: list[DataProcessing] = None, create_binary_geometry_mask: bool = False, normalize_geometry: bool = False):
        """
        Initialize the dataset with the given parameters.
        Args:
            file_paths: A list of file paths to the .rf files. Those shall be relative, if loading from a zip file.
            zip_file: A zip file containing the .rf files.
            data_processings: A list of data processing functions to apply to the dataset.
            create_binary_geometry_mask: Whether to create a binary mask for the geometry.
            normalize_geometry: Whether to normalize the geometry tensor by using z-score normalization.
        """
        super().__init__(file_paths, zip_file, data_processings)
        self.create_binary_geometry_mask = create_binary_geometry_mask
        self.should_normalize_geometry = normalize_geometry

    @staticmethod
    def normalize_geometry(geometry_tensor: torch.Tensor) -> torch.Tensor:
        return (geometry_tensor - geometry_tensor.mean()) / (geometry_tensor.std() + 1e-6)

    def _maybe_add_geometry(self, input: DirectionalInput, idx: int) -> DirectionalInput:
        if not self.has_geometry:
            return input._replace(geometry=None)
        arrays = self._access_field_arrays(idx, ["geometry"], ["density"])
        geometry_tensor = torch.from_numpy(arrays["geometry"]["density"]).to(torch.float32)
        if self.create_binary_geometry_mask:
            geometry_tensor = (geometry_tensor > 0.0).to(torch.float32)
        if self.should_normalize_geometry:
            geometry_tensor = RadField3DDatasetWithGeometry.normalize_geometry(geometry_tensor)
        return input._replace(geometry=geometry_tensor)
