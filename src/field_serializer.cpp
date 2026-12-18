#if defined(_WIN32) || defined(_WIN64)
#pragma comment(lib, "Dbghelp.lib")  // Windows-only dependent library; guarded so non-MSVC linkers don't choke
#endif
#include "radfiled3d/storage/field_serializer.hpp"
#include "radfiled3d/voxel_buffer.hpp"
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <string.h>
#include <radfiled3d/helpers/typing.hpp>
#include <radfiled3d/radiation_field.hpp>


using namespace radfiled3d;
using namespace radfiled3d::storage;
using namespace radfiled3d::storage::filed_types;

void storage::v1::BinaryFieldBlockHandler::serializeField(std::shared_ptr<IRadiationField> field, std::ostream& buffer) const
{
	filed_types::v1::RadiationFieldHeader desc;

	const std::string field_type = field->get_typename();
	std::strncpy(desc.field_type, field_type.c_str(), std::min<size_t>(64, field_type.length()));
	buffer.write((const char*)&desc, sizeof(filed_types::v1::RadiationFieldHeader));

	if (field_type == "CartesianRadiationField") {
		auto field_cartesian = std::dynamic_pointer_cast<CartesianRadiationField>(field);
		filed_types::v1::CartesianHeader ch;
		ch.voxel_counts = field_cartesian->get_voxel_counts();
		ch.voxel_dimensions = field_cartesian->get_voxel_dimensions();
		buffer.write((const char*)&ch, sizeof(filed_types::v1::CartesianHeader));
	}
	else if (field_type == "PolarRadiationField") {
		auto field_polar = std::dynamic_pointer_cast<PolarRadiationField>(field);
		filed_types::v1::PolarHeader ph;
		ph.segments_counts = field_polar->get_segments_count();
		buffer.write((const char*)&ph, sizeof(filed_types::v1::PolarHeader));
	}
	else {
		std::string msg = "Field type " + field_type + " is not supported!";
		throw RadiationFieldStoreException(msg.c_str());
	}

	auto channels = field->get_channels();
	for (auto& channel : channels) {
		filed_types::v1::ChannelHeader ch;
		std::strncpy(ch.name, channel.first.c_str(), std::min<size_t>(64, channel.first.length()));
		auto serialized_field = this->serializeChannel(channel.second);
		const std::string serialized_str = serialized_field->str();
		ch.channel_bytes = serialized_str.length();
		buffer.write((const char*)&ch, sizeof(filed_types::v1::ChannelHeader));
		buffer.write(serialized_str.c_str(), ch.channel_bytes);
	}
}

std::unique_ptr<std::ostringstream> storage::v1::BinaryFieldBlockHandler::serializeChannel(std::shared_ptr<VoxelBuffer> voxel_buffer) const
{
	auto layers = voxel_buffer->get_layers();

	std::unique_ptr<std::ostringstream> oss = std::make_unique<std::ostringstream>();
	for (auto& layer_name : layers) {
		filed_types::v1::VoxelGridLayerHeader layer_desc;
		const IVoxel& voxel = voxel_buffer->get_voxel_flat(layer_name, 0);
		layer_desc.bytes_per_element = voxel.get_bytes();
		std::strncpy(layer_desc.dtype, voxel.get_type().c_str(), std::min<size_t>(32, voxel.get_type().length()));
		std::strncpy(layer_desc.name, layer_name.c_str(), std::min<size_t>(64, layer_name.length()));
		const std::string layer_unit = voxel_buffer->get_layer_unit(layer_name);
		std::strncpy(layer_desc.unit, layer_unit.c_str(), std::min<size_t>(32, layer_unit.length()));
		layer_desc.statistical_error = voxel_buffer->get_statistical_error(layer_name);
		if (voxel.get_header().header_bytes > 0)
			layer_desc.header_block_size = voxel.get_header().header_bytes;
		oss->write((const char*)&layer_desc, sizeof(filed_types::v1::VoxelGridLayerHeader));
		if (layer_desc.header_block_size > 0) {
			const char* header_data = (char*)voxel.get_header().header;
			oss->write(header_data, layer_desc.header_block_size);
		}
		const char* data_buffer = voxel_buffer->get_layer<char>(layer_name);
		oss->write(data_buffer, voxel_buffer->get_voxel_count() * layer_desc.bytes_per_element);
	}
	return oss;
}

VoxelLayer* storage::v1::BinaryFieldBlockHandler::deserializeLayer(char* data, size_t size) const
{
	if (size < sizeof(filed_types::v1::VoxelGridLayerHeader))
		throw std::runtime_error("Data is too small to contain a valid layer header");

	size_t mem_pos = 0;
	filed_types::v1::VoxelGridLayerHeader layer_desc = *(filed_types::v1::VoxelGridLayerHeader*)(data);
	mem_pos += sizeof(filed_types::v1::VoxelGridLayerHeader);
	void* header_data = nullptr;

	if (layer_desc.header_block_size > 0) {
		header_data = (void*)(data + mem_pos);
		mem_pos += layer_desc.header_block_size;
	}

	if (mem_pos >= size)
		throw std::runtime_error("Data is too small to contain a valid layer data");

	size_t remaining_bytes = size - mem_pos;
	size_t voxel_count = remaining_bytes / layer_desc.bytes_per_element;

	typing::DType dtype = typing::Helper::get_dtype(std::string(layer_desc.dtype));
	VoxelLayer* layer = nullptr;
	HistogramVoxel<float> hist_template;
	AngularResolvedVoxel<float> sph_template;
	VMFMixtureVoxel<float> vmf_template;

	switch (dtype)
	{
	case typing::DType::Float:
		layer = VoxelLayer::ConstructFromBufferRaw<float>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true);
		break;
	case typing::DType::Float16:
#if RADFILED3D_HAS_FLOAT16
		layer = VoxelLayer::ConstructFromBufferRaw<radfiled3d::typing::float16>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true);
		break;
#else
		throw std::runtime_error("RadFiled3D was built without float16 support (needs GCC >= 12 or a modern Clang).");
#endif
	case typing::DType::Double:
#if RADFILED3D_HAS_64BIT
		layer = VoxelLayer::ConstructFromBufferRaw<double>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true);
#else
		throw std::runtime_error("Can't load 64-bit file in 32-bit system!");
#endif
		break;
	case typing::DType::Int:
		layer = VoxelLayer::ConstructFromBufferRaw<int>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true);
		break;
	case typing::DType::Char:
		layer = VoxelLayer::ConstructFromBufferRaw<int8_t>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true);
		break;
	case typing::DType::Byte:
		layer = VoxelLayer::ConstructFromBufferRaw<uint8_t>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true);
		break;
	case typing::DType::Vec2:
		layer = VoxelLayer::ConstructFromBufferRaw<glm::vec2>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true);
		break;
	case typing::DType::Vec3:
		layer = VoxelLayer::ConstructFromBufferRaw<glm::vec3>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true);
		break;
	case typing::DType::Vec4:
		layer = VoxelLayer::ConstructFromBufferRaw<glm::vec4>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true);
		break;
	case typing::DType::Hist:
		if (header_data != nullptr)
			hist_template.init_from_header(header_data);
		layer = VoxelLayer::ConstructFromBufferRaw<float, HistogramVoxel<float>>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true, hist_template);
		break;
	case typing::DType::AngularResolved:
		if (header_data != nullptr)
			sph_template.init_from_header(header_data);
		layer = VoxelLayer::ConstructFromBufferRaw<float, AngularResolvedVoxel<float>>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true, sph_template);
		break;
	case typing::DType::VMFMixture:
		if (header_data != nullptr)
			vmf_template.init_from_header(header_data);
		layer = VoxelLayer::ConstructFromBufferRaw<float, VMFMixtureVoxel<float>>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true, vmf_template);
		break;
	case typing::DType::UInt64:
#if RADFILED3D_HAS_64BIT
		layer = VoxelLayer::ConstructFromBufferRaw<uint64_t>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true);
#else
		throw std::runtime_error("Can't load 64-bit file in 32-bit system!");
#endif
		break;
	case typing::DType::Int64:
#if RADFILED3D_HAS_64BIT
		layer = VoxelLayer::ConstructFromBufferRaw<int64_t>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true);
#else
		throw std::runtime_error("Can't load 64-bit file in 32-bit system!");
#endif
		break;
	case typing::DType::UInt32:
		layer = VoxelLayer::ConstructFromBufferRaw<uint32_t>(std::string(layer_desc.unit), voxel_count, layer_desc.statistical_error, data + mem_pos, true);
		break;
	default:
		throw std::runtime_error("Failed to find data-type for layer! Data-type was: " + std::string(layer_desc.dtype));
	}
	return layer;
}

VoxelLayer* storage::v1::BinaryFieldBlockHandler::constructOwnedLayer(const filed_types::v1::VoxelGridLayerHeader& layer_desc, size_t voxel_count, char* owned_data, const void* header_data)
{
	const typing::DType dtype = typing::Helper::get_dtype(std::string(layer_desc.dtype));
	const std::string unit(layer_desc.unit);
	const float stat_err = layer_desc.statistical_error;

	HistogramVoxel<float> hist_template;
	AngularResolvedVoxel<float> sph_template;
	VMFMixtureVoxel<float> vmf_template;
	switch (dtype) {
	case typing::DType::Float:
		return VoxelLayer::ConstructWithOwnedDataBuffer<float>(unit, voxel_count, stat_err, (float*)owned_data);
	case typing::DType::Float16:
#if RADFILED3D_HAS_FLOAT16
		return VoxelLayer::ConstructWithOwnedDataBuffer<radfiled3d::typing::float16>(unit, voxel_count, stat_err, (radfiled3d::typing::float16*)owned_data);
#else
		delete[] owned_data;
		throw std::runtime_error("RadFiled3D was built without float16 support (needs GCC >= 12 or a modern Clang).");
#endif
	case typing::DType::Double:
#if RADFILED3D_HAS_64BIT
		return VoxelLayer::ConstructWithOwnedDataBuffer<double>(unit, voxel_count, stat_err, (double*)owned_data);
#else
		delete[] owned_data; throw std::runtime_error("Can't load 64-bit file in 32-bit system!");
#endif
	case typing::DType::Int:
		return VoxelLayer::ConstructWithOwnedDataBuffer<int>(unit, voxel_count, stat_err, (int*)owned_data);
	case typing::DType::Char:
		return VoxelLayer::ConstructWithOwnedDataBuffer<int8_t>(unit, voxel_count, stat_err, (int8_t*)owned_data);
	case typing::DType::Byte:
		return VoxelLayer::ConstructWithOwnedDataBuffer<uint8_t>(unit, voxel_count, stat_err, (uint8_t*)owned_data);
	case typing::DType::Vec2:
		return VoxelLayer::ConstructWithOwnedDataBuffer<glm::vec2>(unit, voxel_count, stat_err, (glm::vec2*)owned_data);
	case typing::DType::Vec3:
		return VoxelLayer::ConstructWithOwnedDataBuffer<glm::vec3>(unit, voxel_count, stat_err, (glm::vec3*)owned_data);
	case typing::DType::Vec4:
		return VoxelLayer::ConstructWithOwnedDataBuffer<glm::vec4>(unit, voxel_count, stat_err, (glm::vec4*)owned_data);
	case typing::DType::Hist:
		if (header_data != nullptr) hist_template.init_from_header(header_data);
		return VoxelLayer::ConstructWithOwnedDataBuffer<float, HistogramVoxel<float>>(unit, voxel_count, stat_err, (float*)owned_data, hist_template);
	case typing::DType::AngularResolved:
		if (header_data != nullptr) sph_template.init_from_header(header_data);
		return VoxelLayer::ConstructWithOwnedDataBuffer<float, AngularResolvedVoxel<float>>(unit, voxel_count, stat_err, (float*)owned_data, sph_template);
	case typing::DType::VMFMixture:
		if (header_data != nullptr) vmf_template.init_from_header(header_data);
		return VoxelLayer::ConstructWithOwnedDataBuffer<float, VMFMixtureVoxel<float>>(unit, voxel_count, stat_err, (float*)owned_data, vmf_template);
	case typing::DType::UInt64:
#if RADFILED3D_HAS_64BIT
		return VoxelLayer::ConstructWithOwnedDataBuffer<uint64_t>(unit, voxel_count, stat_err, (uint64_t*)owned_data);
#else
		delete[] owned_data; throw std::runtime_error("Can't load 64-bit file in 32-bit system!");
#endif
	case typing::DType::Int64:
#if RADFILED3D_HAS_64BIT
		return VoxelLayer::ConstructWithOwnedDataBuffer<int64_t>(unit, voxel_count, stat_err, (int64_t*)owned_data);
#else
		delete[] owned_data; throw std::runtime_error("Can't load 64-bit file in 32-bit system!");
#endif
	case typing::DType::UInt32:
		return VoxelLayer::ConstructWithOwnedDataBuffer<uint32_t>(unit, voxel_count, stat_err, (uint32_t*)owned_data);
	default:
		delete[] owned_data;
		throw std::runtime_error("Failed to find data-type for layer! Data-type was: " + std::string(layer_desc.dtype));
	}
}

VoxelLayer* storage::v1::BinaryFieldBlockHandler::deserializeLayerFromStream(std::istream& buffer, size_t size) const
{
	if (size < sizeof(filed_types::v1::VoxelGridLayerHeader))
		throw std::runtime_error("Data is too small to contain a valid layer header");

	filed_types::v1::VoxelGridLayerHeader layer_desc;
	buffer.read((char*)&layer_desc, sizeof(filed_types::v1::VoxelGridLayerHeader));
	if (!buffer.good() || layer_desc.bytes_per_element == 0)
		throw std::runtime_error("Failed to read a valid layer header from the stream");
	size_t consumed = sizeof(filed_types::v1::VoxelGridLayerHeader);

	std::vector<char> header_data;
	if (layer_desc.header_block_size > 0) {
		header_data.resize(layer_desc.header_block_size);
		buffer.read(header_data.data(), layer_desc.header_block_size);
		consumed += layer_desc.header_block_size;
	}

	if (consumed >= size)
		throw std::runtime_error("Data is too small to contain a valid layer data");

	const size_t data_bytes = size - consumed;
	const size_t voxel_count = data_bytes / layer_desc.bytes_per_element;

	char* data = new char[data_bytes];
	buffer.read(data, data_bytes);

	return constructOwnedLayer(layer_desc, voxel_count, data, header_data.empty() ? nullptr : header_data.data());
}

std::shared_ptr<VoxelBuffer> storage::v1::BinaryFieldBlockHandler::deserializeChannel(std::shared_ptr<VoxelBuffer> destination, char* data, size_t size) const
{
	const size_t voxel_count = destination->get_voxel_count();
	size_t mem_pos = 0;
	while (mem_pos < size) {
		const filed_types::v1::VoxelGridLayerHeader& layer_desc = *(filed_types::v1::VoxelGridLayerHeader*)(data + mem_pos);
		mem_pos += sizeof(filed_types::v1::VoxelGridLayerHeader);
		const void* header_data = nullptr;

		if (layer_desc.header_block_size > 0) {
			header_data = (const void*)(data + mem_pos);
			mem_pos += layer_desc.header_block_size;
		}

		const size_t data_bytes = voxel_count * layer_desc.bytes_per_element;
		char* owned = new char[data_bytes];
		memcpy(owned, data + mem_pos, data_bytes);
		mem_pos += data_bytes;

		VoxelLayer* layer = constructOwnedLayer(layer_desc, voxel_count, owned, header_data);
		destination->emplace_layer(std::string(layer_desc.name), layer);
	}

	return destination;
}

void storage::v1::BinaryFieldBlockHandler::deserializeChannelFromStream(std::shared_ptr<VoxelBuffer> destination, std::istream& buffer, size_t channel_bytes) const
{
	const size_t voxel_count = destination->get_voxel_count();
	size_t consumed = 0;
	while (consumed + sizeof(filed_types::v1::VoxelGridLayerHeader) <= channel_bytes) {
		filed_types::v1::VoxelGridLayerHeader layer_desc;
		buffer.read((char*)&layer_desc, sizeof(filed_types::v1::VoxelGridLayerHeader));
		consumed += sizeof(filed_types::v1::VoxelGridLayerHeader);

		std::vector<char> header_data;
		if (layer_desc.header_block_size > 0) {
			header_data.resize(layer_desc.header_block_size);
			buffer.read(header_data.data(), layer_desc.header_block_size);
			consumed += layer_desc.header_block_size;
		}

		const size_t data_bytes = voxel_count * layer_desc.bytes_per_element;
		char* owned = new char[data_bytes];
		buffer.read(owned, data_bytes);
		consumed += data_bytes;

		VoxelLayer* layer = constructOwnedLayer(layer_desc, voxel_count, owned, header_data.empty() ? nullptr : header_data.data());
		destination->emplace_layer(std::string(layer_desc.name), layer);
	}
}

void storage::v1::BinaryFieldBlockHandler::add_hist_layer(std::shared_ptr<VoxelBuffer> field, const std::string& layer, size_t bytes_per_element, float max_energy_eV, const std::string& unit, void* header_data)
{
	HistogramVoxel<float> hist;
	if (header_data != nullptr)
		hist.init_from_header(header_data);
	field->add_custom_layer<HistogramVoxel<float>, float>(layer, hist, 0.f, unit);
}

void storage::v1::BinaryFieldBlockHandler::add_spherical_layer(std::shared_ptr<VoxelBuffer> field, const std::string& layer, size_t bytes_per_element, const std::string& unit, void* header_data)
{
	AngularResolvedVoxel<float> sph;
	if (header_data != nullptr)
		sph.init_from_header(header_data);
	field->add_custom_layer<AngularResolvedVoxel<float>, float>(layer, sph, 0.f, unit);
}

void storage::v1::BinaryFieldBlockHandler::add_vmf_layer(std::shared_ptr<VoxelBuffer> field, const std::string& layer, size_t bytes_per_element, const std::string& unit, void* header_data)
{
	VMFMixtureVoxel<float> vmf;
	if (header_data != nullptr)
		vmf.init_from_header(header_data);
	field->add_custom_layer<VMFMixtureVoxel<float>, float>(layer, vmf, 0.f, unit);
}

std::shared_ptr<IRadiationField> radfiled3d::storage::v1::BinaryFieldBlockHandler::deserializeField(std::istream& buffer) const
{
	filed_types::v1::RadiationFieldHeader desc;

	buffer.read((char*)&desc, sizeof(filed_types::v1::RadiationFieldHeader));

	std::shared_ptr<IRadiationField> field;
	if (strcmp(desc.field_type, "CartesianRadiationField") == 0) {
		filed_types::v1::CartesianHeader ch;
		buffer.read((char*)&ch, sizeof(filed_types::v1::CartesianHeader));
		field = std::make_shared<CartesianRadiationField>(glm::vec3(ch.voxel_counts) * ch.voxel_dimensions, ch.voxel_dimensions);
	}
	else if (strcmp(desc.field_type, "PolarRadiationField") == 0) {
		filed_types::v1::PolarHeader ph;
		buffer.read((char*)&ph, sizeof(filed_types::v1::PolarHeader));
		field = std::make_shared<PolarRadiationField>(ph.segments_counts);
	}
	else {
		std::string msg = "Field type " + std::string(desc.field_type) + " is not supported!";
		throw RadiationFieldStoreException(msg.c_str());
	}

	while (!buffer.eof()) {
		filed_types::v1::ChannelHeader ch;
		buffer.read((char*)&ch, sizeof(filed_types::v1::ChannelHeader));

		if (buffer.eof())
			break;

		BinaryFieldBlockHandler::deserializeChannelFromStream(field->add_channel(std::string(ch.name)), buffer, ch.channel_bytes);
	}

	return field;
}

radfiled3d::FieldType radfiled3d::storage::v1::BinaryFieldBlockHandler::getFieldType(std::istream& buffer) const
{
	filed_types::v1::RadiationFieldHeader desc;
	buffer.read((char*)&desc, sizeof(filed_types::v1::RadiationFieldHeader));

	if (strcmp(desc.field_type, "CartesianRadiationField") == 0) {
		return FieldType::Cartesian;
	}
	else if (strcmp(desc.field_type, "PolarRadiationField") == 0) {
		return FieldType::Polar;
	}
	else {
		std::string msg = "Field type " + std::string(desc.field_type) + " is not supported!";
		throw RadiationFieldStoreException(msg.c_str());
	}
}