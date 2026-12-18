#include "radfiled3d/storage/field_accessor.hpp"
#include "radfiled3d/radiation_field.hpp"
#include "radfiled3d/voxel.hpp"
#include "radfiled3d/voxel_grid.hpp"
#include "radfiled3d/polar_segments.hpp"
#include "radfiled3d/storage/field_serializer.hpp"
#include "radfiled3d/storage/metadata_accessor.hpp"
#include "radfiled3d/storage/radiation_field_store.hpp"
#include <istream>
#include <fstream>
#include <cstring>
#include <memory>
#include "radfiled3d/storage/registry.hpp"


using namespace radfiled3d;
using namespace radfiled3d::storage;
using namespace radfiled3d::storage::filed_types;


std::vector<char> radfiled3d::storage::v1::FileParser::SerializeChannelsLayersOffsets(const std::map<std::string, accessor_types::ChannelStructure>& channels_layers_offsets)
{
	std::vector<char> channel_layer_offsets_data;

	for (auto& channel : channels_layers_offsets) {
		channel_layer_offsets_data.insert(channel_layer_offsets_data.end(), channel.first.begin(), channel.first.end());
		channel_layer_offsets_data.push_back('\0');
		channel_layer_offsets_data.insert(channel_layer_offsets_data.end(), (char*)&channel.second.channel_block.offset, (char*)&channel.second.channel_block.offset + sizeof(size_t));
		channel_layer_offsets_data.insert(channel_layer_offsets_data.end(), (char*)&channel.second.channel_block.size, (char*)&channel.second.channel_block.size + sizeof(size_t));

		size_t layer_count = channel.second.layers.size();
		channel_layer_offsets_data.insert(channel_layer_offsets_data.end(), (char*)&layer_count, (char*)&layer_count + sizeof(size_t));

		for (auto& layer : channel.second.layers) {
			size_t voxel_header_data_size = layer.second.get_voxel_header_data_size();
			channel_layer_offsets_data.insert(channel_layer_offsets_data.end(), layer.first.begin(), layer.first.end());
			channel_layer_offsets_data.push_back('\0');
			channel_layer_offsets_data.insert(channel_layer_offsets_data.end(), (char*)&layer.second.offset, (char*)&layer.second.offset + sizeof(size_t));
			channel_layer_offsets_data.insert(channel_layer_offsets_data.end(), (char*)&layer.second.size, (char*)&layer.second.size + sizeof(size_t));
			channel_layer_offsets_data.insert(channel_layer_offsets_data.end(), (char*)&layer.second.dtype, (char*)&layer.second.dtype + sizeof(typing::DType));
			channel_layer_offsets_data.insert(channel_layer_offsets_data.end(), (char*)&layer.second.elements_per_voxel, (char*)&layer.second.elements_per_voxel + sizeof(size_t));
			channel_layer_offsets_data.insert(channel_layer_offsets_data.end(), (char*)&voxel_header_data_size, (char*)&voxel_header_data_size + sizeof(size_t));
			if (voxel_header_data_size > 0)
				channel_layer_offsets_data.insert(channel_layer_offsets_data.end(), (char*)layer.second.get_voxel_header_data(), (char*)layer.second.get_voxel_header_data() + voxel_header_data_size);
		}
	}
	return channel_layer_offsets_data;
}

std::map<std::string, accessor_types::ChannelStructure> radfiled3d::storage::v1::FileParser::DeserializeChannelsLayersOffsets(const std::vector<char>& data) {
	std::map<std::string, accessor_types::ChannelStructure> channels_layers_offsets = std::map<std::string, accessor_types::ChannelStructure>();
	size_t offset = 0;
	// The channel/layer records are variable-length (a name string precedes each size_t), so the size_t
	// fields land at arbitrary byte offsets. Read them through memcpy instead of *(size_t*)ptr, which is
	// a misaligned load (undefined behaviour, flagged by UBSan).
	const auto read_size_t = [&data](size_t at) -> size_t {
		size_t value;
		std::memcpy(&value, data.data() + at, sizeof(value));
		return value;
	};
	const size_t min_bytes_per_channel = sizeof(size_t) * 3 + sizeof(char);
	const size_t min_remaining_size = (data.size() >= min_bytes_per_channel) ? data.size() - min_bytes_per_channel : 0;
	while (offset < min_remaining_size) {
		std::string channel_name = std::string(data.data() + offset);
		if (offset + channel_name.size() + 1 + sizeof(size_t) * 3 > min_remaining_size)
			break;
		offset += channel_name.size() + 1;
		size_t channel_offset = read_size_t(offset);
		offset += sizeof(size_t);
		size_t channel_size = read_size_t(offset);
		offset += sizeof(size_t);
		size_t layer_count = read_size_t(offset);
		offset += sizeof(size_t);

		std::map<std::string, accessor_types::TypedMemoryBlockDefinition> layers;
		while (offset < data.size() && layers.size() < layer_count) {
			std::string layer_name = std::string(data.data() + offset);
			offset += layer_name.size() + 1;
			size_t layer_offset = read_size_t(offset);
			offset += sizeof(size_t);
			size_t layer_size = read_size_t(offset);
			offset += sizeof(size_t);
			typing::DType dtype;
			std::memcpy(&dtype, data.data() + offset, sizeof(dtype));
			offset += sizeof(typing::DType);
			size_t elements_per_voxel = read_size_t(offset);
			offset += sizeof(size_t);
			size_t voxel_header_data_size = read_size_t(offset);
			offset += sizeof(size_t);

			accessor_types::TypedMemoryBlockDefinition layer_block(layer_offset, layer_size, dtype, elements_per_voxel);
			if (voxel_header_data_size > 0)
				layer_block.set_voxel_header_data((char*)(data.data() + offset), voxel_header_data_size);
			offset += voxel_header_data_size;
			layers[layer_name] = layer_block;
		}

		accessor_types::ChannelStructure channel_block(
			accessor_types::MemoryBlockDefinition(channel_offset, channel_size),
			layers
		);
		channels_layers_offsets[channel_name] = channel_block;
	}
	return channels_layers_offsets;
}

std::vector<char> radfiled3d::storage::v1::CartesianFieldAccessor::SerializationData::serialize_additional_data() const {
	return FileParser::SerializeChannelsLayersOffsets(this->channels_layers_offsets);
}

void radfiled3d::storage::v1::CartesianFieldAccessor::SerializationData::deserialize_additional_data(const std::vector<char>& data) {
	this->channels_layers_offsets = FileParser::DeserializeChannelsLayersOffsets(data);
}

std::vector<char> radfiled3d::storage::FieldAccessor::Serialize(const FieldAccessor* accessor)
{
	std::unique_ptr<FieldAccessor::SerializationData> sdata(accessor->generateSerializationBuffer());
	std::vector<char> additional_data = sdata->serialize_additional_data();
	std::vector<char> out;

	auto append = [&out](const void* src, size_t n) {
		const char* p = static_cast<const char*>(src);
		out.insert(out.end(), p, p + n);
	};

	append(&sdata->store_version, sizeof(StoreVersion));
	append(&sdata->field_type, sizeof(FieldType));
	append(&sdata->metadata_fileheader_size, sizeof(size_t));
	append(&sdata->voxel_count, sizeof(size_t));

	if (sdata->field_type == FieldType::Cartesian) {
		auto* cdata = static_cast<radfiled3d::storage::CartesianFieldAccessor::SerializationData*>(sdata.get());
		append(&cdata->field_dimensions, sizeof(glm::vec3));
		append(&cdata->voxel_dimensions, sizeof(glm::vec3));
	}
	else if (sdata->field_type == FieldType::Polar) {
		auto* pdata = static_cast<radfiled3d::storage::PolarFieldAccessor::SerializationData*>(sdata.get());
		append(&pdata->segments_counts, sizeof(glm::uvec2));
	}
	else {
		throw std::runtime_error("Unsupported field type");
	}

	out.insert(out.end(), additional_data.begin(), additional_data.end());
	return out;
}

std::shared_ptr<FieldAccessor> radfiled3d::storage::FieldAccessor::Deserialize(const std::vector<char>& buffer)
{
	size_t offset = 0;
	auto read = [&buffer, &offset](void* dst, size_t n) {
		if (offset + n > buffer.size())
			throw std::runtime_error("Corrupt FieldAccessor serialization buffer");
		memcpy(dst, buffer.data() + offset, n);
		offset += n;
	};

	StoreVersion store_version;
	FieldType field_type;
	size_t metadata_fileheader_size;
	size_t voxel_count;
	read(&store_version, sizeof(StoreVersion));
	read(&field_type, sizeof(FieldType));
	read(&metadata_fileheader_size, sizeof(size_t));
	read(&voxel_count, sizeof(size_t));

	if (store_version != StoreVersion::V1)
		throw std::runtime_error("Unsupported store version");

	if (field_type == FieldType::Cartesian) {
		v1::CartesianFieldAccessor::SerializationData sdata;
		sdata.store_version = store_version;
		sdata.field_type = field_type;
		sdata.metadata_fileheader_size = metadata_fileheader_size;
		sdata.voxel_count = voxel_count;
		read(&sdata.field_dimensions, sizeof(glm::vec3));
		read(&sdata.voxel_dimensions, sizeof(glm::vec3));
		std::vector<char> additional_data(buffer.begin() + offset, buffer.end());
		sdata.deserialize_additional_data(additional_data);
		return std::static_pointer_cast<FieldAccessor>(std::make_shared<v1::CartesianFieldAccessor>(sdata));
	}
	else if (field_type == FieldType::Polar) {
		v1::PolarFieldAccessor::SerializationData sdata;
		sdata.store_version = store_version;
		sdata.field_type = field_type;
		sdata.metadata_fileheader_size = metadata_fileheader_size;
		sdata.voxel_count = voxel_count;
		read(&sdata.segments_counts, sizeof(glm::uvec2));
		std::vector<char> additional_data(buffer.begin() + offset, buffer.end());
		sdata.deserialize_additional_data(additional_data);
		return std::static_pointer_cast<FieldAccessor>(std::make_shared<v1::PolarFieldAccessor>(sdata));
	}

	throw std::runtime_error("Unsupported field type");
}


StoreVersion radfiled3d::storage::FieldAccessor::getStoreVersion(std::istream& buffer)
{
	const std::string version_str = radfiled3d::storage::read_file_version_header(buffer);

	radfiled3d::storage::FieldStore::ensure_registered_stores();
	return radfiled3d::storage::Registry::get_highest_supported_version_by(version_str);
}

void radfiled3d::storage::FieldAccessor::verifyBuffer(std::istream& buffer) const
{
	/*buffer.seekg(this->metadata_fieldheader_verification_position.first, std::ios::beg);
	char verifyByte = 0;
	buffer.read(&verifyByte, 1);
	if (verifyByte != this->metadata_fieldheader_verification_position.second)
		throw RadiationFieldStoreException("Field header verification failed");
	*/

	buffer.seekg(this->metadata_fileheader_size, std::ios::beg);
}

radfiled3d::storage::FieldAccessor::FieldAccessor(FieldType field_type)
	: field_type(field_type), metadata_fileheader_size(0), store_version(StoreVersion::V1), voxel_count(0)
{
}

void radfiled3d::storage::v1::FileParser::initialize(std::istream& buffer)
{
	if (this->voxel_count == 0) {
		throw RadiationFieldStoreException("Invalid voxel count");
	}

	this->channels_layers_offsets.clear();
	buffer.seekg(this->getFieldDataOffsetFor(buffer), std::ios::beg);

	this->serializer = std::make_unique<BinaryFieldBlockHandler>();

	size_t channel_pos = 0;
	const size_t start_pos = buffer.tellg();
	buffer.seekg(0, std::ios::end);
	const size_t max_bytes = buffer.tellg();
	buffer.seekg(start_pos);
	while (!buffer.eof() && channel_pos < max_bytes) {
		filed_types::v1::ChannelHeader channel_header;
		buffer.read((char*)&channel_header, sizeof(filed_types::v1::ChannelHeader));

		if (std::string(channel_header.name).empty()) {
			channel_pos += sizeof(filed_types::v1::ChannelHeader);
			buffer.seekg(this->getFieldDataOffsetFor(buffer) + channel_pos, std::ios::beg);
			continue;
		}

		accessor_types::MemoryBlockDefinition channel_block(channel_pos, channel_header.channel_bytes);
		std::map<std::string, accessor_types::TypedMemoryBlockDefinition> layers_blocks;

		size_t layer_pos = 0;
		while (layer_pos + sizeof(filed_types::v1::VoxelGridLayerHeader) < channel_header.channel_bytes) {
			filed_types::v1::VoxelGridLayerHeader layer_header;
			buffer.seekg(this->getFieldDataOffsetFor(buffer) + sizeof(filed_types::v1::ChannelHeader) + layer_pos + channel_pos, std::ios::beg);
			buffer.read((char*)&layer_header, sizeof(filed_types::v1::VoxelGridLayerHeader));

			const size_t layer_size = sizeof(filed_types::v1::VoxelGridLayerHeader) + this->voxel_count * layer_header.bytes_per_element + layer_header.header_block_size;
			typing::DType dtype = typing::Helper::get_dtype(std::string(layer_header.dtype));
			size_t elements_per_voxel = layer_header.bytes_per_element / typing::Helper::get_bytes_of_dtype(dtype);
			layers_blocks[layer_header.name] = accessor_types::TypedMemoryBlockDefinition(layer_pos, layer_size, dtype, elements_per_voxel);

			if (layer_header.header_block_size > 0) {
				std::vector<char> header_data(layer_header.header_block_size);
				buffer.read(header_data.data(), layer_header.header_block_size);
				layers_blocks[layer_header.name].set_voxel_header_data(header_data.data(), layer_header.header_block_size);
			}

			layer_pos += layer_size;
		}
		this->channels_layers_offsets[channel_header.name] = accessor_types::ChannelStructure(channel_block, layers_blocks);
		channel_pos += channel_header.channel_bytes + sizeof(filed_types::v1::ChannelHeader);
		buffer.seekg(this->getFieldDataOffsetFor(buffer) + channel_pos, std::ios::beg);
	}
	// The loop terminates by reading at EOF, which sets failbit alongside eofbit. seekg cannot
	// recover a failed stream, so any later access* call reusing this stream would silently read
	// nothing into a default-initialized header (bytes_per_element = 0 -> division crash).
	buffer.clear();
}

IVoxel* radfiled3d::storage::v1::FileParser::createVoxelFromBuffer(char* data_buffer, typing::DType dtype, const char* voxel_header_data) const
{
	IVoxel* voxel = nullptr;
	switch (dtype) {
	case typing::DType::Float:
		voxel = new OwningScalarVoxel<float>((float*)data_buffer);
		break;
	case typing::DType::Float16:
#if RADFILED3D_HAS_FLOAT16
		voxel = new OwningScalarVoxel<radfiled3d::typing::float16>((radfiled3d::typing::float16*)data_buffer);
		break;
#else
		throw RadiationFieldStoreException("RadFiled3D was built without float16 support (needs GCC >= 12 or a modern Clang).");
#endif
	case typing::DType::Double:
#if RADFILED3D_HAS_64BIT
		voxel = new OwningScalarVoxel<double>((double*)data_buffer);
#else
		throw RadiationFieldStoreException("Can't load 64-bit file in 32-bit system!");
#endif
		break;
	case typing::DType::Int:
		voxel = new OwningScalarVoxel<int>((int*)data_buffer);
		break;
	case typing::DType::UInt32:
		voxel = new OwningScalarVoxel<uint32_t>((uint32_t*)data_buffer);
		break;
	case typing::DType::UInt64:
#if RADFILED3D_HAS_64BIT
		voxel = new OwningScalarVoxel<uint64_t>((uint64_t*)data_buffer);
#else
		throw RadiationFieldStoreException("Can't load 64-bit file in 32-bit system!");
#endif
		break;
	case typing::DType::Int64:
#if RADFILED3D_HAS_64BIT
		voxel = new OwningScalarVoxel<int64_t>((int64_t*)data_buffer);
#else
		throw RadiationFieldStoreException("Can't load 64-bit file in 32-bit system!");
#endif
		break;
	case typing::DType::Char:
		voxel = new OwningScalarVoxel<int8_t>((int8_t*)data_buffer);
		break;
	case typing::DType::Byte:
		voxel = new OwningScalarVoxel<uint8_t>((uint8_t*)data_buffer);
		break;
	case typing::DType::Vec2:
		voxel = new OwningScalarVoxel<glm::vec2>((glm::vec2*)data_buffer);
		break;
	case typing::DType::Vec3:
		voxel = new OwningScalarVoxel<glm::vec3>((glm::vec3*)data_buffer);
		break;
	case typing::DType::Vec4:
		voxel = new OwningScalarVoxel<glm::vec4>((glm::vec4*)data_buffer);
		break;
	case typing::DType::Hist:
		break;
	case typing::DType::AngularResolved:
		break;
	case typing::DType::VMFMixture:
		break;
	}

	if (voxel == nullptr && dtype == typing::DType::Hist) {
		OwningHistogramVoxel<float>* vx = new OwningHistogramVoxel<float>();
		if (voxel_header_data != nullptr) {
			vx->init_from_header(voxel_header_data);
		}
		vx->set_data(data_buffer);
		voxel = vx;
	}

	if (voxel == nullptr && dtype == typing::DType::AngularResolved) {
		OwningAngularResolvedVoxel<float>* vx = new OwningAngularResolvedVoxel<float>();
		if (voxel_header_data != nullptr) {
			vx->init_from_header(voxel_header_data);
		}
		vx->set_data(data_buffer);
		voxel = vx;
	}

	if (voxel == nullptr && dtype == typing::DType::VMFMixture) {
		OwningVMFMixtureVoxel<float>* vx = new OwningVMFMixtureVoxel<float>();
		if (voxel_header_data != nullptr) {
			vx->init_from_header(voxel_header_data);
		}
		vx->set_data(data_buffer);
		voxel = vx;
	}

	if (voxel == nullptr)
		throw RadiationFieldStoreException("Unsupported data type");
	return voxel;
}

IVoxel* radfiled3d::storage::v1::FileParser::accessVoxelRawFlat(std::istream& buffer, const std::string& channel_name, const std::string& layer_name, size_t voxel_idx) const
{
	auto channel_block_itr = this->channels_layers_offsets.find(channel_name);
	if (channel_block_itr == this->channels_layers_offsets.end())
		throw RadiationFieldStoreException("Channel not found");

	auto layer_block_itr = channel_block_itr->second.layers.find(layer_name);
	if (layer_block_itr == channel_block_itr->second.layers.end())
		throw RadiationFieldStoreException("Layer not found");

	auto& channel_block = channel_block_itr->second.channel_block;
	auto& layer_block = layer_block_itr->second;

	const size_t element_size = typing::Helper::get_bytes_of_dtype(layer_block.dtype);

	if (voxel_idx >= this->voxel_count)
		throw RadiationFieldStoreException("Voxel index out of bounds");

	// Add layer_block.get_voxel_header_data_size() to read position as the creation of the voxel does not revist the header data
	buffer.seekg(this->getFieldDataOffsetFor(buffer) + channel_block.offset + layer_block.offset + layer_block.get_voxel_header_data_size() + sizeof(filed_types::v1::VoxelGridLayerHeader) + sizeof(filed_types::v1::ChannelHeader) + voxel_idx * layer_block.elements_per_voxel * element_size, std::ios::beg);
	std::vector<char> data_buffer(layer_block.elements_per_voxel * element_size);
	buffer.read(data_buffer.data(), data_buffer.size());

	IVoxel* voxel = this->createVoxelFromBuffer(data_buffer.data(), layer_block.dtype, (layer_block.get_voxel_header_data_size() > 0) ? layer_block.get_voxel_header_data() : nullptr);
	return voxel;
}

std::vector<IVoxel*> radfiled3d::storage::v1::FileParser::accessVoxelsRawFlat(std::istream& buffer, const std::string& channel_name, const std::string& layer_name, const std::vector<size_t>& voxel_indices) const
{
	auto voxels = std::vector<IVoxel*>(voxel_indices.size());

	auto channel_block_itr = this->channels_layers_offsets.find(channel_name);
	if (channel_block_itr == this->channels_layers_offsets.end())
		throw RadiationFieldStoreException("Channel not found");

	auto layer_block_itr = channel_block_itr->second.layers.find(layer_name);
	if (layer_block_itr == channel_block_itr->second.layers.end())
		throw RadiationFieldStoreException("Layer not found");

	auto& channel_block = channel_block_itr->second.channel_block;
	auto& layer_block = layer_block_itr->second;

	const size_t element_size = typing::Helper::get_bytes_of_dtype(layer_block.dtype);
	const size_t voxel_bytes = layer_block.elements_per_voxel * element_size;
	// Add layer_block.get_voxel_header_data_size() to read position as the creation of the voxel does not revist the header data
	const size_t base_offset = this->getFieldDataOffsetFor(buffer) + channel_block.offset + layer_block.offset + layer_block.get_voxel_header_data_size() + sizeof(filed_types::v1::VoxelGridLayerHeader) + sizeof(filed_types::v1::ChannelHeader);
	const char* voxel_header_data = (layer_block.get_voxel_header_data_size() > 0) ? layer_block.get_voxel_header_data() : nullptr;

	std::vector<char> data_buffer(voxel_bytes);
	size_t vx_parsed = 0;
	for (size_t voxel_idx : voxel_indices) {
		if (voxel_idx >= this->voxel_count)
			throw RadiationFieldStoreException("Voxel index out of bounds");

		buffer.seekg(base_offset + voxel_idx * voxel_bytes, std::ios::beg);
		buffer.read(data_buffer.data(), voxel_bytes);
		voxels[vx_parsed++] = this->createVoxelFromBuffer(data_buffer.data(), layer_block.dtype, voxel_header_data);
	}

	return voxels;
}

size_t radfiled3d::storage::FieldAccessor::getFieldDataOffsetFor(std::istream& buffer) const
{
	// Offsets inside the field data are relative; only the metadata block in front of it varies
	// in length between files of one dataset (optional dynamic metadata keys are written only
	// when set). Rebase on the size this stream actually has instead of the one the accessor
	// was constructed from.
	const size_t own_header = radfiled3d::storage::v1::MetadataAccessor().get_metadata_size(buffer)
		+ sizeof(storage::filed_types::VersionHeader);
	return this->getFieldDataOffset() - this->metadata_fileheader_size + own_header;
}

size_t radfiled3d::storage::v1::CartesianFieldAccessor::getFieldDataOffset() const
{
	return this->getMetadataFileheaderOffset() + sizeof(filed_types::v1::RadiationFieldHeader) + sizeof(filed_types::v1::CartesianHeader);
}

size_t radfiled3d::storage::v1::PolarFieldAccessor::getFieldDataOffset() const
{
	return this->getMetadataFileheaderOffset() + sizeof(filed_types::v1::RadiationFieldHeader) + sizeof(filed_types::v1::PolarHeader);
}

void radfiled3d::storage::v1::CartesianFieldAccessor::initialize(std::istream& buffer)
{
	this->metadata_fileheader_size = radfiled3d::storage::v1::MetadataAccessor().get_metadata_size(buffer) + sizeof(storage::filed_types::VersionHeader);

	buffer.seekg(this->getMetadataFileheaderOffset() + sizeof(filed_types::v1::RadiationFieldHeader), std::ios::beg);
	filed_types::v1::CartesianHeader ch;
	buffer.read((char*)&ch, sizeof(filed_types::v1::CartesianHeader));

	this->field_dimensions = glm::vec3(ch.voxel_counts) * ch.voxel_dimensions;
	this->voxel_dimensions = ch.voxel_dimensions;
	this->voxel_count = ch.voxel_counts.x * ch.voxel_counts.y * ch.voxel_counts.z;
	this->default_grid = std::make_unique<VoxelGrid>(this->field_dimensions, ch.voxel_dimensions);

	FileParser::initialize(buffer);
}

radfiled3d::storage::v1::CartesianFieldAccessor::CartesianFieldAccessor()
	: radfiled3d::storage::FieldAccessor(FieldType::Cartesian),
	  radfiled3d::storage::CartesianFieldAccessor(FieldType::Cartesian),
	  radfiled3d::storage::v1::FileParser(FieldType::Cartesian)
{
	this->field_dimensions = glm::vec3(0);
	this->voxel_dimensions = glm::vec3(0.f);
	this->store_version = StoreVersion::V1;
}

radfiled3d::storage::v1::CartesianFieldAccessor::CartesianFieldAccessor(const SerializationData& data)
	: radfiled3d::storage::FieldAccessor(FieldType::Cartesian),
	  radfiled3d::storage::CartesianFieldAccessor(FieldType::Cartesian),
	  radfiled3d::storage::v1::FileParser(FieldType::Cartesian)
{
	if (data.store_version != StoreVersion::V1)
		throw RadiationFieldStoreException("Invalid store version");

	this->metadata_fileheader_size = data.metadata_fileheader_size;
	this->voxel_count = data.voxel_count;

	this->field_dimensions = data.field_dimensions;
	this->voxel_dimensions = data.voxel_dimensions;
	this->store_version = StoreVersion::V1;
	this->channels_layers_offsets = data.channels_layers_offsets;
	this->default_grid = std::make_unique<VoxelGrid>(this->field_dimensions, this->voxel_dimensions);
	this->serializer = std::make_unique<BinaryFieldBlockHandler>();
}

std::shared_ptr<IRadiationField> radfiled3d::storage::v1::CartesianFieldAccessor::accessField(std::istream& buffer) const
{
	size_t metadata_size = this->getMetadataFileheaderOffset();
	buffer.seekg(metadata_size, std::ios::beg);
	return this->serializer->deserializeField(buffer);
}

std::shared_ptr<VoxelGridBuffer> radfiled3d::storage::v1::CartesianFieldAccessor::accessChannel(std::istream& buffer, const std::string& channel_name) const
{
	auto channel_block_itr = this->channels_layers_offsets.find(channel_name);
	if (channel_block_itr == this->channels_layers_offsets.end())
		throw RadiationFieldStoreException("Channel not found");

	auto& channel_block = channel_block_itr->second.channel_block;

	buffer.seekg(this->getFieldDataOffsetFor(buffer) + channel_block.offset + sizeof(filed_types::v1::ChannelHeader), std::ios::beg);

	auto grid_buffer = std::make_shared<VoxelGridBuffer>(this->field_dimensions, this->voxel_dimensions);
	this->serializer->deserializeChannelFromStream(grid_buffer, buffer, channel_block.size);

	return grid_buffer;
}

std::shared_ptr<VoxelGrid> radfiled3d::storage::v1::CartesianFieldAccessor::accessLayer(std::istream& buffer, const std::string& channel_name, const std::string& layer_name) const
{
	auto channel_block_itr = this->channels_layers_offsets.find(channel_name);
	if (channel_block_itr == this->channels_layers_offsets.end())
		throw RadiationFieldStoreException("Channel not found");

	auto layer_block_itr = channel_block_itr->second.layers.find(layer_name);
	if (layer_block_itr == channel_block_itr->second.layers.end())
		throw RadiationFieldStoreException("Layer not found");

	auto& channel_block = channel_block_itr->second.channel_block;
	auto& layer_block = layer_block_itr->second;

	buffer.seekg(this->getFieldDataOffsetFor(buffer) + channel_block.offset + layer_block.offset + sizeof(filed_types::v1::ChannelHeader), std::ios::beg);

	VoxelLayer* layer = this->serializer->deserializeLayerFromStream(buffer, layer_block.size);

	return std::make_shared<VoxelGrid>(this->field_dimensions, this->voxel_dimensions, std::shared_ptr<VoxelLayer>(layer));
}

std::map<std::string, std::shared_ptr<VoxelGrid>> radfiled3d::storage::v1::CartesianFieldAccessor::accessLayerAcrossChannels(std::istream& buffer, const std::string& layer_name) const
{
	std::map<std::string, std::shared_ptr<VoxelGrid>> layers = std::map<std::string, std::shared_ptr<VoxelGrid>>();

	for (auto& channel : this->channels_layers_offsets) {
		auto layer_block_itr = channel.second.layers.find(layer_name);
		if (layer_block_itr == channel.second.layers.end())
			continue;
		auto& channel_block = channel.second.channel_block;
		auto& layer_block = layer_block_itr->second;
		buffer.seekg(this->getFieldDataOffsetFor(buffer) + channel_block.offset + layer_block.offset + sizeof(filed_types::v1::ChannelHeader), std::ios::beg);
		std::unique_ptr<char[]> data_buffer(new char[layer_block.size]);
		buffer.read(data_buffer.get(), layer_block.size);
		VoxelLayer* layer = this->serializer->deserializeLayer(data_buffer.get(), layer_block.size);
		layers.insert(std::make_pair(channel.first, std::make_shared<VoxelGrid>(this->field_dimensions, this->voxel_dimensions, std::shared_ptr<VoxelLayer>(layer))));
	}

	return layers;
}

IVoxel* radfiled3d::storage::v1::CartesianFieldAccessor::accessVoxelRaw(std::istream& buffer, const std::string& channel_name, const std::string& layer_name, const glm::uvec3& voxel_idx) const
{
	const size_t idx = this->default_grid->get_voxel_idx(voxel_idx.x, voxel_idx.y, voxel_idx.z);
	return this->accessVoxelRawFlat(buffer, channel_name, layer_name, idx);
}

IVoxel* radfiled3d::storage::v1::CartesianFieldAccessor::accessVoxelRawByCoord(std::istream& buffer, const std::string& channel_name, const std::string& layer_name, const glm::vec3& voxel_pos) const
{
	const size_t idx = this->default_grid->get_voxel_idx_by_coord(voxel_pos.x, voxel_pos.y, voxel_pos.z);
	return this->accessVoxelRawFlat(buffer, channel_name, layer_name, idx);
}

void radfiled3d::storage::v1::PolarFieldAccessor::initialize(std::istream& buffer)
{
	this->metadata_fileheader_size = radfiled3d::storage::v1::MetadataAccessor().get_metadata_size(buffer) + sizeof(storage::filed_types::VersionHeader);
	
	buffer.seekg(this->getMetadataFileheaderOffset() + sizeof(filed_types::v1::RadiationFieldHeader), std::ios::beg);
	filed_types::v1::PolarHeader ph;
	buffer.read((char*)&ph, sizeof(filed_types::v1::PolarHeader));

	this->segments_counts = ph.segments_counts;
	this->voxel_count = ph.segments_counts.x * ph.segments_counts.y;
	this->default_segments = std::make_unique<PolarSegments>(ph.segments_counts);

	FileParser::initialize(buffer);
}

radfiled3d::storage::v1::PolarFieldAccessor::PolarFieldAccessor()
	: radfiled3d::storage::FieldAccessor(FieldType::Polar),
	  radfiled3d::storage::PolarFieldAccessor(FieldType::Polar),
	  radfiled3d::storage::v1::FileParser(FieldType::Polar)
{
	this->segments_counts = glm::uvec2(0);
	this->store_version = StoreVersion::V1;
}

radfiled3d::storage::v1::PolarFieldAccessor::PolarFieldAccessor(const SerializationData& data)
	: radfiled3d::storage::FieldAccessor(FieldType::Polar),
	  radfiled3d::storage::PolarFieldAccessor(FieldType::Polar),
	  radfiled3d::storage::v1::FileParser(FieldType::Polar)
{
	if (data.store_version != StoreVersion::V1)
		throw RadiationFieldStoreException("Invalid store version");

	this->metadata_fileheader_size = data.metadata_fileheader_size;
	this->voxel_count = data.voxel_count;

	this->segments_counts = data.segments_counts;
	this->store_version = StoreVersion::V1;
	this->channels_layers_offsets = data.channels_layers_offsets;
	this->default_segments = std::make_unique<PolarSegments>(this->segments_counts);
	this->serializer = std::make_unique<BinaryFieldBlockHandler>();
}

IVoxel* radfiled3d::storage::v1::PolarFieldAccessor::accessVoxelRaw(std::istream& buffer, const std::string& channel_name, const std::string& layer_name, const glm::uvec2& voxel_idx) const
{
	size_t idx = this->default_segments->get_segment_idx(voxel_idx.x, voxel_idx.y);
	return this->accessVoxelRawFlat(buffer, channel_name, layer_name, idx);
}

IVoxel* radfiled3d::storage::v1::PolarFieldAccessor::accessVoxelRawByCoord(std::istream& buffer, const std::string& channel_name, const std::string& layer_name, const glm::vec2& voxel_pos) const
{
	size_t idx = this->default_segments->get_segment_idx_by_coord(voxel_pos.x, voxel_pos.y);
	return this->accessVoxelRawFlat(buffer, channel_name, layer_name, idx);
}

std::shared_ptr<IRadiationField> radfiled3d::storage::v1::PolarFieldAccessor::accessField(std::istream& buffer) const
{
	buffer.seekg(this->getMetadataFileheaderOffset(), std::ios::beg);
	return this->serializer->deserializeField(buffer);
}

std::shared_ptr<PolarSegments> radfiled3d::storage::v1::PolarFieldAccessor::accessLayer(std::istream& buffer, const std::string& channel_name, const std::string& layer_name) const
{
	auto channel_block_itr = this->channels_layers_offsets.find(channel_name);
	if (channel_block_itr == this->channels_layers_offsets.end())
		throw RadiationFieldStoreException("Channel not found");

	auto layer_block_itr = channel_block_itr->second.layers.find(layer_name);
	if (layer_block_itr == channel_block_itr->second.layers.end())
		throw RadiationFieldStoreException("Layer not found");

	auto& channel_block = channel_block_itr->second.channel_block;
	auto& layer_block = layer_block_itr->second;

	buffer.seekg(this->getFieldDataOffsetFor(buffer) + channel_block.offset + layer_block.offset + sizeof(filed_types::v1::ChannelHeader), std::ios::beg);

	PolarSegments* layer = (PolarSegments*)this->serializer->deserializeLayerFromStream(buffer, layer_block.size);

	return std::shared_ptr<PolarSegments>(layer);
}

std::shared_ptr<FieldAccessor> FieldAccessorBuilder::Construct(std::istream& buffer)
{
	StoreVersion version = FieldAccessor::getStoreVersion(buffer);

	std::shared_ptr<FieldAccessor> accessor;

	switch (version)
	{
	case StoreVersion::V1:
		buffer.seekg(radfiled3d::storage::v1::MetadataAccessor().get_metadata_size(buffer) + sizeof(storage::filed_types::VersionHeader), std::ios::beg);
		switch (radfiled3d::storage::v1::BinaryFieldBlockHandler().getFieldType(buffer)) {
		case FieldType::Cartesian:
			accessor = std::static_pointer_cast<FieldAccessor>(std::shared_ptr<storage::v1::CartesianFieldAccessor>(new storage::v1::CartesianFieldAccessor()));
			break;
		case FieldType::Polar:
			accessor = std::static_pointer_cast<FieldAccessor>(std::shared_ptr<storage::v1::PolarFieldAccessor>(new storage::v1::PolarFieldAccessor()));
			break;
		default:
			throw RadiationFieldStoreException("Unsupported field type");
		}
		break;
	default:
		throw RadiationFieldStoreException("Unsupported file version");
	}

	accessor->initialize(buffer);

	return accessor;
}
