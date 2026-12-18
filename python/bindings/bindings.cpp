#define PYBIND11_DETAILED_ERROR_MESSAGES

#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/operators.h>
#include <pybind11/numpy.h>
#include <glm/glm.hpp>
#include <radfiled3d/storage/radiation_field_store.hpp>
#include <radfiled3d/radiation_field.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <stdexcept>
#include "radfiled3d/storage/field_serializer.hpp"
#include "radfiled3d/grid_tracer.hpp"
#include <fstream>
#include <atomic>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <iostream>
#include <cstdint>
#include <radfiled3d/dataset/helpers.hpp>
#include <pybind11/detail/common.h>
#include <mutex>
#ifdef WIN32
typedef Py_ssize_t ssize_t;
#endif


namespace py = pybind11;

// pybind11 (and numpy's buffer protocol) has no built-in descriptor for the half
// precision type, so expose it as the numpy 'e' (float16) format here. This lets
// buffer_info-based arrays interpret raw fp16 voxel data as numpy.float16.
#if RADFILED3D_HAS_FLOAT16
namespace pybind11 {
    template <>
    struct format_descriptor<radfiled3d::typing::float16> {
        static std::string format() { return "e"; }
    };
}
#endif

using namespace pybind11::detail;
using namespace radfiled3d;
using namespace radfiled3d::storage;
using namespace radfiled3d::dataset;

struct NonDeletingDeleter {
    void operator()(void*) const {
        // Do nothing
    }
};

// A read-only streambuf over an existing memory region, so accessors can read from
// a py::bytes buffer without copying it into a std::string / istringstream.
struct MemReadBuf : std::streambuf {
    MemReadBuf(const char* base, size_t size) {
        char* p = const_cast<char*>(base);
        this->setg(p, p, p + size);
    }
    std::streampos seekoff(std::streamoff off, std::ios_base::seekdir dir, std::ios_base::openmode = std::ios_base::in) override {
        char* target = (dir == std::ios_base::beg) ? eback() + off
                     : (dir == std::ios_base::end) ? egptr() + off
                     : gptr() + off;
        if (target < eback() || target > egptr())
            return std::streampos(std::streamoff(-1));
        setg(eback(), target, egptr());
        return std::streampos(target - eback());
    }
    std::streampos seekpos(std::streampos pos, std::ios_base::openmode which = std::ios_base::in) override {
        return seekoff(std::streamoff(pos), std::ios_base::beg, which);
    }
};

static inline std::pair<const char*, size_t> bytes_view(const py::bytes& b) {
    char* buf = nullptr;
    Py_ssize_t len = 0;
    if (PyBytes_AsStringAndSize(b.ptr(), &buf, &len) != 0)
        throw py::error_already_set();
    return { buf, static_cast<size_t>(len) };
}


class RadFiled3DError : public std::runtime_error {
    public:
        RadFiled3DError(const std::string& msg) : std::runtime_error(msg) {}
};


// This macro is used to return a shared_ptr that does not delete the object. Used for returning regular voxel pointers from radiation field buffers that are not holding their own data.
#define VOXEL_REFERENCE(vx) std::shared_ptr<IVoxel>(static_cast<IVoxel*>(vx), NonDeletingDeleter())
// Takes ownership of a heap-allocated voxel. Voxels have no virtual destructor, so it is freed through
// selfDestruct(), which deletes at the concrete (e.g. Owning*) type and so also frees an owned data buffer.
#define VOXEL_CAPSULE(vx, T) std::static_pointer_cast<IVoxel>(std::shared_ptr<T>(static_cast<T*>(vx), [](T* p) { p->selfDestruct(); }))

#define DECLARE_SCALAR_VOXEL(m, dT, name, parent) \
    py::class_<ScalarVoxel<dT>, std::shared_ptr<ScalarVoxel<dT>>, parent>(m, name)\
        .def("get_data", &ScalarVoxel<dT>::get_data, py::return_value_policy::reference_internal)\
        .def("set_data", [](ScalarVoxel<dT>& v, dT value) {\
            v = value;\
        })\
        .def(py::self == py::self)\
        .def(py::self /= py::self)\
        .def(py::self *= py::self)\
        .def(py::self += py::self)\
        .def(py::self -= py::self)\
        .def("__repr__",\
            [](const ScalarVoxel<dT>& a) {\
                return "<radfiled3d." + std::string(name) + " (" + std::to_string(a.get_data()) + ")>";\
            }\
        )

#define DECLARE_OWNING_SCALAR_VOXEL(m, dT, name, parent) \
    py::class_<OwningScalarVoxel<dT>, std::shared_ptr<OwningScalarVoxel<dT>>, parent>(m, name)\
        .def("get_data", &OwningScalarVoxel<dT>::get_data, py::return_value_policy::reference_internal)\
        .def("set_data", [](OwningScalarVoxel<dT>& v, dT value) {\
            v.set_data(&value);\
        })\
        .def(py::self == py::self)\
        .def(py::self /= py::self)\
        .def(py::self *= py::self)\
        .def(py::self += py::self)\
        .def(py::self -= py::self)\
        .def("__repr__",\
            [](const OwningScalarVoxel<dT>& a) {\
                return "<radfiled3d." + std::string(name) + " (" + std::to_string(a.get_data()) + ")>";\
            }\
        )


std::shared_ptr<IVoxel> encapsulate_voxel(IVoxel* vx) {
    const typing::DType type = typing::Helper::get_dtype(vx->get_type());
    switch (type) {
    case typing::DType::Float:
        return VOXEL_CAPSULE(vx, ScalarVoxel<float>);
#if RADFILED3D_HAS_FLOAT16
    case typing::DType::Float16:
        return VOXEL_CAPSULE(vx, ScalarVoxel<radfiled3d::typing::float16>);
#endif
    case typing::DType::Double:
        return VOXEL_CAPSULE(vx, ScalarVoxel<double>);
    case typing::DType::Int:
        return VOXEL_CAPSULE(vx, ScalarVoxel<int>);
    case typing::DType::Char:
        return VOXEL_CAPSULE(vx, ScalarVoxel<int8_t>);
    case typing::DType::Byte:
        return VOXEL_CAPSULE(vx, ScalarVoxel<uint8_t>);
    case typing::DType::Vec2:
        return VOXEL_CAPSULE(vx, ScalarVoxel<glm::vec2>);
    case typing::DType::Vec3:
        return VOXEL_CAPSULE(vx, ScalarVoxel<glm::vec3>);
    case typing::DType::Vec4:
        return VOXEL_CAPSULE(vx, ScalarVoxel<glm::vec4>);
    case typing::DType::Hist:
        return VOXEL_CAPSULE(vx, HistogramVoxel<float>);
    case typing::DType::AngularResolved:
        return VOXEL_CAPSULE(vx, AngularResolvedVoxel<float>);
    case typing::DType::VMFMixture:
        return VOXEL_CAPSULE(vx, VMFMixtureVoxel<float>);
    case typing::DType::UInt64:
        return VOXEL_CAPSULE(vx, ScalarVoxel<uint64_t>);
    case typing::DType::Int64:
        return VOXEL_CAPSULE(vx, ScalarVoxel<int64_t>);
    case typing::DType::UInt32:
        return VOXEL_CAPSULE(vx, ScalarVoxel<uint32_t>);
    }
    throw RadFiled3DError("Unsupported voxel type: " + std::to_string(static_cast<int>(type)));
}

std::map<void*, std::pair<std::atomic<size_t>, std::shared_ptr<void>>> shared_ptrs;

typedef std::tuple<std::string, std::string, std::string, std::string, std::string> MetadataHeaderSoftwarePickleTuple;
typedef std::tuple<
    float,
    std::tuple<
    float,
    float,
    float
    >,
    std::tuple<
    float,
    float,
    float
    >,
    std::string
> MetadataHeaderSimulationXRayTubePickleTuple;
typedef std::tuple<size_t, std::string, std::string, MetadataHeaderSimulationXRayTubePickleTuple> MetadataHeaderSimulationPickleTuple;
typedef std::tuple<MetadataHeaderSimulationPickleTuple, MetadataHeaderSoftwarePickleTuple> MetadataHeaderPickleTuple;

typedef std::tuple<float, float> Vec2PickleTuple;
typedef std::tuple<float, float, float> Vec3PickleTuple;
typedef std::tuple<float, float, float, float> Vec4PickleTuple;
typedef std::tuple<unsigned int, unsigned int, unsigned int, unsigned int> UVec4PickleTuple;
typedef std::tuple<unsigned int, unsigned int, unsigned int> UVec3PickleTuple;
typedef std::tuple<unsigned int, unsigned int> UVec2PickleTuple;
typedef std::tuple<FieldType, std::vector<char>> FieldAccessorPickleTuple;

class PyGridTracerFactory {
public:
    static std::shared_ptr<GridTracer> construct(std::shared_ptr<CartesianRadiationField> field, GridTracerAlgorithm algorithm) {
		if (field->get_typename() != "CartesianRadiationField") {
			throw std::invalid_argument("Field is not a CartesianRadiationField");
		}

        auto channels = field->get_channels();

        if (channels.size() == 0) {
            throw std::invalid_argument("No channels in field");
        }

        VoxelGridBuffer& grid = *static_cast<VoxelGridBuffer*>(channels[0].second.get());
        switch (algorithm) {
        case GridTracerAlgorithm::SAMPLING:
            return std::make_shared<SamplingGridTracer>(grid);
        case GridTracerAlgorithm::BRESENHAM:
            return std::make_shared<BresenhamGridTracer>(grid);
        case GridTracerAlgorithm::LINETRACING:
            return std::make_shared<LinetracingGridTracer>(grid);
        default:
            throw std::invalid_argument("Unknown algorithm");
        }
    }
};

class PyMemoryManager {
public:
    struct SharedPtrMemories {
    protected:
        std::shared_ptr<void> parent;
		std::map<void*, size_t> ref_counts;
        

    public:
        SharedPtrMemories(std::shared_ptr<void> parent) {
            this->parent = parent;
        }

        std::shared_ptr<void> get_parent() const {
            return this->parent;
        }

        void register_memory_view(void* buffer) {
            auto mem_block = this->ref_counts.find(buffer);
            if (mem_block == this->ref_counts.end()) {
                mem_block = this->ref_counts.find(buffer);
                if (mem_block == this->ref_counts.end()) {
                    this->ref_counts.insert({ buffer, 0 });
                    mem_block = this->ref_counts.find(buffer);
                }
            }
            mem_block->second++;
        }

        void unregister_memory_view(void* buffer) {
            auto mem_block = this->ref_counts.find(buffer);
            if (mem_block == this->ref_counts.end())
                return;

            if (mem_block->second > 0 && (--mem_block->second) == 0) {
                this->ref_counts.erase(mem_block);
            }
        }

        bool is_empty() const {
            return this->ref_counts.size() == 0;
        }

        size_t get_memory_references() const {
            return this->ref_counts.size();
        }
    };

protected:
	static std::map<void*, SharedPtrMemories> memories;
    static std::map<void*, SharedPtrMemories*> buffer_link;
    static std::mutex mutex;

public:
    static void register_memory_view(std::shared_ptr<void> parent, void* buffer) {
        std::lock_guard<std::mutex> lk(PyMemoryManager::mutex);

        auto mem_info = PyMemoryManager::memories.find(parent.get());
        if (mem_info == PyMemoryManager::memories.end()) {
            memories.insert({ parent.get(), parent });
            mem_info = PyMemoryManager::memories.find(parent.get());
        }

        mem_info->second.register_memory_view(buffer);
        auto link = buffer_link.find(buffer);
        if (link == buffer_link.end()) {
            buffer_link.insert({ buffer, &mem_info->second });
        }
    }

    static void unregister_memory_view(void* buffer) {
        std::lock_guard<std::mutex> lk(PyMemoryManager::mutex);

        auto link = buffer_link.find(buffer);
        if (link == buffer_link.end())
            return;

        link->second->unregister_memory_view(buffer);
        if (link->second->is_empty()) {
            auto mem_info = PyMemoryManager::memories.find(link->second->get_parent().get());
            buffer_link.erase(link);
            PyMemoryManager::memories.erase(mem_info);
        }
    }

    static size_t get_memory_references_count(const void* ptr) {
        std::lock_guard<std::mutex> lk(PyMemoryManager::mutex);

        auto mem_info = PyMemoryManager::memories.find(const_cast<void*>(ptr));
        if (mem_info == PyMemoryManager::memories.end())
            return 0;

        return mem_info->second.get_memory_references();
    }
};
std::mutex PyMemoryManager::mutex;
std::map<void*, PyMemoryManager::SharedPtrMemories*> PyMemoryManager::buffer_link;
std::map<void*, PyMemoryManager::SharedPtrMemories> PyMemoryManager::memories;


template<typename T>
py::array create_py_array_generic(const T* data, const glm::uvec3& shape, std::shared_ptr<void> ptr, bool copy_data, size_t element_size) {
    const size_t components = static_cast<size_t>(element_size / sizeof(T));
    std::array<size_t, 4> target_shape = {
        static_cast<size_t>(shape.x),
        static_cast<size_t>(shape.y),
        static_cast<size_t>(shape.z),
        static_cast<size_t>(components)
    };
    // strides to match VoxelGrid implementation of linear mapping
    const std::array<size_t, 4> strides = {
        static_cast<size_t>(components * sizeof(T)),
        static_cast<size_t>(shape.x * components * sizeof(T)),
        static_cast<size_t>(shape.x * shape.y * components * sizeof(T)),
        static_cast<size_t>(sizeof(T))
    };

    py::capsule capsule;
    void* array_buffer = nullptr;
    if (copy_data) {
        array_buffer = new T[shape.x * shape.y * shape.z * components];
        std::memcpy(array_buffer, data, shape.x * shape.y * shape.z * element_size);
        capsule = py::capsule(array_buffer, [](void* py_data) {
            delete[] static_cast<T*>(py_data);
        });
    }
    else {
        // Tie the parent buffer's lifetime to this ndarray by having the capsule own a copy of the
        // parent shared_ptr. The previous PyMemoryManager keyed views by the raw data address, which
        // aliases once a freed layer's heap address is reused by a later field: the ref-counts desync
        // and the parent shared_ptr is released twice -> double free (glibc aborts a few fields in).
        capsule = py::capsule(new std::shared_ptr<void>(ptr), [](void* p) {
            delete static_cast<std::shared_ptr<void>*>(p);
        });
        array_buffer = (void*)data;
    }

    py::buffer_info info = py::buffer_info(
        array_buffer,
        sizeof(T),
        py::format_descriptor<T>::format(),
        static_cast<size_t>(4),  // ndim
        target_shape,
        strides
    );
    
    return py::array(info, capsule);
}

template<typename T>
py::array create_py_array(const T* data, const glm::uvec3& shape, std::shared_ptr<void> ptr, bool copy_data) {
    return create_py_array_generic<T>(data, shape, ptr, copy_data, sizeof(T));
}

template<typename T>
py::array create_py_array_generic(const T* data, size_t len, std::shared_ptr<void> ptr, bool copy_data, size_t element_size) {
    size_t components = element_size / sizeof(T);
    std::array<size_t, 2> target_shape = {
        len,
        components
    };
    const std::array<size_t, 2> strides = {
        sizeof(T) * components,
        sizeof(T)
    };

    py::capsule capsule;
    void* array_buffer = nullptr;
    if (copy_data) {
        array_buffer = new T[len];
        std::memcpy(array_buffer, data, len * sizeof(T));
        capsule = py::capsule(array_buffer, [](void* py_data) {
            delete[] static_cast<T*>(py_data);
        });
    }
    else {
        // Tie the parent buffer's lifetime to this ndarray by having the capsule own a copy of the
        // parent shared_ptr. The previous PyMemoryManager keyed views by the raw data address, which
        // aliases once a freed layer's heap address is reused by a later field: the ref-counts desync
        // and the parent shared_ptr is released twice -> double free (glibc aborts a few fields in).
        capsule = py::capsule(new std::shared_ptr<void>(ptr), [](void* p) {
            delete static_cast<std::shared_ptr<void>*>(p);
        });
        array_buffer = (void*)data;
    }

    py::buffer_info info = py::buffer_info(
        array_buffer,
        sizeof(T),
        py::format_descriptor<T>::format(),
        2,  // ndim
        target_shape,
        strides
    );

    return py::array(info, capsule);
}

template<typename T>
py::array create_py_array(const T* data, size_t len, std::shared_ptr<void> ptr, bool copy_data) {
    return create_py_array_generic<T>(data, len, ptr, copy_data, sizeof(T));
}

template<typename T>
py::array create_owning_py_array(char* owned_buffer, size_t len, size_t element_size) {
    const size_t components = element_size / sizeof(T);
    std::array<size_t, 2> target_shape = { len, components };
    const std::array<size_t, 2> strides = { sizeof(T) * components, sizeof(T) };
    py::capsule capsule(owned_buffer, [](void* p) { delete[] static_cast<char*>(p); });
    py::buffer_info info(
        owned_buffer,
        sizeof(T),
        py::format_descriptor<T>::format(),
        2,
        target_shape,
        strides
    );
    return py::array(info, capsule);
}

// Takes ownership of a layer's data buffer from the grid and wraps it as a numpy array
// that frees it (no copy, no grid kept alive). Layout is (c, x, y, z) when channel_first,
// else (x, y, z, c); both are strided over the same voxel-major buffer.
template<typename T>
py::array owning_layer_array(std::shared_ptr<VoxelGrid> grid, bool channel_first) {
    const glm::uvec3 counts = grid->get_voxel_counts();
    const size_t components = grid->get_layer()->get_voxel_flat<IVoxel>(0).get_bytes() / sizeof(T);
    const size_t X = counts.x, Y = counts.y, Z = counts.z, C = components, es = sizeof(T);
    char* data = grid->get_layer()->release_data();
    py::capsule capsule(data, [](void* p) { delete[] static_cast<char*>(p); });
    std::vector<size_t> shape, strides;
    if (channel_first) {
        shape = { C, X, Y, Z };
        strides = { es, C * es, X * C * es, X * Y * C * es };
    }
    else {
        shape = { X, Y, Z, C };
        strides = { C * es, X * C * es, X * Y * C * es, es };
    }
    return py::array(py::buffer_info((void*)data, es, py::format_descriptor<T>::format(), shape.size(), shape, strides), capsule);
}

static py::array layer_to_owning_array(std::shared_ptr<VoxelGrid> grid, bool channel_first) {
    const typing::DType type = typing::Helper::get_dtype(grid->get_layer()->get_voxel_flat<IVoxel>(0).get_type());
    switch (type) {
#if RADFILED3D_HAS_FLOAT16
    case typing::DType::Float16: return owning_layer_array<radfiled3d::typing::float16>(grid, channel_first);
#endif
    case typing::DType::Double: return owning_layer_array<double>(grid, channel_first);
    case typing::DType::Int: return owning_layer_array<int>(grid, channel_first);
    case typing::DType::Char: return owning_layer_array<int8_t>(grid, channel_first);
    case typing::DType::Byte: return owning_layer_array<uint8_t>(grid, channel_first);
    case typing::DType::UInt64: return owning_layer_array<uint64_t>(grid, channel_first);
    case typing::DType::UInt32: return owning_layer_array<unsigned long>(grid, channel_first);
    default: return owning_layer_array<float>(grid, channel_first);
    }
}

template<typename AccessorT>
py::dict build_field_arrays(const AccessorT& self, std::istream& stream,
        const std::vector<std::string>& channels, const std::vector<std::string>& layers, bool channel_first) {
    py::dict out;
    for (const auto& channel : channels) {
        py::dict layer_dict;
        for (const auto& layer : layers)
            layer_dict[py::str(layer)] = layer_to_owning_array(self.accessLayer(stream, channel, layer), channel_first);
        out[py::str(channel)] = layer_dict;
    }
    return out;
}

template<typename T>
py::array create_py_array_generic(const T* data, const glm::uvec2& shape, std::shared_ptr<void> ptr, bool copy_data, size_t element_size) {
    const size_t components = static_cast<size_t>(element_size / sizeof(T));
    std::array<size_t, 3> target_shape = {
        static_cast<size_t>(shape.x),
        static_cast<size_t>(shape.y),
        static_cast<size_t>(components)
    };
    // strides to match PolarSegments implementation of linear mapping
    const std::array<size_t, 3> strides = {
        static_cast<size_t>(components * sizeof(T)),
        static_cast<size_t>(shape.x * components * sizeof(T)),
        static_cast<size_t>(sizeof(T))
    };

    py::capsule capsule;
    void* array_buffer = nullptr;
    if (copy_data) {
        array_buffer = new T[shape.x * shape.y * components];
        std::memcpy(array_buffer, data, shape.x * shape.y * element_size);
        capsule = py::capsule(array_buffer, [](void* py_data) {
            delete[] static_cast<T*>(py_data);
        });
    }
    else {
        // Tie the parent buffer's lifetime to this ndarray by having the capsule own a copy of the
        // parent shared_ptr. The previous PyMemoryManager keyed views by the raw data address, which
        // aliases once a freed layer's heap address is reused by a later field: the ref-counts desync
        // and the parent shared_ptr is released twice -> double free (glibc aborts a few fields in).
        capsule = py::capsule(new std::shared_ptr<void>(ptr), [](void* p) {
            delete static_cast<std::shared_ptr<void>*>(p);
        });
        array_buffer = (void*)data;
    }

    py::buffer_info info = py::buffer_info(
        array_buffer,
        sizeof(T),
        py::format_descriptor<T>::format(),
        static_cast<size_t>(3),  // ndim
        target_shape,
        strides
    );

    return py::array(info, capsule);
}

template<typename T>
py::array create_py_array(const T* data, const glm::uvec2& shape, std::shared_ptr<void> ptr, bool copy_data) {
    return create_py_array_generic<T>(data, shape, ptr, copy_data, sizeof(T));
}

// vMF mixture layers are exposed as (x, y, z, lobes, 5) with the last axis [weight, mean_x, mean_y, mean_z, kappa],
// strided over the voxel-major buffer like create_py_array_generic.
py::array create_vmf_py_array(const float* data, const glm::uvec3& shape, size_t lobes, std::shared_ptr<void> ptr, bool copy_data) {
    const size_t values = VMFMixtureVoxel<float>::values_per_lobe;
    const size_t voxel_values = values * lobes;
    const std::array<size_t, 5> target_shape = { static_cast<size_t>(shape.x), static_cast<size_t>(shape.y), static_cast<size_t>(shape.z), lobes, values };
    const std::array<size_t, 5> strides = {
        sizeof(float) * voxel_values,
        sizeof(float) * voxel_values * shape.x,
        sizeof(float) * voxel_values * shape.x * shape.y,
        sizeof(float) * values,
        sizeof(float)
    };
    if (copy_data) {
        const size_t count = voxel_values * shape.x * shape.y * shape.z;
        auto* buf = new float[count];
        std::memcpy(buf, data, count * sizeof(float));
        py::capsule free_buf(buf, [](void* p) { delete[] static_cast<float*>(p); });
        return py::array(py::array_t<float>(target_shape, strides, buf, free_buf));
    }
    // Capsule owns a copy of the parent shared_ptr (see create_py_array_generic).
    py::capsule cap(new std::shared_ptr<void>(ptr), [](void* p) {
        delete static_cast<std::shared_ptr<void>*>(p);
    });
    return py::array(py::array_t<float>(target_shape, strides, data, cap));
}

PYBIND11_MODULE(_core, m) {
    m.doc() = R"pbdoc(
        RadFiled3D for Python loading of RadiationFieldStores
        -----------------------
        .. currentmodule:: RadFiled3D
        .. autosummary::
           :toctree: _generate
    )pbdoc";

    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const py::stop_iteration &)      { throw; }   // let iter end propagate
        catch (const py::index_error &)           { throw; }
        catch (const py::key_error &)             { throw; }
        catch (const py::error_already_set &)     { throw; }
    });
    
	py::register_exception<std::invalid_argument>(m, "InvalidArgument");
	py::register_exception<std::out_of_range>(m, "OutOfRange");
	py::register_exception<radfiled3d::VoxelBufferException>(m, "VoxelBufferException");
	py::register_exception<radfiled3d::RadiationFieldStoreException>(m, "RadiationFieldStoreException");
    py::register_exception<RadFiled3DError>(m, "RadFiled3DError");

    py::class_<glm::uvec4>(m, "uvec4")
        .def(py::init<unsigned int, unsigned int, unsigned int, unsigned int>())
        .def_readwrite("x", &glm::uvec4::x)
        .def_readwrite("y", &glm::uvec4::y)
        .def_readwrite("z", &glm::uvec4::z)
        .def_readwrite("w", &glm::uvec4::w)
        .def(py::self + py::self)
        .def(py::self += py::self)
        .def(py::self - py::self)
        .def(py::self -= py::self)
        .def(py::self * py::self)
        .def(py::self *= py::self)
        .def(py::self / py::self)
        .def(py::self /= py::self)
        .def(py::self == py::self)
        .def("__mul__",
            [](const glm::uvec4& a, unsigned int scalar) {
                return a * scalar;
            })
        .def("__rmul__",
            [](const glm::uvec4& a, unsigned int scalar) {
                return a * scalar;
            })
        .def("__truediv__",
            [](const glm::uvec4& a, unsigned int scalar) {
                return a / scalar;
            })
        .def("__rtruediv__",
            [](const glm::uvec4& a, unsigned int scalar) {
                return a / scalar;
            })
        .def("__add__",
            [](const glm::uvec4& a, unsigned int scalar) {
                return a + scalar;
            })
        .def("__radd__",
            [](const glm::uvec4& a, unsigned int scalar) {
                return a + scalar;
            })
        .def("__sub__",
            [](const glm::uvec4& a, unsigned int scalar) {
                return a - scalar;
            })
        .def("__rsub__",
            [](const glm::uvec4& a, unsigned int scalar) {
                return a - scalar;
            })
		.def(py::pickle([](const glm::uvec4& a) {
		    return UVec4PickleTuple(a.x, a.y, a.z, a.w);
	    },
			[](const UVec4PickleTuple& t) {
				return glm::uvec4(std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t));
		}))
        .def(-py::self)
        .def(py::pickle([](const glm::uvec4& a) {
            return UVec4PickleTuple(a.x, a.y, a.z, a.w);
        },
            [](const UVec4PickleTuple& t) {
                return glm::uvec4(std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t));
        }))
        .def("__repr__",
            [](const glm::uvec4& a) {
                return "<glm.uvec4 (" + std::to_string(a.x) + ", " + std::to_string(a.y) + ", " + std::to_string(a.z) + ", " + std::to_string(a.w) + ")>";
            });

    py::class_<glm::vec4>(m, "vec4")
        .def(py::init<float, float, float, float>())
        .def_readwrite("x", &glm::vec4::x)
        .def_readwrite("y", &glm::vec4::y)
        .def_readwrite("z", &glm::vec4::z)
        .def_readwrite("w", &glm::vec4::w)
        .def(py::self + py::self)
        .def(py::self += py::self)
        .def(py::self - py::self)
        .def(py::self -= py::self)
        .def(py::self * py::self)
        .def(py::self *= py::self)
        .def(py::self / py::self)
        .def(py::self /= py::self)
        .def(py::self == py::self)
        .def(-py::self)
        .def("__mul__",
            [](const glm::vec4& a, float scalar) {
                return a * scalar;
            })
        .def("__rmul__",
            [](const glm::vec4& a, float scalar) {
                return a * scalar;
            })
        .def("__truediv__",
            [](const glm::vec4& a, float scalar) {
                return a / scalar;
            })
        .def("__rtruediv__",
            [](const glm::vec4& a, float scalar) {
                return a / scalar;
            })
        .def("__add__",
            [](const glm::vec4& a, float scalar) {
                return a + scalar;
            })
        .def("__radd__",
            [](const glm::vec4& a, float scalar) {
                return a + scalar;
            })
        .def("__sub__",
            [](const glm::vec4& a, float scalar) {
                return a - scalar;
            })
        .def("__rsub__",
            [](const glm::vec4& a, float scalar) {
                return a - scalar;
            })
		.def(py::pickle([](const glm::vec4& a) {
		    return Vec4PickleTuple(a.x, a.y, a.z, a.w);
		},
		[](const Vec4PickleTuple& t) {
			return glm::vec4(std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t));
		}))
        .def("__repr__",
            [](const glm::vec4& a) {
                return "<glm.vec4 (" + std::to_string(a.x) + ", " + std::to_string(a.y) + ", " + std::to_string(a.z) + ", " + std::to_string(a.w) + ")>";
            });

    py::class_<glm::uvec3>(m, "uvec3")
        .def(py::init<unsigned int, unsigned int, unsigned int>())
        .def_readwrite("x", &glm::uvec3::x)
        .def_readwrite("y", &glm::uvec3::y)
        .def_readwrite("z", &glm::uvec3::z)
        .def(py::self + py::self)
        .def(py::self += py::self)
        .def(py::self - py::self)
        .def(py::self -= py::self)
        .def(py::self * py::self)
        .def(py::self *= py::self)
        .def(py::self / py::self)
        .def(py::self /= py::self)
        .def(py::self == py::self)
        .def(-py::self)
        .def("__mul__",
            [](const glm::uvec3& a, unsigned int scalar) {
                return a * scalar;
            })
        .def("__rmul__",
            [](const glm::uvec3& a, unsigned int scalar) {
                return a * scalar;
            })
        .def("__truediv__",
            [](const glm::uvec3& a, unsigned int scalar) {
                return a / scalar;
            })
        .def("__rtruediv__",
            [](const glm::uvec3& a, unsigned int scalar) {
                return a / scalar;
            })
        .def("__add__",
            [](const glm::uvec3& a, unsigned int scalar) {
                return a + scalar;
            })
        .def("__radd__",
            [](const glm::uvec3& a, unsigned int scalar) {
                return a + scalar;
            })
        .def("__sub__",
            [](const glm::uvec3& a, unsigned int scalar) {
                return a - scalar;
            })
        .def("__rsub__",
            [](const glm::uvec3& a, unsigned int scalar) {
                return a - scalar;
            })
		.def(py::pickle([](const glm::uvec3& a) {
		    return UVec3PickleTuple(a.x, a.y, a.z);
		},
	    [](const UVec3PickleTuple& t) {
			return glm::uvec3(std::get<0>(t), std::get<1>(t), std::get<2>(t));
		}))
        .def("__repr__",
            [](const glm::uvec3& a) {
                return "<glm.uvec3 (" + std::to_string(a.x) + ", " + std::to_string(a.y) + ", " + std::to_string(a.z) + ")>";
            });

    py::class_<glm::vec3>(m, "vec3")
        .def(py::init<float, float, float>())
        .def_readwrite("x", &glm::vec3::x)
        .def_readwrite("y", &glm::vec3::y)
        .def_readwrite("z", &glm::vec3::z)
        .def(py::self + py::self)
        .def(py::self += py::self)
        .def(py::self - py::self)
        .def(py::self -= py::self)
        .def(py::self * py::self)
        .def(py::self *= py::self)
        .def(py::self / py::self)
        .def(py::self /= py::self)
        .def(py::self == py::self)
        .def(-py::self)
        .def("__mul__",
            [](const glm::vec3& a, float scalar) {
                return a * scalar;
        })
        .def("__rmul__",
            [](const glm::vec3& a, float scalar) {
                return a * scalar;
        })
        .def("__truediv__",
            [](const glm::vec3& a, float scalar) {
                return a / scalar;
        })
        .def("__rtruediv__",
            [](const glm::vec3& a, float scalar) {
                return a / scalar;
        })
        .def("__add__",
            [](const glm::vec3& a, float scalar) {
				return a + scalar;
	    })
        .def("__radd__",
			[](const glm::vec3& a, float scalar) {
				return a + scalar;
	    })
        .def("__sub__",
			[](const glm::vec3& a, float scalar) {
                return a - scalar;
        })
        .def("__rsub__",
            [](const glm::vec3& a, float scalar) {
				return a - scalar;
		})
		.def(py::pickle([](const glm::vec3& a) {
		    return Vec3PickleTuple(a.x, a.y, a.z);
		},
		[](const Vec3PickleTuple& t) {
                return glm::vec3(std::get<0>(t), std::get<1>(t), std::get<2>(t));
	    }))
        .def("__repr__",
            [](const glm::vec3& a) {
                return "<glm.vec3 (" + std::to_string(a.x) + ", " + std::to_string(a.y) + ", " + std::to_string(a.z) + ")>";
        });

    py::class_<glm::uvec2>(m, "uvec2")
        .def(py::init<unsigned int, unsigned int>())
        .def_readwrite("x", &glm::uvec2::x)
        .def_readwrite("y", &glm::uvec2::y)
        .def(py::self + py::self)
        .def(py::self += py::self)
        .def(py::self - py::self)
        .def(py::self -= py::self)
        .def(py::self * py::self)
        .def(py::self *= py::self)
        .def(py::self / py::self)
        .def(py::self /= py::self)
        .def(py::self == py::self)
        .def(-py::self)
        .def("__mul__",
            [](const glm::uvec2& a, unsigned int scalar) {
                return a * scalar;
            })
        .def("__rmul__",
            [](const glm::uvec2& a, unsigned int scalar) {
                return a * scalar;
            })
        .def("__truediv__",
            [](const glm::uvec2& a, unsigned int scalar) {
                return a / scalar;
            })
        .def("__rtruediv__",
            [](const glm::uvec2& a, unsigned int scalar) {
                return a / scalar;
            })
        .def("__add__",
            [](const glm::uvec2& a, unsigned int scalar) {
                return a + scalar;
            })
        .def("__radd__",
            [](const glm::uvec2& a, unsigned int scalar) {
                return a + scalar;
            })
        .def("__sub__",
            [](const glm::uvec2& a, unsigned int scalar) {
                return a - scalar;
            })
        .def("__rsub__",
            [](const glm::uvec2& a, unsigned int scalar) {
                return a - scalar;
            })
		.def(py::pickle([](const glm::uvec2& a) {
		    return UVec2PickleTuple(a.x, a.y);
		},
		[](const UVec2PickleTuple& t) {
			return glm::uvec2(std::get<0>(t), std::get<1>(t));
		}))
        .def("__repr__",
            [](const glm::uvec2& a) {
                return "<glm.uvec2 (" + std::to_string(a.x) + ", " + std::to_string(a.y) + ")>";
            });

    py::class_<glm::vec2>(m, "vec2")
        .def(py::init<float, float>())
        .def_readwrite("x", &glm::vec2::x)
        .def_readwrite("y", &glm::vec2::y)
        .def(py::self + py::self)
        .def(py::self += py::self)
        .def(py::self - py::self)
        .def(py::self -= py::self)
        .def(py::self * py::self)
        .def(py::self *= py::self)
        .def(py::self / py::self)
        .def(py::self /= py::self)
        .def(py::self == py::self)
        .def(-py::self)
        .def("__mul__",
            [](const glm::vec2& a, float scalar) {
                return a * scalar;
            })
        .def("__rmul__",
            [](const glm::vec2& a, float scalar) {
                return a * scalar;
            })
        .def("__truediv__",
            [](const glm::vec2& a, float scalar) {
                return a / scalar;
            })
        .def("__rtruediv__",
            [](const glm::vec2& a, float scalar) {
                return a / scalar;
            })
        .def("__add__",
            [](const glm::vec2& a, float scalar) {
                return a + scalar;
            })
        .def("__radd__",
            [](const glm::vec2& a, float scalar) {
                return a + scalar;
            })
        .def("__sub__",
            [](const glm::vec2& a, float scalar) {
                return a - scalar;
            })
        .def("__rsub__",
            [](const glm::vec2& a, float scalar) {
                return a - scalar;
            })
		.def(py::pickle([](const glm::vec2& a) {
		    return Vec2PickleTuple(a.x, a.y);
	    },
		[](const Vec2PickleTuple& t) {
		    return glm::vec2(std::get<0>(t), std::get<1>(t));
	    }))
        .def("__repr__",
            [](const glm::vec2& a) {
                return "<glm.vec2 (" + std::to_string(a.x) + ", " + std::to_string(a.y) + ")>";
            });

    py::class_<filed_types::v1::RadiationFieldMetadataHeader::Simulation::XRayTube>(m, "RadiationFieldXRayTubeMetadataV1")
		.def(py::init<const glm::vec3&, const glm::vec3&, float, const std::string&>(), py::arg("radiation_direction"), py::arg("radiation_origin"), py::arg("max_energy_eV"), py::arg("tube_id"))
		.def_readwrite("radiation_direction", &filed_types::v1::RadiationFieldMetadataHeader::Simulation::XRayTube::radiation_direction)
		.def_readwrite("radiation_origin", &filed_types::v1::RadiationFieldMetadataHeader::Simulation::XRayTube::radiation_origin)
		.def_readwrite("max_energy_eV", &filed_types::v1::RadiationFieldMetadataHeader::Simulation::XRayTube::max_energy_eV)
		.def_property("tube_id",
            [](filed_types::v1::RadiationFieldMetadataHeader::Simulation::XRayTube& self) -> std::string {
                return std::string(self.tube_id);
            },
            [](filed_types::v1::RadiationFieldMetadataHeader::Simulation::XRayTube& self, const std::string& s) {
                strncpy(self.tube_id, s.c_str(), std::min(sizeof(self.tube_id), s.length()));
            }
        );

    py::class_<filed_types::v1::RadiationFieldMetadataHeader::Simulation>(m, "RadiationFieldSimulationMetadataV1")
        .def(py::init<size_t, const std::string&, const std::string&, const filed_types::v1::RadiationFieldMetadataHeader::Simulation::XRayTube&>(), py::arg("primary_particle_count"), py::arg("geometry"), py::arg("physics_list"), py::arg("tube"))
		.def_readwrite("primary_particle_count", &filed_types::v1::RadiationFieldMetadataHeader::Simulation::primary_particle_count)
        .def_property("geometry",
            [](filed_types::v1::RadiationFieldMetadataHeader::Simulation& self) -> std::string {
                return std::string(self.geometry);
            },
            [](filed_types::v1::RadiationFieldMetadataHeader::Simulation& self, const std::string& s) {
                strncpy(self.geometry, s.c_str(), std::min(sizeof(self.geometry), s.length()));
            }
        ).def_property("physics_list",
            [](filed_types::v1::RadiationFieldMetadataHeader::Simulation& self) -> std::string {
                return std::string(self.physics_list);
            },
            [](filed_types::v1::RadiationFieldMetadataHeader::Simulation& self, const std::string& s) {
                strncpy(self.physics_list, s.c_str(), std::min(sizeof(self.physics_list), s.length()));
            }
        )
		.def(py::pickle([](filed_types::v1::RadiationFieldMetadataHeader::Simulation& self) {
		    return MetadataHeaderSimulationPickleTuple(
			    self.primary_particle_count,
			    std::string(self.geometry),
			    std::string(self.physics_list),
			    std::tuple(
				    self.tube.max_energy_eV,
				    std::tuple(
					    self.tube.radiation_direction.x,
					    self.tube.radiation_direction.y,
					    self.tube.radiation_direction.z
				    ),
				    std::tuple(
					    self.tube.radiation_origin.x,
					    self.tube.radiation_origin.y,
					    self.tube.radiation_origin.z
				    ),
				    std::string(self.tube.tube_id)
			    )
		    );
		},
			[](const MetadataHeaderSimulationPickleTuple& t) {
                filed_types::v1::RadiationFieldMetadataHeader::Simulation simulation;
				simulation.primary_particle_count = std::get<0>(t);
				strncpy(simulation.geometry, std::get<1>(t).c_str(), sizeof(simulation.geometry));
				strncpy(simulation.physics_list, std::get<2>(t).c_str(), sizeof(simulation.physics_list));
				auto tube = std::get<3>(t);
				simulation.tube.max_energy_eV = std::get<0>(tube);
				simulation.tube.radiation_direction.x = std::get<0>(std::get<1>(tube));
				simulation.tube.radiation_direction.y = std::get<1>(std::get<1>(tube));
				simulation.tube.radiation_direction.z = std::get<2>(std::get<1>(tube));
				simulation.tube.radiation_origin.x = std::get<0>(std::get<2>(tube));
				simulation.tube.radiation_origin.y = std::get<1>(std::get<2>(tube));
				simulation.tube.radiation_origin.z = std::get<2>(std::get<2>(tube));
				strncpy(simulation.tube.tube_id, std::get<3>(tube).c_str(), sizeof(simulation.tube.tube_id));
				return simulation;
		}))
        .def_readwrite("tube", &filed_types::v1::RadiationFieldMetadataHeader::Simulation::tube);

    py::class_<filed_types::v1::RadiationFieldMetadataHeader::Software>(m, "RadiationFieldSoftwareMetadataV1")
		.def(py::init([](const std::string& name, const std::string& version, const std::string& repository, const std::string& commit, const std::string& doi = "") { return filed_types::v1::RadiationFieldMetadataHeader::Software(name, version, repository, commit, doi); }), py::arg("name"), py::arg("version"), py::arg("repository"), py::arg("commit"), py::arg("doi") = std::string(""))
        .def_property("name",
            [](filed_types::v1::RadiationFieldMetadataHeader::Software& self) -> std::string {
                return std::string(self.name);
            },
            [](filed_types::v1::RadiationFieldMetadataHeader::Software& self, const std::string& s) {
                strncpy(self.name, s.c_str(), std::min(sizeof(self.name), s.length()));
            }
        )
        .def_property("version",
            [](filed_types::v1::RadiationFieldMetadataHeader::Software& self) -> std::string {
                return std::string(self.version);
            },
            [](filed_types::v1::RadiationFieldMetadataHeader::Software& self, const std::string& s) {
                strncpy(self.version, s.c_str(), std::min(sizeof(self.version), s.length()));
            }
        )
        .def_property("repository",
            [](filed_types::v1::RadiationFieldMetadataHeader::Software& self) -> std::string {
                return std::string(self.repository);
            },
            [](filed_types::v1::RadiationFieldMetadataHeader::Software& self, const std::string& s) {
                strncpy(self.repository, s.c_str(), std::min(sizeof(self.repository), s.length()));
            }
        )
        .def_property("commit",
            [](filed_types::v1::RadiationFieldMetadataHeader::Software& self) -> std::string {
                return std::string(self.commit);
            },
            [](filed_types::v1::RadiationFieldMetadataHeader::Software& self, const std::string& s) {
                strncpy(self.commit, s.c_str(), std::min(sizeof(self.commit), s.length()));
            }
        )
		.def(py::pickle([](filed_types::v1::RadiationFieldMetadataHeader::Software& self) {
		    return MetadataHeaderSoftwarePickleTuple(
			    std::tuple(
				    std::string(self.name),
				    std::string(self.version),
				    std::string(self.repository),
				    std::string(self.commit),
				    std::string(self.doi)
			    )
		    );
		},
			[](const MetadataHeaderSoftwarePickleTuple& t) {
                filed_types::v1::RadiationFieldMetadataHeader::Software software;
				strncpy(software.name, std::get<0>(t).c_str(), std::min(sizeof(software.name), std::get<0>(t).length()));
				strncpy(software.version, std::get<1>(t).c_str(), std::min(sizeof(software.version), std::get<1>(t).length()));
				strncpy(software.repository, std::get<2>(t).c_str(), std::min(sizeof(software.repository), std::get<2>(t).length()));
				strncpy(software.commit, std::get<3>(t).c_str(), std::min(sizeof(software.commit), std::get<3>(t).length()));
				strncpy(software.doi, std::get<4>(t).c_str(), std::min(sizeof(software.doi), std::get<4>(t).length()));
				return software;
	    }))
        .def_property("doi",
            [](filed_types::v1::RadiationFieldMetadataHeader::Software& self) -> std::string {
                return std::string(self.doi);
            },
            [](filed_types::v1::RadiationFieldMetadataHeader::Software& self, const std::string& s) {
                strncpy(self.doi, s.c_str(), std::min(sizeof(self.doi), s.length()));
            }
        );

    py::class_<filed_types::v1::RadiationFieldMetadataHeader>(m, "RadiationFieldMetadataHeaderV1")
		.def(py::init<filed_types::v1::RadiationFieldMetadataHeader::Simulation, filed_types::v1::RadiationFieldMetadataHeader::Software>(), py::arg("simulation"), py::arg("software"))
		.def_readwrite("simulation", &filed_types::v1::RadiationFieldMetadataHeader::simulation)
        .def_readwrite("software", &filed_types::v1::RadiationFieldMetadataHeader::software)
        .def(py::pickle([](filed_types::v1::RadiationFieldMetadataHeader& header) {
		    return MetadataHeaderPickleTuple(
				std::tuple(
                    header.simulation.primary_particle_count,
                    std::string(header.simulation.geometry),
                    std::string(header.simulation.physics_list),
                    std::tuple(
                        header.simulation.tube.max_energy_eV,
                        std::tuple(
                            header.simulation.tube.radiation_direction.x,
                            header.simulation.tube.radiation_direction.y,
                            header.simulation.tube.radiation_direction.z
                        ),
                        std::tuple(
                            header.simulation.tube.radiation_origin.x,
                            header.simulation.tube.radiation_origin.y,
                            header.simulation.tube.radiation_origin.z
                        ),
						std::string(header.simulation.tube.tube_id)
                    )
                ),
                std::tuple(
                    std::string(header.software.name),
                    std::string(header.software.version),
                    std::string(header.software.repository),
                    std::string(header.software.commit),
                    std::string(header.software.doi)
                )
            );
        },
		[](const MetadataHeaderPickleTuple& t) {
            filed_types::v1::RadiationFieldMetadataHeader header;
		    auto simulation = std::get<0>(t);
		    auto software = std::get<1>(t);
		    header.simulation.primary_particle_count = std::get<0>(simulation);
		    strncpy(header.simulation.geometry, std::get<1>(simulation).c_str(), sizeof(header.simulation.geometry));
		    strncpy(header.simulation.physics_list, std::get<2>(simulation).c_str(), sizeof(header.simulation.physics_list));
            auto tube = std::get<3>(simulation);
		    header.simulation.tube.max_energy_eV = std::get<0>(tube);
		    header.simulation.tube.radiation_direction.x = std::get<0>(std::get<1>(tube));
			header.simulation.tube.radiation_direction.y = std::get<1>(std::get<1>(tube));
			header.simulation.tube.radiation_direction.z = std::get<2>(std::get<1>(tube));
			header.simulation.tube.radiation_origin.x = std::get<0>(std::get<2>(tube));
			header.simulation.tube.radiation_origin.y = std::get<1>(std::get<2>(tube));
			header.simulation.tube.radiation_origin.z = std::get<2>(std::get<2>(tube));
		    strncpy(header.simulation.tube.tube_id, std::get<3>(tube).c_str(), sizeof(header.simulation.tube.tube_id));
		    strncpy(header.software.name, std::get<0>(software).c_str(), sizeof(header.software.name));
		    strncpy(header.software.version, std::get<1>(software).c_str(), sizeof(header.software.version));
		    strncpy(header.software.repository, std::get<2>(software).c_str(), sizeof(header.software.repository));
		    strncpy(header.software.commit, std::get<3>(software).c_str(), sizeof(header.software.commit));
		    strncpy(header.software.doi, std::get<4>(software).c_str(), sizeof(header.software.doi));
            return header;
	    }));

    py::class_<IVoxel, std::shared_ptr<IVoxel>>(m, "Voxel")
		.def("__repr__",
			[](const IVoxel& a) {
				return "<radfiled3d.IVoxel>";
			});

    py::class_<storage::RadiationFieldMetadata, std::shared_ptr<storage::RadiationFieldMetadata>>(m, "RadiationFieldMetadata");

    // Looks up a dynamic metadata entry and reports a missing key honestly. A bare
    // map::at() used to surface as "OutOfRange: map::at", which says nothing about
    // which key was missing or what is actually stored.
    auto dynamic_metadata_entry = [](storage::v1::RadiationFieldMetadata& self, const std::string& key) -> IVoxel* {
        const std::map<std::string, IVoxel*> entries = self.get_dynamic_metadata();
        const auto found = entries.find(key);
        if (found == entries.end())
            throw py::key_error("No dynamic metadata named '" + key + "'. Available keys: " + self.describe_dynamic_metadata_keys());
        return found->second;
    };

    py::class_<storage::v1::RadiationFieldMetadata, std::shared_ptr<storage::v1::RadiationFieldMetadata>, storage::RadiationFieldMetadata>(m, "RadiationFieldMetadataV1")
        .def(py::init<storage::filed_types::v1::RadiationFieldMetadataHeader::Simulation, storage::filed_types::v1::RadiationFieldMetadataHeader::Software>(), py::arg("simulation"), py::arg("software"))
        .def("get_header", &storage::v1::RadiationFieldMetadata::get_header)
        .def("set_header", &storage::v1::RadiationFieldMetadata::set_header)
        .def("get_dynamic_metadata", [dynamic_metadata_entry](storage::v1::RadiationFieldMetadata& self, const std::string& key) {
            IVoxel* voxel = dynamic_metadata_entry(self, key);
            return VOXEL_REFERENCE(voxel);
        }, py::arg("key"), py::return_value_policy::reference, py::keep_alive<0, 1>())
        .def("get_dynamic_metadata_keys", &storage::v1::RadiationFieldMetadata::get_dynamic_metadata_keys)
        .def("add_dynamic_histogram_metadata", [dynamic_metadata_entry](storage::v1::RadiationFieldMetadata& self, const std::string& key, size_t bins, float bin_width) {
            self.set_dynamic_custom_metadata<radfiled3d::HistogramVoxel<float>>(key, radfiled3d::HistogramVoxel<float>(bins, bin_width, nullptr));
			IVoxel* voxel = dynamic_metadata_entry(self, key);
            return VOXEL_REFERENCE(voxel);
		}, py::arg("key"), py::arg("bins"), py::arg("bin_width"), py::return_value_policy::reference, py::keep_alive<0, 1>())
        .def("add_dynamic_metadata", [dynamic_metadata_entry](storage::v1::RadiationFieldMetadata& self, const std::string& key, typing::DType dtype) {
            switch (dtype) {
		    case typing::DType::Float:
		        self.add_dynamic_metadata<float>(key, 0.f);
                break;
			case typing::DType::UInt32:
				self.add_dynamic_metadata<uint32_t>(key, 0u);
				break;
            case typing::DType::Int:
				self.add_dynamic_metadata<int>(key, 0);
				break;
			case typing::DType::UInt64:
				self.add_dynamic_metadata<uint64_t>(key, 0ull);
				break;
			case typing::DType::Int64:
				self.add_dynamic_metadata<int64_t>(key, 0LL);
				break;
            case typing::DType::Char:
				self.add_dynamic_metadata<int8_t>(key, 0);
                break;
            case typing::DType::Byte:
                self.add_dynamic_metadata<uint8_t>(key, 0);
                break;
            case typing::DType::Double:
				self.add_dynamic_metadata<double>(key, 0.0);
				break;
			case typing::DType::Vec2:
				self.add_dynamic_metadata<glm::vec2>(key, glm::vec2(0.f, 0.f));
                break;
			case typing::DType::Vec3:
				self.add_dynamic_metadata<glm::vec3>(key, glm::vec3(0.f, 0.f, 0.f));
                break;
			case typing::DType::Vec4:
				self.add_dynamic_metadata<glm::vec4>(key, glm::vec4(0.f, 0.f, 0.f, 0.f));
                break;
            case typing::DType::Hist:
				throw py::value_error("Histograms are not supported by this method please use the explicit histogram metadata method.");
            }

            IVoxel* voxel = dynamic_metadata_entry(self, key);
            return VOXEL_REFERENCE(voxel);
        }, py::arg("key"), py::arg("dtype"), py::return_value_policy::reference, py::keep_alive<0, 1>());

    // TODO: SWITCH TO USING DECLARE_SCALAR_VOXEL(...) makro

    DECLARE_SCALAR_VOXEL(m, float, "Float32Voxel", IVoxel);
    DECLARE_OWNING_SCALAR_VOXEL(m, float, "OwningFloat32Voxel", ScalarVoxel<float>);

    // encapsulate_voxel() already maps DType::Double to ScalarVoxel<double>; without these
    // registrations that cast fell back to the bare Voxel base, so get_voxel() on a FLOAT64
    // layer returned an object without get_data().
    DECLARE_SCALAR_VOXEL(m, double, "Float64Voxel", IVoxel);
    DECLARE_OWNING_SCALAR_VOXEL(m, double, "OwningFloat64Voxel", ScalarVoxel<double>);

#if RADFILED3D_HAS_FLOAT16
    // Half precision has no Python scalar and no std::to_string/pybind arg-caster, so it is
    // exposed through float on the Python side while staying fp16 in the underlying buffer.
    py::class_<ScalarVoxel<radfiled3d::typing::float16>, std::shared_ptr<ScalarVoxel<radfiled3d::typing::float16>>, IVoxel>(m, "Float16Voxel")
        .def("get_data", [](const ScalarVoxel<radfiled3d::typing::float16>& v) { return (float)v.get_data(); })
        .def("set_data", [](ScalarVoxel<radfiled3d::typing::float16>& v, float value) { v = (radfiled3d::typing::float16)value; })
        .def("__repr__", [](const ScalarVoxel<radfiled3d::typing::float16>& a) {
            return "<radfiled3d.Float16Voxel (" + std::to_string((float)a.get_data()) + ")>";
        });
    py::class_<OwningScalarVoxel<radfiled3d::typing::float16>, std::shared_ptr<OwningScalarVoxel<radfiled3d::typing::float16>>, ScalarVoxel<radfiled3d::typing::float16>>(m, "OwningFloat16Voxel")
        .def("get_data", [](const OwningScalarVoxel<radfiled3d::typing::float16>& v) { return (float)v.get_data(); })
        .def("set_data", [](OwningScalarVoxel<radfiled3d::typing::float16>& v, float value) { radfiled3d::typing::float16 h = (radfiled3d::typing::float16)value; v.set_data(&h); })
        .def("__repr__", [](const OwningScalarVoxel<radfiled3d::typing::float16>& a) {
            return "<radfiled3d.OwningFloat16Voxel (" + std::to_string((float)a.get_data()) + ")>";
        });
#endif

#if RADFILED3D_HAS_64BIT
	DECLARE_SCALAR_VOXEL(m, uint64_t, "UInt64Voxel", IVoxel);
	DECLARE_OWNING_SCALAR_VOXEL(m, uint64_t, "OwningUInt64Voxel", ScalarVoxel<uint64_t>);
#endif

	DECLARE_SCALAR_VOXEL(m, uint32_t, "UInt32Voxel", IVoxel);
	DECLARE_OWNING_SCALAR_VOXEL(m, uint32_t, "OwningUInt32Voxel", ScalarVoxel<uint32_t>);

    // DType::Char == signed 8-bit; int8_t instead of plain char (unsigned on ARM).
    DECLARE_SCALAR_VOXEL(m, int8_t, "SCharVoxel", IVoxel);
    DECLARE_OWNING_SCALAR_VOXEL(m, int8_t, "OwningSCharVoxel", ScalarVoxel<int8_t>);

    DECLARE_SCALAR_VOXEL(m, uint8_t, "ByteVoxel", IVoxel);
    DECLARE_OWNING_SCALAR_VOXEL(m, uint8_t, "OwningByteVoxel", ScalarVoxel<uint8_t>);

	DECLARE_SCALAR_VOXEL(m, int, "Int32Voxel", IVoxel);
	DECLARE_OWNING_SCALAR_VOXEL(m, int, "OwningInt32Voxel", ScalarVoxel<int>);

	// int64_t is exactly 64 bits wherever it exists and is distinct from every other
	// registered scalar, so this is unconditional: gating it on __x86_64__ left the class
	// missing on Apple silicon, where importing radfiled3d then failed outright.
	DECLARE_SCALAR_VOXEL(m, int64_t, "Int64Voxel", IVoxel);
	DECLARE_OWNING_SCALAR_VOXEL(m, int64_t, "OwningInt64Voxel", ScalarVoxel<int64_t>);

    py::class_<ScalarVoxel<glm::vec2>, std::shared_ptr<ScalarVoxel<glm::vec2>>, IVoxel>(m, "Vec2Voxel")
        .def("get_data", &ScalarVoxel<glm::vec2>::get_data, py::return_value_policy::reference_internal)
        .def("set_data", [](ScalarVoxel<glm::vec2>& v, const glm::vec2& value) {
            v = value;
        })
        .def(py::self == py::self)
        .def(py::self /= py::self)
        .def(py::self *= py::self)
        .def(py::self += py::self)
        .def(py::self -= py::self)
        .def("__repr__",
            [](const ScalarVoxel<glm::vec2>& a) {
                return "<radfiled3d.Vec2Voxel (" + std::to_string(a.get_data().x) + ", " + std::to_string(a.get_data().y) + ")>";
            }
        );

	py::class_<OwningScalarVoxel<glm::vec2>, std::shared_ptr<OwningScalarVoxel<glm::vec2>>, ScalarVoxel<glm::vec2>>(m, "OwningVec2Voxel")
		.def("get_data", &OwningScalarVoxel<glm::vec2>::get_data, py::return_value_policy::reference_internal)
		.def("set_data", &OwningScalarVoxel<glm::vec2>::set_data)
		.def(py::self == py::self)
		.def(py::self /= py::self)
		.def(py::self *= py::self)
		.def(py::self += py::self)
		.def(py::self -= py::self)
		.def("__repr__",
			[](const OwningScalarVoxel<glm::vec2>& a) {
				return "<radfiled3d.OwningVec2Voxel (" + std::to_string(a.get_data().x) + ", " + std::to_string(a.get_data().y) + ")>";
			}
		);

    py::class_<ScalarVoxel<glm::vec3>, std::shared_ptr<ScalarVoxel<glm::vec3>>, IVoxel>(m, "Vec3Voxel")
        .def("get_data", &ScalarVoxel<glm::vec3>::get_data, py::return_value_policy::reference_internal)
        .def("set_data", [](ScalarVoxel<glm::vec3>& v, const glm::vec3& value) {
            v = value;
        })
        .def(py::self == py::self)
        .def(py::self /= py::self)
        .def(py::self *= py::self)
        .def(py::self += py::self)
        .def(py::self -= py::self)
        .def("__repr__",
            [](const ScalarVoxel<glm::vec3>& a) {
                return "<radfiled3d.Vec3Voxel (" + std::to_string(a.get_data().x) + ", " + std::to_string(a.get_data().y) + ", " + std::to_string(a.get_data().z) + ")>";
            }
        );

	py::class_<OwningScalarVoxel<glm::vec3>, std::shared_ptr<OwningScalarVoxel<glm::vec3>>, ScalarVoxel<glm::vec3>>(m, "OwningVec3Voxel")
		.def("get_data", &OwningScalarVoxel<glm::vec3>::get_data, py::return_value_policy::reference_internal)
		.def("set_data", &OwningScalarVoxel<glm::vec3>::set_data)
		.def(py::self == py::self)
		.def(py::self /= py::self)
		.def(py::self *= py::self)
		.def(py::self += py::self)
		.def(py::self -= py::self)
		.def("__repr__",
			[](const OwningScalarVoxel<glm::vec3>& a) {
				return "<radfiled3d.OwningVec3Voxel (" + std::to_string(a.get_data().x) + ", " + std::to_string(a.get_data().y) + ", " + std::to_string(a.get_data().z) + ")>";
			}
		);

    py::class_<ScalarVoxel<glm::vec4>, std::shared_ptr<ScalarVoxel<glm::vec4>>, IVoxel>(m, "Vec4Voxel")
        .def("get_data", &ScalarVoxel<glm::vec4>::get_data, py::return_value_policy::reference_internal)
        .def("set_data", [](ScalarVoxel<glm::vec4>& v, const glm::vec4& value) {
            v = value;
        })
        .def(py::self == py::self)
        .def(py::self /= py::self)
        .def(py::self *= py::self)
        .def(py::self += py::self)
        .def(py::self -= py::self)
        .def("__repr__",
            [](const ScalarVoxel<glm::vec4>& a) {
                return "<radfiled3d.Vec4Voxel (" + std::to_string(a.get_data().x) + ", " + std::to_string(a.get_data().y) + ", " + std::to_string(a.get_data().z) + ", " + std::to_string(a.get_data().w) + ")>";
            }
        );

	py::class_<OwningScalarVoxel<glm::vec4>, std::shared_ptr<OwningScalarVoxel<glm::vec4>>, ScalarVoxel<glm::vec4>>(m, "OwningVec4Voxel")
		.def("get_data", &OwningScalarVoxel<glm::vec4>::get_data, py::return_value_policy::reference_internal)
		.def("set_data", &OwningScalarVoxel<glm::vec4>::set_data)
		.def(py::self == py::self)
		.def(py::self /= py::self)
		.def(py::self *= py::self)
		.def(py::self += py::self)
		.def(py::self -= py::self)
		.def("__repr__",
			[](const OwningScalarVoxel<glm::vec4>& a) {
				return "<radfiled3d.OwningVec4Voxel (" + std::to_string(a.get_data().x) + ", " + std::to_string(a.get_data().y) + ", " + std::to_string(a.get_data().z) + ", " + std::to_string(a.get_data().w) + ")>";
			}
		);

    py::class_<HistogramVoxel<float>, std::shared_ptr<HistogramVoxel<float>>, IVoxel>(m, "HistogramVoxel")
        .def("get_histogram_bin_width", &HistogramVoxel<float>::get_histogram_bin_width)
        .def("get_bins", &HistogramVoxel<float>::get_bins)
        .def("get_histogram", [](const HistogramVoxel<float>& a) {
            auto histogram = a.get_histogram();
            py::object cap = py::cast(&a, py::return_value_policy::reference);
            return py::array_t<float>(
                { static_cast<size_t>(histogram.size()) },
                { sizeof(float) },
                histogram.data(),
                cap
            );
        }, py::return_value_policy::reference)
        .def("get_data", [](const HistogramVoxel<float>& a) {
            auto histogram = a.get_histogram();
            py::object cap = py::cast(&a, py::return_value_policy::reference);
            return py::array_t<float>(
                { static_cast<size_t>(histogram.size()) },
                { sizeof(float) },
                histogram.data(),
                cap
            );
        }, py::return_value_policy::reference)
        .def("add_value", &HistogramVoxel<float>::add_value)
        .def("normalize", &HistogramVoxel<float>::normalize)
        .def(py::self == py::self)
        .def("__repr__",
            [](const HistogramVoxel<float>& a) {
                const size_t bins = a.get_bins();
                const float bin_width = a.get_histogram_bin_width();
                return "<radfiled3d.HistogramVoxel<float> (" + std::to_string(bins) + "bins @ " + std::to_string(bin_width) + " width" + ")>";
            }
        );

	py::class_<OwningHistogramVoxel<float>, std::shared_ptr<OwningHistogramVoxel<float>>, HistogramVoxel<float>>(m, "OwningHistogramVoxel")
		.def("get_histogram_bin_width", &OwningHistogramVoxel<float>::get_histogram_bin_width)
		.def("get_bins", &OwningHistogramVoxel<float>::get_bins)
		.def("get_histogram", [](const OwningHistogramVoxel<float>& a) {
		    auto histogram = a.get_histogram();
		    py::object cap = py::cast(&a, py::return_value_policy::reference);
		    return py::array_t<float>(
			    { static_cast<size_t>(histogram.size()) },
			    { sizeof(float) },
			    histogram.data(),
			    cap
		    );
		}, py::return_value_policy::reference)
        .def("get_data", [](const OwningHistogramVoxel<float>& a) {
            auto histogram = a.get_histogram();
            py::object cap = py::cast(&a, py::return_value_policy::reference);
            return py::array_t<float>(
                { static_cast<size_t>(histogram.size()) },
                { sizeof(float) },
                histogram.data(),
                cap
            );
        }, py::return_value_policy::reference)
		.def("add_value", &OwningHistogramVoxel<float>::add_value)
		.def("normalize", &OwningHistogramVoxel<float>::normalize)
		.def(py::self == py::self)
		.def("__repr__",
			[](const OwningHistogramVoxel<float>& a) {
				const size_t bins = a.get_bins();
				const float bin_width = a.get_histogram_bin_width();
				return "<radfiled3d.OwningHistogramVoxel<float> (" + std::to_string(bins) + "bins @ " + std::to_string(bin_width) + " width" + ")>";
			}
		);

    py::class_<AngularResolvedVoxel<float>, std::shared_ptr<AngularResolvedVoxel<float>>, ScalarVoxel<float>>(m, "AngularResolvedVoxel")
        .def("get_phi_segments", &AngularResolvedVoxel<float>::get_phi_segments)
        .def("get_theta_segments", &AngularResolvedVoxel<float>::get_theta_segments)
        .def("get_total_segments", &AngularResolvedVoxel<float>::get_total_segments)
        .def("get_segments_data", [](const AngularResolvedVoxel<float>& a) {
            auto data = a.get_segments_data();
            py::object cap = py::cast(&a, py::return_value_policy::reference);
            return py::array_t<float>(
                { static_cast<size_t>(data.size()) },
                { sizeof(float) },
                data.data(),
                cap
            );
        }, py::return_value_policy::reference)
        .def("get_data", [](const AngularResolvedVoxel<float>& a) {
            auto data = a.get_segments_data();
            py::object cap = py::cast(&a, py::return_value_policy::reference);
            return py::array_t<float>(
                { a.get_theta_segments(), a.get_phi_segments() },
                { sizeof(float) * a.get_phi_segments(), sizeof(float) },
                data.data(),
                cap
            );
        }, py::return_value_policy::reference)
        .def("get_value", [](AngularResolvedVoxel<float>& self, size_t phi_idx, size_t theta_idx) { return self.get_value(phi_idx, theta_idx); }, py::arg("phi_idx"), py::arg("theta_idx"), py::return_value_policy::reference)
        .def("get_value_by_coord", [](AngularResolvedVoxel<float>& self, float phi, float theta) { return self.get_value_by_coord(phi, theta); }, py::arg("phi"), py::arg("theta"), py::return_value_policy::reference)
        .def("add_value", [](AngularResolvedVoxel<float>& self, float phi, float theta, float value) { self.add_value(phi, theta, value); }, py::arg("phi"), py::arg("theta"), py::arg("value") = 1.f)
        .def("clear", &AngularResolvedVoxel<float>::clear)
        .def(py::self == py::self)
        .def("__repr__",
            [](const AngularResolvedVoxel<float>& a) {
                return "<radfiled3d.AngularResolvedVoxel<float> (" + std::to_string(a.get_phi_segments()) + "phi x " + std::to_string(a.get_theta_segments()) + "theta)>";
            }
        );
        
    py::class_<OwningAngularResolvedVoxel<float>, std::shared_ptr<OwningAngularResolvedVoxel<float>>, AngularResolvedVoxel<float>>(m, "OwningAngularResolvedVoxel")
        .def(py::init<const glm::uvec2&>(), py::arg("segments"))
        .def("get_phi_segments", &OwningAngularResolvedVoxel<float>::get_phi_segments)
        .def("get_theta_segments", &OwningAngularResolvedVoxel<float>::get_theta_segments)
        .def("get_total_segments", &OwningAngularResolvedVoxel<float>::get_total_segments)
        .def("get_segments_data", [](const OwningAngularResolvedVoxel<float>& a) {
            auto data = a.get_segments_data();
            py::object cap = py::cast(&a, py::return_value_policy::reference);
            return py::array_t<float>(
                { static_cast<size_t>(data.size()) },
                { sizeof(float) },
                data.data(),
                cap
            );
        }, py::return_value_policy::reference)
        .def("get_data", [](const OwningAngularResolvedVoxel<float>& a) {
            auto data = a.get_segments_data();
            py::object cap = py::cast(&a, py::return_value_policy::reference);
            return py::array_t<float>(
                { a.get_theta_segments(), a.get_phi_segments() },
                { sizeof(float) * a.get_phi_segments(), sizeof(float) },
                data.data(),
                cap
            );
        }, py::return_value_policy::reference)
        .def("add_value", [](OwningAngularResolvedVoxel<float>& self, float phi, float theta, float value) { self.add_value(phi, theta, value); }, py::arg("phi"), py::arg("theta"), py::arg("value") = 1.f)
        .def("clear", &OwningAngularResolvedVoxel<float>::clear)
        .def(py::self == py::self)
        .def("__repr__",
            [](const OwningAngularResolvedVoxel<float>& a) {
                return "<radfiled3d.OwningAngularResolvedVoxel<float> (" + std::to_string(a.get_phi_segments()) + "phi x " + std::to_string(a.get_theta_segments()) + "theta)>";
            }
        );

    auto check_lobe = [](const VMFMixtureVoxel<float>& self, size_t k) {
        if (k >= self.get_lobes())
            throw py::index_error("Lobe index " + std::to_string(k) + " out of range for a mixture of " + std::to_string(self.get_lobes()) + " lobes");
    };

    py::class_<VMFMixtureVoxel<float>, std::shared_ptr<VMFMixtureVoxel<float>>, ScalarVoxel<float>>(m, "VMFMixtureVoxel")
        .def("get_lobes", &VMFMixtureVoxel<float>::get_lobes)
        .def("get_weight", [check_lobe](const VMFMixtureVoxel<float>& self, size_t k) { check_lobe(self, k); return self.get_weight(k); }, py::arg("k"))
        .def("get_mean", [check_lobe](const VMFMixtureVoxel<float>& self, size_t k) { check_lobe(self, k); return self.get_mean(k); }, py::arg("k"))
        .def("get_kappa", [check_lobe](const VMFMixtureVoxel<float>& self, size_t k) { check_lobe(self, k); return self.get_kappa(k); }, py::arg("k"))
        .def("set_lobe", [check_lobe](VMFMixtureVoxel<float>& self, size_t k, float weight, const glm::vec3& mean, float kappa) {
            check_lobe(self, k);
            self.set_lobe(k, weight, mean, kappa);
        }, py::arg("k"), py::arg("weight"), py::arg("mean"), py::arg("kappa"))
        .def("set_lobe", [check_lobe](VMFMixtureVoxel<float>& self, size_t k, float weight, const std::array<float, 3>& mean, float kappa) {
            check_lobe(self, k);
            self.set_lobe(k, weight, glm::vec3(mean[0], mean[1], mean[2]), kappa);
        }, py::arg("k"), py::arg("weight"), py::arg("mean"), py::arg("kappa"))
        .def("density", [](const VMFMixtureVoxel<float>& self, const glm::vec3& direction) { return self.density(direction); }, py::arg("direction"))
        .def("density", [](const VMFMixtureVoxel<float>& self, const std::array<float, 3>& direction) { return self.density(glm::vec3(direction[0], direction[1], direction[2])); }, py::arg("direction"))
        .def("get_lobes_data", [](const VMFMixtureVoxel<float>& a) {
            auto data = a.get_lobes_data();
            py::object cap = py::cast(&a, py::return_value_policy::reference);
            return py::array_t<float>(
                { static_cast<size_t>(data.size()) },
                { sizeof(float) },
                data.data(),
                cap
            );
        }, py::return_value_policy::reference)
        .def("get_data", [](const VMFMixtureVoxel<float>& a) {
            auto data = a.get_lobes_data();
            py::object cap = py::cast(&a, py::return_value_policy::reference);
            return py::array_t<float>(
                { static_cast<size_t>(a.get_lobes()), VMFMixtureVoxel<float>::values_per_lobe },
                { sizeof(float) * VMFMixtureVoxel<float>::values_per_lobe, sizeof(float) },
                data.data(),
                cap
            );
        }, py::return_value_policy::reference)
        .def("clear", &VMFMixtureVoxel<float>::clear)
        .def(py::self == py::self)
        .def_static("merge", [](const VMFMixtureVoxel<float>& a, double weight_a, const VMFMixtureVoxel<float>& b, double weight_b, VMFMixtureVoxel<float>& out) {
            VMFMixtureVoxel<float>::merge(a, weight_a, b, weight_b, out);
        }, py::arg("a"), py::arg("weight_a"), py::arg("b"), py::arg("weight_b"), py::arg("out"))
        .def("__repr__",
            [](const VMFMixtureVoxel<float>& a) {
                return "<radfiled3d.VMFMixtureVoxel<float> (" + std::to_string(a.get_lobes()) + " lobes)>";
            }
        );

    py::class_<OwningVMFMixtureVoxel<float>, std::shared_ptr<OwningVMFMixtureVoxel<float>>, VMFMixtureVoxel<float>>(m, "OwningVMFMixtureVoxel")
        .def(py::init<uint32_t>(), py::arg("lobes"))
        .def("__repr__",
            [](const OwningVMFMixtureVoxel<float>& a) {
                return "<radfiled3d.OwningVMFMixtureVoxel<float> (" + std::to_string(a.get_lobes()) + " lobes)>";
            }
        );

    py::enum_<GridTracerAlgorithm>(m, "GridTracerAlgorithm")
        .value("SAMPLING", GridTracerAlgorithm::SAMPLING)
		.value("BRESENHAM", GridTracerAlgorithm::BRESENHAM)
        .value("LINETRACING", GridTracerAlgorithm::LINETRACING);

    py::enum_<typing::FieldShape>(m, "FieldShape")
        .value("CONE", typing::FieldShape::Cone)
        .value("RECTANGLE", typing::FieldShape::Rectangle)
        .value("ELLIPSIS", typing::FieldShape::Ellipsis);

    py::enum_<typing::DType>(m, "DType")
        .value("FLOAT32", typing::DType::Float)
        .value("FLOAT64", typing::DType::Double)
        .value("INT32", typing::DType::Int)
        .value("SCHAR", typing::DType::Char)
        .value("VEC2", typing::DType::Vec2)
        .value("VEC3", typing::DType::Vec3)
        .value("VEC4", typing::DType::Vec4)
        .value("HISTOGRAM", typing::DType::Hist)
        .value("ANGULAR", typing::DType::AngularResolved)
        .value("UINT64", typing::DType::UInt64)
        .value("INT64", typing::DType::Int64)
        .value("UINT32", typing::DType::UInt32)
        .value("BYTE", typing::DType::Byte)
        .value("FLOAT16", typing::DType::Float16)
        .value("VMF_MIXTURE", typing::DType::VMFMixture);

    // Whether this build can actually use DType.FLOAT16 (depends on the compiler providing _Float16).
    m.attr("HAS_FLOAT16") = py::bool_(RADFILED3D_HAS_FLOAT16 != 0);

    py::enum_<FieldJoinMode>(m, "FieldJoinMode")
        .value("IDENTITY", FieldJoinMode::Identity)
        .value("ADD", FieldJoinMode::Add)
        .value("MEAN", FieldJoinMode::Mean)
        .value("SUBTRACT", FieldJoinMode::Subtract)
        .value("DIVIDE", FieldJoinMode::Divide)
        .value("MULTIPLY", FieldJoinMode::Multiply)
        .value("ADD_WEIGHTED", FieldJoinMode::AddWeighted);

    py::enum_<FieldType>(m, "FieldType")
        .value("CARTESIAN", FieldType::Cartesian)
        .value("POLAR", FieldType::Polar);

    py::enum_<FieldJoinCheckMode>(m, "FieldJoinCheckMode")
        .value("STRICT", FieldJoinCheckMode::Strict)
        .value("METADATA_SIMULATION_SIMILAR", FieldJoinCheckMode::MetadataSimulationSimilar)
        .value("METADATA_SOFTWARE_EQUAL", FieldJoinCheckMode::MetadataSoftwareEqual)
        .value("METADATA_SOFTWARE_SIMILAR", FieldJoinCheckMode::MetadataSoftwareSimilar)
        .value("FIELD_STRUCTURE_ONLY", FieldJoinCheckMode::FieldStructureOnly)
        .value("FIELD_UNITS_ONLY", FieldJoinCheckMode::FieldUnitsOnly)
        .value("NO_CHECKS", FieldJoinCheckMode::NoChecks);

    py::class_<VoxelBuffer, std::shared_ptr<VoxelBuffer>>(m, "VoxelBuffer")
        // Mapping interface over the layers: `"flux" in channel` and `channel["flux"]`.
        // Going through py::object dispatches to the concrete buffer's own
        // get_layer_as_ndarray, so this one definition serves grid and polar buffers.
        // Unlike channels, layers are never created implicitly: a layer needs a dtype
        // and a unit, which an item lookup cannot supply.
        .def("__contains__", [](const VoxelBuffer& self, const std::string& layer_name) {
            return self.has_layer(layer_name);
        }, py::arg("layer_name"))
        .def("__getitem__", [](py::object self, const std::string& layer_name) {
            if (!self.attr("has_layer")(layer_name).cast<bool>())
                throw py::key_error("Layer '" + layer_name + "' does not exist in this channel. Create it first with add_layer(name, unit, dtype).");
            return self.attr("get_layer_as_ndarray")(layer_name);
        }, py::arg("layer_name"))
        .def("get_voxel_count", &VoxelBuffer::get_voxel_count)
        .def("get_layers", &VoxelBuffer::get_layers)
		.def("has_layer", &VoxelBuffer::has_layer)
        .def("get_layer_unit", &VoxelBuffer::get_layer_unit)
        .def("get_statistical_error", &VoxelBuffer::get_statistical_error)
		.def("set_statistical_error", &VoxelBuffer::set_statistical_error)
        .def("get_layer_voxel_type", [](VoxelBuffer& self, const std::string& layer_name) {
            return self.get_voxel_flat<IVoxel>(layer_name, 0).get_type();
            })
        .def("add_layer", [](VoxelBuffer& self, const std::string& name, const std::string& unit, typing::DType dtype) {
            switch (dtype) {
                case typing::DType::Float:
                    self.add_layer<float>(name, 0.f, unit);
                    break;
                case typing::DType::Float16:
#if RADFILED3D_HAS_FLOAT16
                    self.add_layer<radfiled3d::typing::float16>(name, (radfiled3d::typing::float16)0.f, unit);
                    break;
#else
                    throw RadFiled3DError("RadFiled3D was built without float16 support (needs GCC >= 12 or a modern Clang). Rebuild with a newer toolset to use DType.FLOAT16.");
#endif
                case typing::DType::Double:
                    self.add_layer<double>(name, 0.0, unit);
                    break;
                case typing::DType::Int:
                    self.add_layer<int>(name, 0, unit);
                    break;
                case typing::DType::Char:
                    self.add_layer<int8_t>(name, 0, unit);
                    break;
                case typing::DType::Byte:
                    self.add_layer<uint8_t>(name, 0, unit);
                    break;
                case typing::DType::Vec3:
                    self.add_layer<glm::vec3>(name, glm::vec3(0.f), unit);
                    break;
                case typing::DType::Vec2:
                    self.add_layer<glm::vec2>(name, glm::vec2(0.f), unit);
                    break;
                case typing::DType::Vec4:
                    self.add_layer<glm::vec4>(name, glm::vec4(0.f), unit);
                    break;
                case typing::DType::UInt64:
                    self.add_layer<uint64_t>(name, 0, unit);
					break;
                case typing::DType::Int64:
                    self.add_layer<int64_t>(name, 0, unit);
					break;
				case typing::DType::UInt32:
					self.add_layer<unsigned long>(name, 0, unit);
					break;
                case typing::DType::Hist:
                    throw RadFiled3DError("For this special type of composite voxel layer, you need to call 'add_histogram_layer' to provide the additional information.");
                case typing::DType::AngularResolved:
                    throw RadFiled3DError("For this special type of composite voxel layer, you need to call 'add_spherical_layer' to provide the additional information.");
                case typing::DType::VMFMixture:
                    throw RadFiled3DError("For this special type of composite voxel layer, you need to call 'add_vmf_layer' to provide the additional information.");
                default:
                    throw RadFiled3DError("Unsupported voxel type: " + std::to_string(static_cast<int>(dtype)));
            }
            }, py::arg("name"), py::arg("unit"), py::arg("dtype"))
            .def("add_histogram_layer", [](VoxelBuffer& self, const std::string& name, size_t bins, float bin_width, const std::string& unit) {
                self.add_custom_layer<HistogramVoxel<float>>(name, HistogramVoxel<float>(bins, bin_width, nullptr), 0.f, unit);
            }, py::arg("name"), py::arg("bins"), py::arg("bin_width"), py::arg("unit"))
            .def("add_spherical_layer", [](VoxelBuffer& self, const std::string& name, size_t phi_segments, size_t theta_segments, const std::string& unit) {
                self.add_custom_layer<AngularResolvedVoxel<float>>(name, AngularResolvedVoxel<float>(glm::uvec2(phi_segments, theta_segments), nullptr), 0.f, unit);
            }, py::arg("name"), py::arg("phi_segments"), py::arg("theta_segments"), py::arg("unit"))
            .def("add_vmf_layer", [](VoxelBuffer& self, const std::string& name, uint32_t lobes, const std::string& unit) {
                self.add_custom_layer<VMFMixtureVoxel<float>>(name, VMFMixtureVoxel<float>(lobes, nullptr), 0.f, unit);
            }, py::arg("name"), py::arg("lobes"), py::arg("unit"));

        py::class_<VoxelGridBuffer, std::shared_ptr<VoxelGridBuffer>, VoxelBuffer>(m, "VoxelGridBuffer")
            .def("get_voxel_counts", &VoxelGridBuffer::get_voxel_counts)
            .def("get_voxel_dimensions", &VoxelGridBuffer::get_voxel_dimensions)
			.def("get_voxel_idx_by_coord", &VoxelGridBuffer::get_voxel_idx_by_coord)
			.def("get_voxel_idx", &VoxelGridBuffer::get_voxel_idx, py::arg("x"), py::arg("y"), py::arg("z"))
            .def("get_voxel_flat", [](VoxelGridBuffer& self, const std::string& layer_name, size_t idx) {
                const typing::DType type = typing::Helper::get_dtype(self.get_voxel_flat<IVoxel>(layer_name, 0).get_type());
                switch (type) {
                    case typing::DType::Float:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<float>>(layer_name, idx));
#if RADFILED3D_HAS_FLOAT16
                    case typing::DType::Float16:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<radfiled3d::typing::float16>>(layer_name, idx));
#endif
                    case typing::DType::Double:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<double>>(layer_name, idx));
                    case typing::DType::Int:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<int>>(layer_name, idx));
                    case typing::DType::Char:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<int8_t>>(layer_name, idx));
                    case typing::DType::Byte:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<uint8_t>>(layer_name, idx));
                    case typing::DType::Vec2:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<glm::vec2>>(layer_name, idx));
                    case typing::DType::Vec3:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<glm::vec3>>(layer_name, idx));
                    case typing::DType::Vec4:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<glm::vec4>>(layer_name, idx));
                    case typing::DType::Hist:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<HistogramVoxel<float>>(layer_name, idx));
                    case typing::DType::AngularResolved:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<AngularResolvedVoxel<float>>(layer_name, idx));
                    case typing::DType::VMFMixture:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<VMFMixtureVoxel<float>>(layer_name, idx));
                    case typing::DType::UInt64:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<uint64_t>>(layer_name, idx));
                    case typing::DType::Int64:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<int64_t>>(layer_name, idx));
                    case typing::DType::UInt32:
						return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<unsigned long>>(layer_name, idx));
                    default:
                        throw RadFiled3DError("Unsupported voxel type: " + std::to_string(static_cast<int>(type)));
                }
            }, py::arg("layer_name"), py::arg("idx"), py::return_value_policy::reference, py::keep_alive<0, 1>())
            .def("get_voxel", [](VoxelGridBuffer& self, const std::string& layer_name, size_t x, size_t y, size_t z) {
                const typing::DType type = typing::Helper::get_dtype(self.get_voxel_flat<IVoxel>(layer_name, 0).get_type());
                switch (type) {
                    case typing::DType::Float:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<float>>(layer_name, x, y, z));
#if RADFILED3D_HAS_FLOAT16
                    case typing::DType::Float16:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<radfiled3d::typing::float16>>(layer_name, x, y, z));
#endif
                    case typing::DType::Double:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<double>>(layer_name, x, y, z));
                    case typing::DType::Int:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<int>>(layer_name, x, y, z));
                    case typing::DType::Char:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<int8_t>>(layer_name, x, y, z));
                    case typing::DType::Byte:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<uint8_t>>(layer_name, x, y, z));
                    case typing::DType::Vec2:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<glm::vec2>>(layer_name, x, y, z));
                    case typing::DType::Vec3:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<glm::vec3>>(layer_name, x, y, z));
                    case typing::DType::Vec4:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<glm::vec4>>(layer_name, x, y, z));
                    case typing::DType::Hist:
                        return VOXEL_REFERENCE(&self.get_voxel<HistogramVoxel<float>>(layer_name, x, y, z));
                    case typing::DType::AngularResolved:
                        return VOXEL_REFERENCE(&self.get_voxel<AngularResolvedVoxel<float>>(layer_name, x, y, z));
                    case typing::DType::VMFMixture:
                        return VOXEL_REFERENCE(&self.get_voxel<VMFMixtureVoxel<float>>(layer_name, x, y, z));
                    case typing::DType::UInt64:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<uint64_t>>(layer_name, x, y, z));
                    case typing::DType::Int64:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<int64_t>>(layer_name, x, y, z));
                    case typing::DType::UInt32:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<unsigned long>>(layer_name, x, y, z));
                    default:
                        throw RadFiled3DError("Unsupported voxel type: " + std::to_string(static_cast<int>(type)));
                }
            }, py::return_value_policy::reference, py::keep_alive<0, 1>())
            .def("get_voxel_by_coord", [](VoxelGridBuffer& self, const std::string& layer_name, float x, float y, float z) {
                const typing::DType type = typing::Helper::get_dtype(self.get_voxel_flat<IVoxel>(layer_name, 0).get_type());
                switch (type) {
                    case typing::DType::Float:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<float>>(layer_name, x, y, z));
#if RADFILED3D_HAS_FLOAT16
                    case typing::DType::Float16:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<radfiled3d::typing::float16>>(layer_name, x, y, z));
#endif
                    case typing::DType::Double:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<double>>(layer_name, x, y, z));
                    case typing::DType::Int:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<int>>(layer_name, x, y, z));
                    case typing::DType::Char:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<int8_t>>(layer_name, x, y, z));
                    case typing::DType::Byte:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<uint8_t>>(layer_name, x, y, z));
                    case typing::DType::Vec2:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<glm::vec2>>(layer_name, x, y, z));
                    case typing::DType::Vec3:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<glm::vec3>>(layer_name, x, y, z));
                    case typing::DType::Vec4:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<glm::vec4>>(layer_name, x, y, z));
                    case typing::DType::Hist:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<HistogramVoxel<float>>(layer_name, x, y, z));
                    case typing::DType::AngularResolved:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<AngularResolvedVoxel<float>>(layer_name, x, y, z));
                    case typing::DType::VMFMixture:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<VMFMixtureVoxel<float>>(layer_name, x, y, z));
                    case typing::DType::UInt64:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<uint64_t>>(layer_name, x, y, z));
                    case typing::DType::Int64:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<int64_t>>(layer_name, x, y, z));
                    case typing::DType::UInt32:
						return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<unsigned long>>(layer_name, x, y, z));
                    default:
                        throw RadFiled3DError("Unsupported voxel type: " + std::to_string(static_cast<int>(type)));
                }
            }, py::return_value_policy::reference, py::keep_alive<0, 1>())
            .def("get_layer_as_ndarray", [](std::shared_ptr<VoxelGridBuffer>& self, const std::string& layer, bool copy) {
                try {
                    const auto& layer_info = self->get_voxel_flat<IVoxel>(layer, 0);
                    const typing::DType type = typing::Helper::get_dtype(layer_info.get_type());

                    switch (type) {
                        case typing::DType::Float:
							return create_py_array<float>(self->get_layer<float>(layer), self->get_voxel_counts(), self, copy);
#if RADFILED3D_HAS_FLOAT16
                        case typing::DType::Float16:
							return create_py_array<radfiled3d::typing::float16>(self->get_layer<radfiled3d::typing::float16>(layer), self->get_voxel_counts(), self, copy);
#endif
                        case typing::DType::Double:
							return create_py_array<double>(self->get_layer<double>(layer), self->get_voxel_counts(), self, copy);
                        case typing::DType::Int:
							return create_py_array<int>(self->get_layer<int>(layer), self->get_voxel_counts(), self, copy);
                        case typing::DType::Char:
							return create_py_array<int8_t>(self->get_layer<int8_t>(layer), self->get_voxel_counts(), self, copy);
                        case typing::DType::Byte:
                            return create_py_array<uint8_t>(self->get_layer<uint8_t>(layer), self->get_voxel_counts(), self, copy);
                        case typing::DType::UInt64:
							return create_py_array<uint64_t>(self->get_layer<uint64_t>(layer), self->get_voxel_counts(), self, copy);
                        case typing::DType::Int64:
							return create_py_array<int64_t>(self->get_layer<int64_t>(layer), self->get_voxel_counts(), self, copy);
                        case typing::DType::UInt32:
                            return create_py_array<unsigned long>(self->get_layer<unsigned long>(layer), self->get_voxel_counts(), self, copy);
                        case typing::DType::AngularResolved:
                        {
                            const auto& sph = self->get_voxel_flat<AngularResolvedVoxel<float>>(layer, 0);
                            const size_t phi = sph.get_phi_segments();
                            const size_t theta = sph.get_theta_segments();
                            const float* data = self->get_layer<float>(layer);
                            const auto vc = self->get_voxel_counts();
                            const std::array<size_t, 5> shape = { phi, theta, static_cast<size_t>(vc.x), static_cast<size_t>(vc.y), static_cast<size_t>(vc.z) };
                            const std::array<size_t, 5> strides = {
                                sizeof(float),
                                sizeof(float) * phi,
                                sizeof(float) * phi * theta,
                                sizeof(float) * phi * theta * vc.x,
                                sizeof(float) * phi * theta * vc.x * vc.y
                            };
                            if (copy) {
                                auto* buf = new float[phi * theta * vc.x * vc.y * vc.z];
                                memcpy(buf, data, phi * theta * vc.x * vc.y * vc.z * sizeof(float));
                                py::capsule free_buf(buf, [](void* p) { delete[] static_cast<float*>(p); });
                                return py::array(py::array_t<float>(shape, strides, buf, free_buf));
                            }
                            // Capsule owns a copy of the parent shared_ptr (see create_py_array_generic).
                            py::capsule cap(new std::shared_ptr<void>(self), [](void* p) {
                                delete static_cast<std::shared_ptr<void>*>(p);
                            });
                            return py::array(py::array_t<float>(shape, strides, data, cap));
                        }
                        case typing::DType::VMFMixture:
                            return create_vmf_py_array(self->get_layer<float>(layer), self->get_voxel_counts(), self->get_voxel_flat<VMFMixtureVoxel<float>>(layer, 0).get_lobes(), self, copy);
                    }

                    const size_t element_size = layer_info.get_bytes();
                    const float* data = self->get_layer<float>(layer);

                    return create_py_array_generic<float>(data, self->get_voxel_counts(), self, copy, element_size);
                }
				catch (const std::exception& e) {
					throw RadFiled3DError("Failed to get layer as ndarray: " + std::string(e.what()));
				}
            }, py::arg("layer"), py::arg("copy") = false)
            .def("__repr__", [](const VoxelGridBuffer& self) {
                auto voxel_dim = self.get_voxel_dimensions();
                auto voxel_count = self.get_voxel_counts();
                size_t mem_refs = PyMemoryManager::get_memory_references_count(&self);
                return "<radfiled3d.VoxelGridBuffer (" + std::to_string(voxel_dim.x) + " m, " + std::to_string(voxel_dim.y) + " m, " + std::to_string(voxel_dim.z) + " m) x (" + std::to_string(voxel_count.x) + ", " + std::to_string(voxel_count.y) + ", " + std::to_string(voxel_count.z) + ") numpy_refs: " + std::to_string(mem_refs) + ">";
            });

            py::class_<VoxelLayer, std::shared_ptr<VoxelLayer>>(m, "VoxelLayer")
                .def("get_voxel_flat", [](VoxelLayer& self, size_t idx) {
                    const typing::DType type = typing::Helper::get_dtype(self.get_voxel_flat<IVoxel>(0).get_type());
                    switch (type) {
                    case typing::DType::Float:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<float>>(idx));
#if RADFILED3D_HAS_FLOAT16
                    case typing::DType::Float16:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<radfiled3d::typing::float16>>(idx));
#endif
                    case typing::DType::Double:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<double>>(idx));
                    case typing::DType::Int:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<int>>(idx));
                    case typing::DType::Char:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<int8_t>>(idx));
                    case typing::DType::Byte:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<uint8_t>>(idx));
                    case typing::DType::Vec2:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<glm::vec2>>(idx));
                    case typing::DType::Vec3:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<glm::vec3>>(idx));
                    case typing::DType::Vec4:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<glm::vec4>>(idx));
                    case typing::DType::Hist:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<HistogramVoxel<float>>(idx));
                    case typing::DType::AngularResolved:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<AngularResolvedVoxel<float>>(idx));
                    case typing::DType::VMFMixture:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<VMFMixtureVoxel<float>>(idx));
                    case typing::DType::UInt64:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<uint64_t>>(idx));
                    case typing::DType::Int64:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<int64_t>>(idx));
                    case typing::DType::UInt32:
                        return VOXEL_REFERENCE(&self.get_voxel_flat<ScalarVoxel<unsigned long>>(idx));
                    default:
                        throw RadFiled3DError("Unsupported voxel type: " + std::to_string(static_cast<int>(type)));
                    }
                }, py::arg("idx"), py::return_value_policy::reference, py::keep_alive<0, 1>())
                .def("get_unit", &VoxelLayer::get_unit)
                .def("get_statistical_error", &VoxelLayer::get_statistical_error)
                .def("get_voxel_count", &VoxelLayer::get_voxel_count);

            py::class_<VoxelGrid, std::shared_ptr<VoxelGrid>>(m, "VoxelGrid")
                .def(py::init([](const glm::vec3& field_dimensions, const glm::vec3& voxel_dimensions, std::shared_ptr<VoxelLayer> layer) {
                    return std::make_shared<VoxelGrid>(field_dimensions, voxel_dimensions, layer);
                }), py::arg("field_dimensions"), py::arg("voxel_dimensions"), py::arg("dimensions") = std::shared_ptr<VoxelLayer>(nullptr))
                .def("get_voxel_dimensions", &VoxelGrid::get_voxel_dimensions)
                .def("get_voxel_counts", &VoxelGrid::get_voxel_counts)
                .def("get_voxel_idx", &VoxelGrid::get_voxel_idx, py::arg("x"), py::arg("y"), py::arg("z"))
                .def("get_voxel_idx_by_coord", &VoxelGrid::get_voxel_idx_by_coord, py::arg("x"), py::arg("y"), py::arg("z"))
                .def("get_voxel", [](const VoxelGrid& self, size_t x, size_t y, size_t z) {
                    const typing::DType type = typing::Helper::get_dtype(self.get_layer()->get_voxel_flat<IVoxel>(0).get_type());
                    switch (type) {
                    case typing::DType::Float:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<float>>(x, y, z));
#if RADFILED3D_HAS_FLOAT16
                    case typing::DType::Float16:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<radfiled3d::typing::float16>>(x, y, z));
#endif
                    case typing::DType::Double:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<double>>(x, y, z));
                    case typing::DType::Int:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<int>>(x, y, z));
                    case typing::DType::Char:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<int8_t>>(x, y, z));
                    case typing::DType::Byte:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<uint8_t>>(x, y, z));
                    case typing::DType::Vec2:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<glm::vec2>>(x, y, z));
                    case typing::DType::Vec3:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<glm::vec3>>(x, y, z));
                    case typing::DType::Vec4:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<glm::vec4>>(x, y, z));
                    case typing::DType::Hist:
                        return VOXEL_REFERENCE(&self.get_voxel<HistogramVoxel<float>>(x, y, z));
                    case typing::DType::VMFMixture:
                        return VOXEL_REFERENCE(&self.get_voxel<VMFMixtureVoxel<float>>(x, y, z));
                    case typing::DType::UInt64:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<uint64_t>>(x, y, z));
                    case typing::DType::Int64:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<int64_t>>(x, y, z));
                    case typing::DType::UInt32:
                        return VOXEL_REFERENCE(&self.get_voxel<ScalarVoxel<unsigned long>>(x, y, z));
                    default:
                        throw RadFiled3DError("Unsupported voxel type: " + std::to_string(static_cast<int>(type)));
                    }
                }, py::arg("x"), py::arg("y"), py::arg("z"), py::return_value_policy::reference, py::keep_alive<0, 1>())
                .def("get_voxel_by_coord", [](const VoxelGrid& self, float x, float y, float z) {
                    const typing::DType type = typing::Helper::get_dtype(self.get_layer()->get_voxel_flat<IVoxel>(0).get_type());
                    switch (type) {
                    case typing::DType::Float:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<float>>(x, y, z));
#if RADFILED3D_HAS_FLOAT16
                    case typing::DType::Float16:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<radfiled3d::typing::float16>>(x, y, z));
#endif
                    case typing::DType::Double:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<double>>(x, y, z));
                    case typing::DType::Int:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<int>>(x, y, z));
                    case typing::DType::Char:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<int8_t>>(x, y, z));
                    case typing::DType::Byte:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<uint8_t>>(x, y, z));
                    case typing::DType::Vec2:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<glm::vec2>>(x, y, z));
                    case typing::DType::Vec3:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<glm::vec3>>(x, y, z));
                    case typing::DType::Vec4:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<glm::vec4>>(x, y, z));
                    case typing::DType::Hist:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<HistogramVoxel<float>>(x, y, z));
                    case typing::DType::VMFMixture:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<VMFMixtureVoxel<float>>(x, y, z));
                    case typing::DType::UInt64:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<uint64_t>>(x, y, z));
                    case typing::DType::Int64:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<int64_t>>(x, y, z));
                    case typing::DType::UInt32:
                        return VOXEL_REFERENCE(&self.get_voxel_by_coord<ScalarVoxel<unsigned long>>(x, y, z));
                    default:
                        throw RadFiled3DError("Unsupported voxel type: " + std::to_string(static_cast<int>(type)));
                    }
                }, py::arg("x"), py::arg("y"), py::arg("z"), py::return_value_policy::reference, py::keep_alive<0, 1>())
                .def("get_layer", &VoxelGrid::get_layer)
				.def("__enter__", [](std::shared_ptr<VoxelGrid>& self) { return self; })
                .def("__exit__", [](std::shared_ptr<VoxelGrid>& r, py::object exc_type, py::object exc_value, py::object traceback) {
                    r.reset();
			    })
                .def("__repr__", [](const VoxelGrid& self) {
                    auto voxel_dim = self.get_voxel_dimensions();
                    auto voxel_count = self.get_voxel_counts();
                    size_t mem_refs = PyMemoryManager::get_memory_references_count(&self);
                    return "<radfiled3d.VoxelGrid (" + std::to_string(voxel_dim.x) + " m, " + std::to_string(voxel_dim.y) + " m, " + std::to_string(voxel_dim.z) + " m) x (" + std::to_string(voxel_count.x) + ", " + std::to_string(voxel_count.y) + ", " + std::to_string(voxel_count.z) + ") numpy_refs: " + std::to_string(mem_refs) + ">";
                })
                .def("get_as_ndarray", [](std::shared_ptr<VoxelGrid>& self, bool copy) {
				    try {
					    const auto& layer_info = self->get_layer()->get_voxel_flat<IVoxel>(0);
					    const typing::DType type = typing::Helper::get_dtype(layer_info.get_type());

					    switch (type) {
					    case typing::DType::Float:
						    return create_py_array<float>((float*)self->get_layer()->get_raw_data(), self->get_voxel_counts(), self, copy);
#if RADFILED3D_HAS_FLOAT16
					    case typing::DType::Float16:
						    return create_py_array<radfiled3d::typing::float16>((radfiled3d::typing::float16*)self->get_layer()->get_raw_data(), self->get_voxel_counts(), self, copy);
#endif
					    case typing::DType::Double:
						    return create_py_array<double>((double*)self->get_layer()->get_raw_data(), self->get_voxel_counts(), self, copy);
					    case typing::DType::Int:
						    return create_py_array<int>((int*)self->get_layer()->get_raw_data(), self->get_voxel_counts(), self, copy);
					    case typing::DType::Char:
						    return create_py_array<int8_t>((int8_t*)self->get_layer()->get_raw_data(), self->get_voxel_counts(), self, copy);
                        case typing::DType::Byte:
                            return create_py_array<uint8_t>((uint8_t*)self->get_layer()->get_raw_data(), self->get_voxel_counts(), self, copy);
                        case typing::DType::UInt64:
						    return create_py_array<uint64_t>((uint64_t*)self->get_layer()->get_raw_data(), self->get_voxel_counts(), self, copy);
                        case typing::DType::Int64:
						    return create_py_array<int64_t>((int64_t*)self->get_layer()->get_raw_data(), self->get_voxel_counts(), self, copy);
					    case typing::DType::UInt32:
						    return create_py_array<unsigned long>((unsigned long*)self->get_layer()->get_raw_data(), self->get_voxel_counts(), self, copy);
					    case typing::DType::VMFMixture:
						    return create_vmf_py_array((float*)self->get_layer()->get_raw_data(), self->get_voxel_counts(), self->get_layer()->get_voxel_flat<VMFMixtureVoxel<float>>(0).get_lobes(), self, copy);
					    }

					    const size_t element_size = layer_info.get_bytes();
					    const float* data = (float*)self->get_layer()->get_raw_data();

					    return create_py_array_generic<float>(data, self->get_voxel_counts(), self, copy, element_size);
				    }
				    catch (const std::exception& e) {
					    throw RadFiled3DError("Failed to get layer as ndarray: " + std::string(e.what()));
				    }
                }, py::arg("copy") = false);

        py::class_<PolarSegments, std::shared_ptr<PolarSegments>>(m, "PolarSegments")
			.def(py::init([](const glm::uvec2& segments_counts, std::shared_ptr<VoxelLayer> layer) {
		        return std::make_shared<PolarSegments>(segments_counts, layer);
			}), py::arg("segments_counts"), py::arg("layer") = std::shared_ptr<VoxelLayer>(nullptr))
			.def("get_segments_count", &PolarSegments::get_segments_count)
			.def("get_segment_idx_by_coord", &PolarSegments::get_segment_idx_by_coord)
			.def("get_segment_idx", &PolarSegments::get_segment_idx)
			.def("get_segment", [](PolarSegments& self, size_t x, size_t y) {
			    const typing::DType type = typing::Helper::get_dtype(self.get_layer()->get_voxel_flat<IVoxel>(0).get_type());
			    switch (type) {
			    case typing::DType::Float:
				    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<float>>(x, y));
			    case typing::DType::Double:
				    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<double>>(x, y));
			    case typing::DType::Int:
				    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<int>>(x, y));
			    case typing::DType::Char:
				    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<int8_t>>(x, y));
                case typing::DType::Byte:
                    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<uint8_t>>(x, y));
			    case typing::DType::Vec2:
				    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<glm::vec2>>(x, y));
			    case typing::DType::Vec3:
				    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<glm::vec3>>(x, y));
			    case typing::DType::Vec4:
				    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<glm::vec4>>(x, y));
			    case typing::DType::Hist:
				    return VOXEL_REFERENCE(&self.get_segment<HistogramVoxel<float>>(x, y));
			    case typing::DType::UInt64:
				    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<uint64_t>>(x, y));
			    case typing::DType::Int64:
				    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<int64_t>>(x, y));
			    case typing::DType::UInt32:
				    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<unsigned long>>(x, y));
			    default:
				    throw RadFiled3DError("Unsupported voxel type: " + std::to_string(static_cast<int>(type)));
			    }
			}, py::return_value_policy::reference, py::keep_alive<0, 1>())
			.def("get_segment_by_coord", [](PolarSegments& self, float phi, float theta) {
			    const typing::DType type = typing::Helper::get_dtype(self.get_layer()->get_voxel_flat<IVoxel>(0).get_type());
			    switch (type) {
			    case typing::DType::Float:
				    return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<float>>(phi, theta));
			    case typing::DType::Double:
				    return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<double>>(phi, theta));
			    case typing::DType::Int:
				    return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<int>>(phi, theta));
			    case typing::DType::Char:
				    return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<int8_t>>(phi, theta));
                case typing::DType::Byte:
                    return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<uint8_t>>(phi, theta));
			    case typing::DType::Vec2:
				    return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<glm::vec2>>(phi, theta));
			    case typing::DType::Vec3:
				    return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<glm::vec3>>(phi, theta));
			    case typing::DType::Vec4:
				    return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<glm::vec4>>(phi, theta));
			    case typing::DType::Hist:
				    return VOXEL_REFERENCE(&self.get_segment_by_coord<HistogramVoxel<float>>(phi, theta));
			    case typing::DType::UInt64:
				    return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<uint64_t>>(phi, theta));
			    case typing::DType::Int64:
				    return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<int64_t>>(phi, theta));
			    case typing::DType::UInt32:
				    return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<unsigned long>>(phi, theta));
			    default:
				    throw RadFiled3DError("Unsupported voxel type: " + std::to_string(static_cast<int>(type)));
			    }
			}, py::return_value_policy::reference, py::keep_alive<0, 1>())
			.def("get_layer", &PolarSegments::get_layer)
			.def("__enter__", [](std::shared_ptr<PolarSegments>& self) { return self; })
			.def("__exit__", [](std::shared_ptr<PolarSegments>& r, py::object exc_type, py::object exc_value, py::object traceback) {
			    r.reset();
		    })
            .def("get_as_ndarray", [](std::shared_ptr<PolarSegments>& self, bool copy) {
                try {
                    const auto& layer_info = self->get_layer()->get_voxel_flat<IVoxel>(0);
                    const typing::DType type = typing::Helper::get_dtype(layer_info.get_type());

                    switch (type) {
                    case typing::DType::Float:
                        return create_py_array<float>((float*)self->get_layer()->get_raw_data(), self->get_segments_count(), self, copy);
#if RADFILED3D_HAS_FLOAT16
                    case typing::DType::Float16:
                        return create_py_array<radfiled3d::typing::float16>((radfiled3d::typing::float16*)self->get_layer()->get_raw_data(), self->get_segments_count(), self, copy);
#endif
                    case typing::DType::Double:
                        return create_py_array<double>((double*)self->get_layer()->get_raw_data(), self->get_segments_count(), self, copy);
                    case typing::DType::Int:
                        return create_py_array<int>((int*)self->get_layer()->get_raw_data(), self->get_segments_count(), self, copy);
                    case typing::DType::Char:
                        return create_py_array<int8_t>((int8_t*)self->get_layer()->get_raw_data(), self->get_segments_count(), self, copy);
                    case typing::DType::Byte:
                        return create_py_array<uint8_t>((uint8_t*)self->get_layer()->get_raw_data(), self->get_segments_count(), self, copy);
                    case typing::DType::UInt64:
                        return create_py_array<uint64_t>((uint64_t*)self->get_layer()->get_raw_data(), self->get_segments_count(), self, copy);
                    case typing::DType::Int64:
                        return create_py_array<int64_t>((int64_t*)self->get_layer()->get_raw_data(), self->get_segments_count(), self, copy);
                    case typing::DType::UInt32:
                        return create_py_array<unsigned long>((unsigned long*)self->get_layer()->get_raw_data(), self->get_segments_count(), self, copy);
                    }

                    const size_t element_size = layer_info.get_bytes();
                    const float* data = (float*)self->get_layer()->get_raw_data();

                    return create_py_array_generic<float>(data, self->get_segments_count(), self, copy, element_size);
                }
                catch (const std::exception& e) {
                    throw RadFiled3DError("Failed to get layer as ndarray: " + std::string(e.what()));
                }
			}, py::arg("copy") = false);

        py::class_<PolarSegmentsBuffer, std::shared_ptr<PolarSegmentsBuffer>, VoxelBuffer>(m, "PolarSegmentsBuffer")
            .def("get_segments_count", &PolarSegmentsBuffer::get_segments_count)
            .def("get_segment_idx_by_coord", &PolarSegmentsBuffer::get_segment_idx_by_coord)
            .def("get_segment_idx", &PolarSegmentsBuffer::get_segment_idx)
            .def("get_segment_flat", [](const PolarSegmentsBuffer& self, const std::string& layer, size_t idx) {
                const typing::DType type = typing::Helper::get_dtype(self.get_segment_flat<IVoxel>(layer, 0).get_type());
                switch (type) {
                    case typing::DType::Float:
                        return VOXEL_REFERENCE(&self.get_segment_flat<ScalarVoxel<float>>(layer, idx));
                    case typing::DType::Double:
                        return VOXEL_REFERENCE(&self.get_segment_flat<ScalarVoxel<double>>(layer, idx));
                    case typing::DType::Int:
                        return VOXEL_REFERENCE(&self.get_segment_flat<ScalarVoxel<int>>(layer, idx));
                    case typing::DType::Char:
                        return VOXEL_REFERENCE(&self.get_segment_flat<ScalarVoxel<int8_t>>(layer, idx));
                    case typing::DType::Byte:
                        return VOXEL_REFERENCE(&self.get_segment_flat<ScalarVoxel<uint8_t>>(layer, idx));
                    case typing::DType::Vec2:
                        return VOXEL_REFERENCE(&self.get_segment_flat<ScalarVoxel<glm::vec2>>(layer, idx));
                    case typing::DType::Vec3:
                        return VOXEL_REFERENCE(&self.get_segment_flat<ScalarVoxel<glm::vec3>>(layer, idx));
                    case typing::DType::Vec4:
                        return VOXEL_REFERENCE(&self.get_segment_flat<ScalarVoxel<glm::vec4>>(layer, idx));
                    case typing::DType::Hist:
                        return VOXEL_REFERENCE(&self.get_segment_flat<HistogramVoxel<float>>(layer, idx));
                    case typing::DType::UInt64:
                        return VOXEL_REFERENCE(&self.get_segment_flat<ScalarVoxel<uint64_t>>(layer, idx));
                    case typing::DType::Int64:
                        return VOXEL_REFERENCE(&self.get_segment_flat<ScalarVoxel<int64_t>>(layer, idx));
                    case typing::DType::UInt32:
                        return VOXEL_REFERENCE(&self.get_segment_flat<ScalarVoxel<unsigned long>>(layer, idx));
                    default:
                        throw RadFiled3DError("Unsupported segment type: " + std::to_string(static_cast<int>(type)));
                }
            }, py::return_value_policy::reference, py::keep_alive<0, 1>())
            .def("get_segment_by_coord", [](const PolarSegmentsBuffer& self, const std::string& layer, float phi, float theta) {
                const typing::DType type = typing::Helper::get_dtype(self.get_segment_flat<IVoxel>(layer, 0).get_type());
                switch (type) {
                    case typing::DType::Float:
						return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<float>>(layer, phi, theta));
                    case typing::DType::Double:
                        return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<double>>(layer, phi, theta));
                    case typing::DType::Int:
						return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<int>>(layer, phi, theta));
                    case typing::DType::Char:
                        return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<int8_t>>(layer, phi, theta));
                    case typing::DType::Byte:
                        return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<uint8_t>>(layer, phi, theta));
                    case typing::DType::Vec2:
						return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<glm::vec2>>(layer, phi, theta));
                    case typing::DType::Vec3:
                        return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<glm::vec3>>(layer, phi, theta));
                    case typing::DType::Vec4:
						return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<glm::vec4>>(layer, phi, theta));
                    case typing::DType::Hist:
						return VOXEL_REFERENCE(&self.get_segment_by_coord<HistogramVoxel<float>>(layer, phi, theta));
                    case typing::DType::UInt64:
                        return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<uint64_t>>(layer, phi, theta));
                    case typing::DType::Int64:
                        return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<int64_t>>(layer, phi, theta));
                    case typing::DType::UInt32:
                        return VOXEL_REFERENCE(&self.get_segment_by_coord<ScalarVoxel<unsigned long>>(layer, phi, theta));
                    default:
                        throw RadFiled3DError("Unsupported segment type: " + std::to_string(static_cast<int>(type)));
                }
            }, py::return_value_policy::reference, py::keep_alive<0, 1>())
            .def("get_segment", [](const PolarSegmentsBuffer& self, const std::string& layer, size_t x, size_t y) {
                const typing::DType type = typing::Helper::get_dtype(self.get_voxel_flat<IVoxel>(layer, 0).get_type());
                switch (type) {
                case typing::DType::Float:
                    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<float>>(layer, x, y));
                case typing::DType::Double:
                    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<double>>(layer, x, y));
                case typing::DType::Int:
                    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<int>>(layer, x, y));
                case typing::DType::Char:
                    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<int8_t>>(layer, x, y));
                case typing::DType::Byte:
                    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<uint8_t>>(layer, x, y));
                case typing::DType::Vec2:
                    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<glm::vec2>>(layer, x, y));
                case typing::DType::Vec3:
                    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<glm::vec3>>(layer, x, y));
                case typing::DType::Vec4:
                    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<glm::vec4>>(layer, x, y));
                case typing::DType::Hist:
                    return VOXEL_REFERENCE(&self.get_segment<HistogramVoxel<float>>(layer, x, y));
                case typing::DType::UInt64:
                    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<uint64_t>>(layer, x, y));
                case typing::DType::Int64:
                    return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<int64_t>>(layer, x, y));
                case typing::DType::UInt32:
					return VOXEL_REFERENCE(&self.get_segment<ScalarVoxel<unsigned long>>(layer, x, y));
                default:
                    throw RadFiled3DError("Unsupported segment type: " + std::to_string(static_cast<int>(type)));
                }
            }, py::return_value_policy::reference, py::keep_alive<0, 1>())
            .def("get_layer_as_ndarray", [](std::shared_ptr<PolarSegmentsBuffer>& self, const std::string& layer, bool copy) {
                const auto& layer_info = self->get_voxel_flat<IVoxel>(layer, 0);
                const typing::DType type = typing::Helper::get_dtype(layer_info.get_type());
            
                switch (type) {
                    case typing::DType::Float:
						return create_py_array<float>(self->get_layer<float>(layer), self->get_segments_count(), self, copy);
#if RADFILED3D_HAS_FLOAT16
                    case typing::DType::Float16:
						return create_py_array<radfiled3d::typing::float16>(self->get_layer<radfiled3d::typing::float16>(layer), self->get_segments_count(), self, copy);
#endif
                    case typing::DType::Double:
						return create_py_array<double>(self->get_layer<double>(layer), self->get_segments_count(), self, copy);
                    case typing::DType::Int:
						return create_py_array<int>(self->get_layer<int>(layer), self->get_segments_count(), self, copy);
                    case typing::DType::Char:
						return create_py_array<int8_t>(self->get_layer<int8_t>(layer), self->get_segments_count(), self, copy);
                    case typing::DType::Byte:
                        return create_py_array<uint8_t>(self->get_layer<uint8_t>(layer), self->get_segments_count(), self, copy);
                    case typing::DType::UInt64:
						return create_py_array<uint64_t>(self->get_layer<uint64_t>(layer), self->get_segments_count(), self, copy);
                    case typing::DType::Int64:
						return create_py_array<int64_t>(self->get_layer<int64_t>(layer), self->get_segments_count(), self, copy);
                    case typing::DType::UInt32:
                        return create_py_array<unsigned long>(self->get_layer<unsigned long>(layer), self->get_segments_count(), self, copy);
                }

				if (type == typing::DType::Hist) {
					const size_t element_size = layer_info.get_bytes();
					const float* data = self->get_layer<float>(layer);

					return create_py_array_generic<float>(data, self->get_segments_count(), self, copy, element_size);
                }
                else {
					throw RadFiled3DError("Unsupported voxel type: " + std::to_string(static_cast<int>(type)));
				}

                const size_t element_size = layer_info.get_bytes();
                const float* data = self->get_layer<float>(layer);

				return create_py_array_generic<float>(data, self->get_segments_count(), self, copy, element_size);
            }, py::arg("layer"), py::arg("copy") = false);

        py::class_<IRadiationField, std::shared_ptr<IRadiationField>>(m, "RadiationField")
            // Mapping interface over the channels: `"scatter" in field` and
            // `field["scatter"]`, which returns the existing channel or creates it.
            // py::object dispatch keeps the concrete buffer type of the field subclass.
            .def("__contains__", [](const IRadiationField& self, const std::string& channel_name) {
                return self.has_channel(channel_name);
            }, py::arg("channel_name"))
            .def("__getitem__", [](py::object self, const std::string& channel_name) {
                const bool exists = self.attr("has_channel")(channel_name).cast<bool>();
                return self.attr(exists ? "get_channel" : "add_channel")(channel_name);
            }, py::arg("channel_name"))
            .def("get_typename", &IRadiationField::get_typename)
            .def("get_channels", &IRadiationField::get_channels)
            .def("get_channel_names", &IRadiationField::get_channel_names)
			.def("has_channel", &IRadiationField::has_channel)
			.def("get_channel", &IRadiationField::get_generic_channel)
            .def("add_channel", &IRadiationField::add_channel)
            .def("__exit__",
                [&](std::shared_ptr<IRadiationField>& r,
                    const std::optional<pybind11::type>& exc_type,
                    const std::optional<pybind11::object>& exc_value,
                    const std::optional<pybind11::object>& traceback)
                {
                    r.reset();
                },
                "Exit the runtime context related to this object")
			.def("__enter__", [](std::shared_ptr<IRadiationField>& r) { return r; })
            .def("copy", &IRadiationField::copy);

        py::class_<CartesianRadiationField, std::shared_ptr<CartesianRadiationField>, IRadiationField>(m, "CartesianRadiationField")
            .def(py::init<const glm::vec3&, const glm::vec3&>())
            .def("add_channel", [](CartesianRadiationField& self, const std::string& name) {
                return std::static_pointer_cast<VoxelGridBuffer>(self.add_channel(name));
            })
            .def("get_channels", [](CartesianRadiationField& self) {
                auto channels = self.get_channels();
                std::vector<std::pair<std::string, std::shared_ptr<VoxelGridBuffer>>> result;
                for (auto& channel : channels) {
				    result.push_back(std::make_pair(channel.first, std::static_pointer_cast<VoxelGridBuffer>(channel.second)));
			    }
                return result;
             })
            .def("get_channel", [](CartesianRadiationField& self, const std::string& name) {
				return self.get_channel(name);
			})
            .def("get_voxel_dimensions", &CartesianRadiationField::get_voxel_dimensions)
            .def("get_voxel_counts", &CartesianRadiationField::get_voxel_counts)
            .def("get_field_dimensions", &CartesianRadiationField::get_field_dimensions)
            .def("copy", &CartesianRadiationField::copy)
            .def("__exit__",
                [&](std::shared_ptr<CartesianRadiationField>& r,
                    const std::optional<pybind11::type>& exc_type,
                    const std::optional<pybind11::object>& exc_value,
                    const std::optional<pybind11::object>& traceback)
                {
                    r.reset();
                },
                "Exit the runtime context related to this object")
			.def("__enter__", [](std::shared_ptr<CartesianRadiationField>& r) { return r; })
            .def("__repr__",
                [](const CartesianRadiationField& a) {
                    auto field_dim   = a.get_field_dimensions();
                    auto voxel_dim   = a.get_voxel_dimensions();
                    auto voxel_count = a.get_voxel_counts();
                    size_t mem_refs = PyMemoryManager::get_memory_references_count(&a);
                    return "<radfiled3d.CartesianRadiationField (" + std::to_string(field_dim.x) + " m, " + std::to_string(field_dim.y) + " m, " + std::to_string(field_dim.z) + " m) @ Voxels(" + std::to_string(voxel_dim.x) + " m, " + std::to_string(voxel_dim.y) + " m, " + std::to_string(voxel_dim.z) + " m) x (" + std::to_string(voxel_count.x) + ", " + std::to_string(voxel_count.y) + ", " + std::to_string(voxel_count.z) + ") numpy_refs: " + std::to_string(mem_refs) + ">";
                }
             );

        py::class_<PolarRadiationField, std::shared_ptr<PolarRadiationField>, IRadiationField>(m, "PolarRadiationField")
            .def(py::init<const glm::uvec2&>())
            .def("get_channels", [](CartesianRadiationField& self) {
                auto channels = self.get_channels();
                std::vector<std::pair<std::string, std::shared_ptr<PolarSegmentsBuffer>>> result;
                for (auto& channel : channels) {
                    result.push_back(std::make_pair(channel.first, std::static_pointer_cast<PolarSegmentsBuffer>(channel.second)));
                }
                return result;
            })
            .def("add_channel", [](PolarRadiationField& self, const std::string& name) {
                return std::static_pointer_cast<PolarSegmentsBuffer>(self.add_channel(name));
            })
            .def("get_channel", [](PolarRadiationField& self, const std::string& name) {
                return self.get_channel(name);
            })
		    .def("get_segments_count", &PolarRadiationField::get_segments_count)
            .def("copy", &PolarRadiationField::copy)
            .def("__exit__",
                [&](std::shared_ptr<PolarRadiationField>& r,
                    const std::optional<pybind11::type>& exc_type,
                    const std::optional<pybind11::object>& exc_value,
                    const std::optional<pybind11::object>& traceback)
                {
                    r.reset();
                },
                "Exit the runtime context related to this object")
			.def("__enter__", [](std::shared_ptr<PolarRadiationField>& r) { return r; })
            .def("__repr__",
                [](const PolarRadiationField& a) {
                    auto segments = a.get_segments_count();
                    size_t mem_refs = PyMemoryManager::get_memory_references_count(&a);
                    return "<radfiled3d.PolarRadiationField (" + std::to_string(segments.x) + " x " + std::to_string(segments.y) + ")  numpy_refs: " + std::to_string(mem_refs) + ">";
                }
            );

        py::enum_<storage::StoreVersion>(m, "StoreVersion")
            .value("V1", storage::StoreVersion::V1);

        py::class_<radfiled3d::storage::FieldAccessor, std::shared_ptr<FieldAccessor>>(m, "FieldAccessor")
			.def(py::pickle(    // general fallback for all FieldAccessor types. No explicit testing if the type python is expecting matches the unpickle procedure loaded, but should be fine for future accessors.
                [](const storage::FieldAccessor& self) {
                    auto data = FieldAccessor::Serialize(&self);
                    return FieldAccessorPickleTuple(self.getFieldType(), data);
                },
                [](const FieldAccessorPickleTuple& t) {
                    FieldType type = std::get<0>(t);
                    if (std::get<1>(t).size() == 0) {
                        throw RadFiled3DError("Empty data");
                    }
                    return FieldAccessor::Deserialize(std::get<1>(t));
                }
            ))
            .def("get_field_type", [](const FieldAccessor& self) {
                return self.getFieldType();
            })
            .def("access_field_from_buffer", [](const FieldAccessor& self, const py::bytes& bytes) {
                auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
                return self.accessField(stream);
            })
            .def("access_field", [](const FieldAccessor& self, const std::string& file) {
			    std::ifstream stream = storage::open_file_for_reading(file);
                return self.accessField(stream);
            })
			.def_static("get_store_version", [](const py::bytes& bytes) {
                auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
			    return FieldAccessor::getStoreVersion(stream);
			})
            .def("get_voxel_count", [](const FieldAccessor& self) {
                return self.getVoxelCount();
            })
			.def("__repr__", [](const FieldAccessor& a) {
                std::string field_type = "";
				switch (a.getFieldType()) {
				case FieldType::Cartesian:
					field_type = "Cartesian";
					break;
				case FieldType::Polar:
					field_type = "Polar";
					break;
				default:
					field_type = "Unknown";
					break;
				}
			    return std::string("<radfiled3d.FieldAccessor (") + field_type + std::string(")>");
		    })
            .def("access_voxel_flat", [](const FieldAccessor& self, const std::string& file, const std::string& channel_name, const std::string& layer_name, size_t idx) {
                std::ifstream stream = storage::open_file_for_reading(file);
                return encapsulate_voxel(self.accessVoxelRawFlat(stream, channel_name, layer_name, idx));
            })
            .def("access_voxel_flat_from_buffer", [](const FieldAccessor& self, const py::bytes& bytes, const std::string& channel_name, const std::string& layer_name, size_t idx) {
                auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
                return encapsulate_voxel(self.accessVoxelRawFlat(stream, channel_name, layer_name, idx));
            });

        py::class_<storage::CartesianFieldAccessor, std::shared_ptr<CartesianFieldAccessor>, radfiled3d::storage::FieldAccessor>(m, "CartesianFieldAccessor")
			.def(py::init([](const std::shared_ptr<FieldAccessor>& base) { return std::dynamic_pointer_cast<storage::CartesianFieldAccessor>(base); }))
            .def("access_voxel_flat", [](const storage::CartesianFieldAccessor& self, const std::string& file, const std::string& channel_name, const std::string& layer_name, size_t idx) {
			    std::ifstream stream = storage::open_file_for_reading(file);
			    return encapsulate_voxel(self.accessVoxelRawFlat(stream, channel_name, layer_name, idx));
			})
            .def("get_field_type", [](const CartesianFieldAccessor& self) {
                return self.getFieldType();
            })
            .def("get_voxel_count", [](const CartesianFieldAccessor& self) {
                return self.getVoxelCount();
            })
			.def("access_voxel_flat_from_buffer", [](const storage::CartesianFieldAccessor& self, const py::bytes& bytes, const std::string& channel_name, const std::string& layer_name, size_t idx) {
			    auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
                return encapsulate_voxel(self.accessVoxelRawFlat(stream, channel_name, layer_name, idx));
			})
            .def("access_field", [](const storage::CartesianFieldAccessor& self, const std::string& file) {
			    std::ifstream stream = storage::open_file_for_reading(file);
			    return self.accessField(stream);
		    })
			.def("access_field_from_buffer", [](const storage::CartesianFieldAccessor& self, const py::bytes& bytes) {
			    auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
			    return self.accessField(stream);
			})
            .def("access_layer_from_buffer", [](const storage::CartesianFieldAccessor& self, const py::bytes& bytes, const std::string& channel_name, const std::string& layer_name) {
                auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
			    return self.accessLayer(stream, channel_name, layer_name);
			})
			.def("access_layer", [](const storage::CartesianFieldAccessor& self, const std::string& file, const std::string& channel_name, const std::string& layer_name) {
			    std::ifstream stream = storage::open_file_for_reading(file);
			    return self.accessLayer(stream, channel_name, layer_name);
		    })
            .def("access_field_arrays", [](const storage::CartesianFieldAccessor& self, const std::string& file, const std::vector<std::string>& channels, const std::vector<std::string>& layers, bool channel_first) {
                std::ifstream stream = storage::open_file_for_reading(file);
                return build_field_arrays(self, stream, channels, layers, channel_first);
            }, py::arg("file"), py::arg("channels"), py::arg("layers"), py::arg("channel_first") = true)
            .def("access_field_arrays_from_buffer", [](const storage::CartesianFieldAccessor& self, const py::bytes& bytes, const std::vector<std::string>& channels, const std::vector<std::string>& layers, bool channel_first) {
                auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
                return build_field_arrays(self, stream, channels, layers, channel_first);
            }, py::arg("buffer"), py::arg("channels"), py::arg("layers"), py::arg("channel_first") = true)
            .def("access_layer_across_channels", [](const storage::CartesianFieldAccessor& self, const std::string& file, const std::string& layer_name) {
			    std::ifstream stream = storage::open_file_for_reading(file);
			    return self.accessLayerAcrossChannels(stream, layer_name);
			})
            .def("access_layer_across_channels_from_buffer", [](const storage::CartesianFieldAccessor& self, const py::bytes& bytes, const std::string& layer_name) {
			    auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
			    return self.accessLayerAcrossChannels(stream, layer_name);
			})
			.def("access_channel", [](const storage::CartesianFieldAccessor& self, const std::string& file, const std::string& channel_name) {
			    std::ifstream stream = storage::open_file_for_reading(file);
			    return self.accessChannel(stream, channel_name);
			})
            .def("access_channel_from_buffer", [](const storage::CartesianFieldAccessor& self, const py::bytes& bytes, const std::string& channel_name) {
                auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
                return self.accessChannel(stream, channel_name);
            })
			.def("access_voxel", [](const storage::CartesianFieldAccessor& self, const std::string& file, const std::string& channel_name, const std::string& layer_name, const glm::uvec3& coord) {
			    std::ifstream stream = storage::open_file_for_reading(static_cast<std::string>(file));
			    return encapsulate_voxel(self.accessVoxelRaw(stream, channel_name, layer_name, coord));
			})
            .def("access_voxel_from_buffer", [](const storage::CartesianFieldAccessor& self, const py::bytes& bytes, const std::string& channel_name, const std::string& layer_name, const glm::uvec3& coord) {
                auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
                return encapsulate_voxel(self.accessVoxelRaw(stream, channel_name, layer_name, coord));
            })
			.def("__repr__", [](const storage::CartesianFieldAccessor& self) {
                auto voxels = self.getVoxelCount();
			    return std::string("<radfiled3d.CartesianFieldAccessor (voxels: ") + std::to_string(voxels) + std::string(")>");
			})
			.def("access_voxel_by_coord_from_buffer", [](const storage::CartesianFieldAccessor& self, const py::bytes& bytes, const std::string& channel_name, const std::string& layer_name, const glm::vec3& coord) {
                auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
			    return encapsulate_voxel(self.accessVoxelRawByCoord(stream, channel_name, layer_name, coord));
			})
            .def("access_voxel_by_coord", [](const storage::CartesianFieldAccessor& self, const std::string& file, const std::string& channel_name, const std::string& layer_name, const glm::vec3& coord) {
			    std::ifstream stream = storage::open_file_for_reading(file);
                return encapsulate_voxel(self.accessVoxelRawByCoord(stream, channel_name, layer_name, coord));
            });
        
		py::class_<storage::v1::CartesianFieldAccessor, std::shared_ptr<storage::v1::CartesianFieldAccessor>, storage::CartesianFieldAccessor>(m, "CartesianFieldAccessorV1")
            .def(py::pickle(
                [](const storage::v1::CartesianFieldAccessor& self) {
                    auto data = FieldAccessor::Serialize(&self);
                    return FieldAccessorPickleTuple(self.getFieldType(), data);
                },
                [](const FieldAccessorPickleTuple& t) {
                    FieldType type = std::get<0>(t);
                    if (type != FieldType::Cartesian) {
                        throw RadFiled3DError("Unsupported field type: " + std::to_string(static_cast<int>(type)));
                    }
                    if (std::get<1>(t).size() == 0) {
                        throw RadFiled3DError("Empty data");
                    }
                    return std::dynamic_pointer_cast<storage::v1::CartesianFieldAccessor>(FieldAccessor::Deserialize(std::get<1>(t)));
                }
            ))
            .def(py::init([](const std::shared_ptr<FieldAccessor>& base) { return std::dynamic_pointer_cast<storage::v1::CartesianFieldAccessor>(base); }))
            .def("get_voxel_count", [](const v1::CartesianFieldAccessor& self) {
			    return self.getVoxelCount();
			})
            .def("get_field_type", [](const v1::CartesianFieldAccessor& self) {
                return self.getFieldType();
            })
			.def("__repr__", [](const v1::CartesianFieldAccessor& self) {
			    auto voxels = self.getVoxelCount();
				return std::string("<radfiled3d.CartesianFieldAccessorV1 (voxels: ") + std::to_string(voxels) + std::string(")>");
			});

		py::class_<storage::PolarFieldAccessor, std::shared_ptr<PolarFieldAccessor>, storage::FieldAccessor>(m, "PolarFieldAccessor")
            .def("get_voxel_count", [](const PolarFieldAccessor& self) {
                return self.getVoxelCount();
            })
            .def("get_field_type", [](const PolarFieldAccessor& self) {
                return self.getFieldType();
            })
            .def("access_layer", [](const PolarFieldAccessor& self, const py::bytes& bytes, const std::string& channel_name, const std::string& layer_name) {
                auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
                return self.accessLayer(stream, channel_name, layer_name);
            })
			.def("access_voxel", [](const PolarFieldAccessor& self, const py::bytes& bytes, const std::string& channel_name, const std::string& layer_name, const glm::uvec2& coord) {
                auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
			    return encapsulate_voxel(self.accessVoxelRaw(stream, channel_name, layer_name, coord));
		    })
			.def("__repr__", [](const PolarFieldAccessor& a) {
			    auto voxels = a.getVoxelCount();
			    return std::string("<radfiled3d.PolarFieldAccessor (voxels: ") + std::to_string(voxels) + std::string(")>");
		    })
			.def("access_voxel_by_coord", [](const PolarFieldAccessor& self, const py::bytes& bytes, const std::string& channel_name, const std::string& layer_name, const glm::vec2& coord) {
                auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
			    return encapsulate_voxel(self.accessVoxelRawByCoord(stream, channel_name, layer_name, coord));
			});

		py::class_<v1::PolarFieldAccessor, std::shared_ptr<v1::PolarFieldAccessor>, storage::PolarFieldAccessor>(m, "PolarFieldAccessorV1")
            .def(py::pickle(
                [](const storage::v1::PolarFieldAccessor& self) {
                    auto data = FieldAccessor::Serialize(&self);
                    return FieldAccessorPickleTuple(self.getFieldType(), data);
                },
                [](const FieldAccessorPickleTuple& t) {
                    FieldType type = std::get<0>(t);
                    if (type != FieldType::Polar) {
                        throw RadFiled3DError("Unsupported field type: " + std::to_string(static_cast<int>(type)));
                    }
                    if (std::get<1>(t).size() == 0) {
                        throw RadFiled3DError("Empty data");
                    }
                    return std::dynamic_pointer_cast<storage::v1::PolarFieldAccessor>(FieldAccessor::Deserialize(std::get<1>(t)));
                }
            ))
            .def("get_voxel_count", [](const v1::PolarFieldAccessor& self) {
                return self.getVoxelCount();
            })
            .def("get_field_type", [](const v1::PolarFieldAccessor& self) {
                return self.getFieldType();
            })
			.def("__repr__", [](const v1::PolarFieldAccessor& a) {
			    auto voxels = a.getVoxelCount();
			    return std::string("<radfiled3d.PolarFieldAccessorV1 (voxels: ") + std::to_string(voxels) + std::string(")>");
			});

        py::class_<storage::FieldStore>(m, "FieldStore")
            .def_static("ensure_registered_stores", &storage::FieldStore::ensure_registered_stores)
            .def_static("enable_file_lock_synchronization", &storage::FieldStore::enable_file_lock_synchronization)
            .def_static("get_store_version", static_cast<storage::StoreVersion(*)(const std::string&)>(&storage::FieldStore::get_store_version))
            .def_static("load", static_cast<std::shared_ptr<IRadiationField>(*)(const std::string&)>(&FieldStore::load))
            .def_static("load_from_buffer", [](const std::string& bytes) {
                std::istringstream stream(bytes);
                return FieldStore::load(stream);
            })
            .def_static("load_metadata", static_cast<std::shared_ptr<storage::RadiationFieldMetadata>(*)(const std::string&)>(&FieldStore::load_metadata))
            .def_static("peek_metadata", static_cast<std::shared_ptr<storage::RadiationFieldMetadata>(*)(const std::string&)>(&FieldStore::peek_metadata))
            .def_static("load_metadata_from_buffer", [](const std::string& bytes) {
                std::istringstream stream(bytes);
                return FieldStore::load_metadata(stream);
            })
            .def_static("peek_metadata_from_buffer", [](const std::string& bytes) {
                std::istringstream stream(bytes);
                return FieldStore::peek_metadata(stream);
            })
            .def_static("store", &FieldStore::store, py::arg("field"), py::arg("metadata"), py::arg("file"), py::arg("version") = StoreVersion::V1)
            .def_static("join", &FieldStore::join, py::arg("field"), py::arg("metadata"), py::arg("file"), py::arg("join_mode") = FieldJoinMode::Add, py::arg("check_mode") = FieldJoinCheckMode::MetadataSimulationSimilar, py::arg("fallback_version") = StoreVersion::V1)
            .def_static("peek_field_type", &FieldStore::peek_field_type)
            .def_static("construct_field_accessor", [](const std::string& file) {
			    std::ifstream stream = storage::open_file_for_reading(file);
                return FieldStore::construct_accessor(stream);
            })
            .def_static("construct_field_accessor_from_buffer", [](const py::bytes& bytes) {
			    auto _bv = bytes_view(bytes); MemReadBuf _mb(_bv.first, _bv.second); std::istream stream(&_mb);
                return FieldStore::construct_accessor(stream);
            })
            .def_static("load_single_grid_layer", [](const std::string& file, const std::string& channel_name, const std::string& layer_name) -> std::shared_ptr<VoxelGrid> {
			    std::ifstream buffer = storage::open_file_for_reading(file);
                auto accessor = FieldStore::construct_accessor(buffer);

				if (accessor->getFieldType() != radfiled3d::FieldType::Cartesian) {
					throw RadFiled3DError("Field is not of type Cartesian");
				}

				return std::dynamic_pointer_cast<CartesianFieldAccessor>(accessor)->accessLayer(buffer, channel_name, layer_name);
            })
			.def_static("load_single_grid_layer_from_buffer", [](const std::string& bytes, const std::string& channel_name, const std::string& layer_name) -> std::shared_ptr<VoxelGrid> {
			    std::istringstream stream(bytes);
				auto accessor = FieldStore::construct_accessor(stream);

				if (accessor->getFieldType() != radfiled3d::FieldType::Cartesian) {
					throw RadFiled3DError("Field is not of type Cartesian");
				}

				return std::dynamic_pointer_cast<CartesianFieldAccessor>(accessor)->accessLayer(stream, channel_name, layer_name);
		    })
            .def_static("load_single_polar_layer", [](const std::string& file, const std::string& channel_name, const std::string& layer_name) -> std::shared_ptr<PolarSegments> {
			    std::ifstream buffer = storage::open_file_for_reading(file);
			    auto accessor = FieldStore::construct_accessor(buffer);

				if (accessor->getFieldType() != radfiled3d::FieldType::Polar) {
					throw RadFiled3DError("Field is not of type Polar");
				}

			    return std::dynamic_pointer_cast<PolarFieldAccessor>(accessor)->accessLayer(buffer, channel_name, layer_name);
            })
            .def_static("load_single_polar_layer_from_buffer", [](const std::string& bytes, const std::string& channel_name, const std::string& layer_name) -> std::shared_ptr<PolarSegments> {
			    std::istringstream stream(bytes);
			    auto accessor = FieldStore::construct_accessor(stream);

				if (accessor->getFieldType() != radfiled3d::FieldType::Polar) {
					throw RadFiled3DError("Field is not of type Polar");
				}

			    return std::dynamic_pointer_cast<PolarFieldAccessor>(accessor)->accessLayer(stream, channel_name, layer_name);
			}, py::arg("bytes"), py::arg("channel_name"), py::arg("layer_name"));


        // Datasets helper bindings
        py::class_<VoxelCollectionRequest>(m, "VoxelCollectionRequest")
            .def(py::init<const std::string&, const std::vector<size_t>&>(), py::arg("file_path"), py::arg("voxel_indices"))
            .def_readonly("file_path", &VoxelCollectionRequest::filePath)
            .def_readonly("voxel_indices", &VoxelCollectionRequest::voxelIndices)
            .def("__repr__", [](const VoxelCollectionRequest& a) {
                return std::string("<radfiled3d.VoxelCollectionRequest (requested voxels per layer: ") + std::to_string(a.voxelIndices.size()) + std::string(")>");
            });

        py::class_<VoxelCollection, std::shared_ptr<VoxelCollection>>(m, "VoxelCollection")
            .def("get_as_ndarray", [](std::shared_ptr<VoxelCollection>& self, const std::string& channel, const std::string& layer, bool copy) {
			    auto channel_it = self->channels.find(channel);
                if (channel_it == self->channels.end())
					throw RadFiled3DError("Channel '" + channel + "' not found in VoxelCollection");
				auto layer_it = channel_it->second.layers.find(layer);
				if (layer_it == channel_it->second.layers.end())
					throw RadFiled3DError("Layer '" + layer + "' not found in channel '" + channel + "'");

                const typing::DType type = typing::Helper::get_dtype(layer_it->second.voxels[0]->get_type());
                char* data_buffer = self->extract_data_buffer_from(channel, layer);
                size_t voxel_count = self->channels.begin()->second.layers.begin()->second.voxels.size();

                switch (type) {
                    case typing::DType::Float:
                        return create_owning_py_array<float>(data_buffer, voxel_count, sizeof(float));
#if RADFILED3D_HAS_FLOAT16
                    case typing::DType::Float16:
                        return create_owning_py_array<radfiled3d::typing::float16>(data_buffer, voxel_count, sizeof(radfiled3d::typing::float16));
#endif
                    case typing::DType::Double:
                        return create_owning_py_array<double>(data_buffer, voxel_count, sizeof(double));
                    case typing::DType::Int:
                        return create_owning_py_array<int>(data_buffer, voxel_count, sizeof(int));
                    case typing::DType::Char:
                        return create_owning_py_array<int8_t>(data_buffer, voxel_count, sizeof(char));
                    case typing::DType::Byte:
                        return create_owning_py_array<uint8_t>(data_buffer, voxel_count, sizeof(uint8_t));
                    case typing::DType::UInt64:
                        return create_owning_py_array<uint64_t>(data_buffer, voxel_count, sizeof(uint64_t));
                    case typing::DType::Int64:
                        return create_owning_py_array<int64_t>(data_buffer, voxel_count, sizeof(int64_t));
                    case typing::DType::UInt32:
                        return create_owning_py_array<unsigned long>(data_buffer, voxel_count, sizeof(unsigned long));
                }

                const size_t element_size = layer_it->second.voxels[0]->get_bytes();
                return create_owning_py_array<float>(data_buffer, voxel_count, element_size);
            }, py::arg("channel"), py::arg("layer"), py::arg("copy") = false)
            .def("__repr__", [](const VoxelCollection& a) {
                size_t vx_count = 0;
                for (auto itr = a.channels.begin(); itr != a.channels.end(); ++itr) {
                    for (auto litr = itr->second.layers.begin(); litr != itr->second.layers.end(); ++litr) {
                        vx_count += litr->second.voxels.size();
                    }
                }
                return std::string("<radfiled3d.VoxelCollection (voxels: ") + std::to_string(vx_count) + std::string(")>");
            });

        py::class_<VoxelCollectionAccessor>(m, "VoxelCollectionAccessor")
            .def(py::init<std::shared_ptr<storage::FieldAccessor>, const std::vector<std::string>&, const std::vector<std::string>&>(), py::arg("accessor"), py::arg("channels"), py::arg("layers"))
            .def("access", &VoxelCollectionAccessor::access, py::arg("requests"));


        py::class_<GridTracer, std::shared_ptr<GridTracer>>(m, "GridTracer")
            .def("trace", &GridTracer::trace, py::arg("p1"), py::arg("p2"))
            .def("trace_with_path_fractions", [](GridTracer& tracer, const glm::vec3& p1, const glm::vec3& p2) {
                std::vector<std::tuple<size_t, float, bool, bool>> out;
                for (const TracedVoxel& v : tracer.trace_with_path_fractions(p1, p2))
                    out.emplace_back(v.index, v.path_fraction, v.counted, v.starts_segment);
                return out;
            }, py::arg("p1"), py::arg("p2"));

		py::class_<SamplingGridTracer, std::shared_ptr<SamplingGridTracer>, GridTracer>(m, "SamplingGridTracer")
			.def("trace", &SamplingGridTracer::trace, py::arg("p1"), py::arg("p2"));

		py::class_<BresenhamGridTracer, std::shared_ptr<BresenhamGridTracer>, GridTracer>(m, "BresenhamGridTracer")
			.def("trace", &BresenhamGridTracer::trace, py::arg("p1"), py::arg("p2"));

		py::class_<LinetracingGridTracer, std::shared_ptr<LinetracingGridTracer>, GridTracer>(m, "LinetracingGridTracer")
			.def("trace", &LinetracingGridTracer::trace, py::arg("p1"), py::arg("p2"));

		py::class_<PyGridTracerFactory>(m, "GridTracerFactory")
			.def_static("construct", &PyGridTracerFactory::construct, py::arg("field"), py::arg("algorithm") = GridTracerAlgorithm::SAMPLING);
}