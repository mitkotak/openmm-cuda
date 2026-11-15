#ifndef OPENMM_CUDAFORCE_SAFETENSORS_READER_H_
#define OPENMM_CUDAFORCE_SAFETENSORS_READER_H_

// Reader of the safetensors format (https://github.com/huggingface/safetensors):
// an 8-byte little-endian header length N, N bytes of JSON
// {"name": {"dtype": "F32", "shape": [..], "data_offsets": [begin, end]}, ...,
//  "__metadata__": {"key": "value"}}, then the tensor bytes.  Every tensor is
// validated (known dtype, offsets inside the data, bytes == shape x itemsize).

#include "CUDAKernelTypes.h"
#include <cstdint>
#include <string>
#include <vector>

namespace CUDAForcePlugin {

struct SafetensorsTensor {
    std::string name;
    int32_t dtype;                 // CUDAKernelDType
    std::vector<int64_t> shape;
    int64_t begin;                 // byte offset into SafetensorsFile::data
    int64_t nbytes;
};

struct SafetensorsFile {
    std::vector<SafetensorsTensor> tensors;   // in file order
    std::vector<char> data;
};

/** Throws OpenMMException naming `path` on any malformed input. */
SafetensorsFile readSafetensors(const std::string& path);

/** Bytes per element of a CUDAKernelDType. */
int dtypeSize(int32_t dtype);

} // namespace CUDAForcePlugin

#endif
