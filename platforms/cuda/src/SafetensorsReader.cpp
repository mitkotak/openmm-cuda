#include "SafetensorsReader.h"
#include "openmm/OpenMMException.h"
#include <cctype>
#include <fstream>
#include <map>

using namespace CUDAForcePlugin;
using namespace OpenMM;
using namespace std;

namespace {

const map<string, int32_t> kDTypes = {
    {"F32", CUDAKernelFloat32}, {"F64", CUDAKernelFloat64}, {"I32", CUDAKernelInt32},
    {"I64", CUDAKernelInt64}, {"F16", CUDAKernelFloat16}, {"BF16", CUDAKernelBFloat16},
    {"I8", CUDAKernelInt8}, {"U8", CUDAKernelUInt8}, {"I16", CUDAKernelInt16},
    {"U16", CUDAKernelUInt16}, {"U32", CUDAKernelUInt32}, {"U64", CUDAKernelUInt64},
    {"BOOL", CUDAKernelBool},
};

// The JSON subset of a safetensors header: objects, arrays, strings,
// non-negative integers; anything else is skipped as a value or refused.
class Json {
public:
    Json(const string& text, const string& path) : text(text), path(path) {}

    void fail(const string& what) const {
        throw OpenMMException("CUDAForce: malformed safetensors file '" + path + "': " + what);
    }
    void space() {
        while (at < text.size() && isspace(static_cast<unsigned char>(text[at])))
            ++at;
    }
    bool peek(char c) {
        space();
        return at < text.size() && text[at] == c;
    }
    void expect(char c) {
        if (!peek(c))
            fail(string("expected '") + c + "'");
        ++at;
    }
    string str() {
        expect('"');
        string out;
        while (at < text.size() && text[at] != '"') {
            char c = text[at++];
            if (c == '\\') {
                if (at >= text.size())
                    fail("unterminated escape");
                char e = text[at++];
                const string simple = "\"\\/bfnrt", value = "\"\\/\b\f\n\r\t";
                size_t k = simple.find(e);
                if (k != string::npos)
                    out += value[k];
                else if (e == 'u' && at + 4 <= text.size()) {
                    unsigned code = stoul(text.substr(at, 4), nullptr, 16);
                    at += 4;
                    if (code > 0x7f)
                        fail("non-ASCII \\u escape in a name");
                    out += static_cast<char>(code);
                }
                else
                    fail("bad escape");
            }
            else
                out += c;
        }
        expect('"');
        return out;
    }
    int64_t integer() {
        space();
        size_t start = at;
        while (at < text.size() && isdigit(static_cast<unsigned char>(text[at])))
            ++at;
        if (start == at || at - start > 18)
            fail("expected a non-negative integer");
        return stoll(text.substr(start, at - start));
    }
    vector<int64_t> integers() {
        vector<int64_t> out;
        expect('[');
        if (!peek(']'))
            do out.push_back(integer()); while (comma());
        expect(']');
        return out;
    }
    bool comma() {
        if (!peek(','))
            return false;
        ++at;
        return true;
    }
    void skip() {
        space();
        if (peek('"'))
            str();
        else if (peek('{') || peek('[')) {
            char close = text[at] == '{' ? '}' : ']';
            bool object = close == '}';
            ++at;
            if (!peek(close))
                do {
                    if (object) {
                        str();
                        expect(':');
                    }
                    skip();
                } while (comma());
            expect(close);
        }
        else {
            size_t start = at;
            while (at < text.size() && (isalnum(static_cast<unsigned char>(text[at])) ||
                    text[at] == '-' || text[at] == '+' || text[at] == '.'))
                ++at;
            if (start == at)
                fail("unexpected character");
        }
    }
    void end() {
        space();
        if (at != text.size())
            fail("trailing characters after the header");
    }

private:
    const string& text;
    const string& path;
    size_t at = 0;
};

} // namespace

int CUDAForcePlugin::dtypeSize(int32_t dtype) {
    switch (dtype) {
        case CUDAKernelFloat64: case CUDAKernelInt64: case CUDAKernelUInt64: return 8;
        case CUDAKernelFloat32: case CUDAKernelInt32: case CUDAKernelUInt32: return 4;
        case CUDAKernelFloat16: case CUDAKernelBFloat16: case CUDAKernelInt16: case CUDAKernelUInt16: return 2;
        case CUDAKernelInt8: case CUDAKernelUInt8: case CUDAKernelBool: return 1;
    }
    throw OpenMMException("CUDAForce: unknown dtype " + to_string(dtype));
}

SafetensorsFile CUDAForcePlugin::readSafetensors(const string& path) {
    ifstream file(path, ios::binary | ios::ate);
    if (!file)
        throw OpenMMException("CUDAForce: cannot open safetensors file '" + path + "'");
    const int64_t size = file.tellg();
    file.seekg(0);
    unsigned char prefix[8] = {};
    if (size < 8 || !file.read(reinterpret_cast<char*>(prefix), 8))
        throw OpenMMException("CUDAForce: malformed safetensors file '" + path + "': shorter than 8 bytes");
    uint64_t headerBytes = 0;
    for (int i = 7; i >= 0; --i)
        headerBytes = (headerBytes << 8) | prefix[i];
    if (headerBytes > static_cast<uint64_t>(size - 8))
        throw OpenMMException("CUDAForce: malformed safetensors file '" + path + "': header past the end");
    string header(headerBytes, '\0');
    file.read(&header[0], headerBytes);
    SafetensorsFile out;
    out.data.resize(size - 8 - headerBytes);
    if (!file.read(out.data.data(), out.data.size()))
        throw OpenMMException("CUDAForce: cannot read safetensors file '" + path + "'");

    Json json(header, path);
    json.expect('{');
    if (!json.peek('}'))
        do {
            string name = json.str();
            json.expect(':');
            if (name == "__metadata__") {
                json.skip();
                continue;
            }
            SafetensorsTensor tensor{name, -1, {}, -1, -1};
            vector<int64_t> offsets;
            bool shapeSeen = false;
            json.expect('{');
            if (!json.peek('}'))
                do {
                    string field = json.str();
                    json.expect(':');
                    if (field == "dtype") {
                        auto found = kDTypes.find(json.str());
                        if (found == kDTypes.end())
                            json.fail("tensor '" + name + "' has an unknown dtype");
                        tensor.dtype = found->second;
                    }
                    else if (field == "shape") {
                        tensor.shape = json.integers();
                        shapeSeen = true;
                    }
                    else if (field == "data_offsets")
                        offsets = json.integers();
                    else
                        json.skip();
                } while (json.comma());
            json.expect('}');
            if (tensor.dtype < 0 || !shapeSeen || offsets.size() != 2)
                json.fail("tensor '" + name + "' needs dtype, shape and two data_offsets");
            if (tensor.shape.size() > CUDAKernelMaxRank)
                json.fail("tensor '" + name + "' has more than 8 dimensions");
            if (offsets[0] > offsets[1] || offsets[1] > static_cast<int64_t>(out.data.size()))
                json.fail("tensor '" + name + "' lies outside the data");
            int64_t elements = 1;
            for (int64_t extent : tensor.shape) {
                if (extent != 0 && elements > INT64_MAX / extent)
                    json.fail("tensor '" + name + "' is too large");
                elements *= extent;
            }
            tensor.begin = offsets[0];
            tensor.nbytes = offsets[1] - offsets[0];
            if (elements > INT64_MAX / 8 || elements * dtypeSize(tensor.dtype) != tensor.nbytes)
                json.fail("tensor '" + name + "' byte count does not match its shape");
            for (const SafetensorsTensor& other : out.tensors)
                if (other.name == name)
                    json.fail("tensor '" + name + "' appears twice");
            out.tensors.push_back(tensor);
        } while (json.comma());
    json.expect('}');
    json.end();
    return out;
}
