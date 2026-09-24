#pragma once

#include "tlrc/nvcomp_codec.h"
#include "common/enum_domain.h"

namespace tlrc::nvcomp_codec {

inline constexpr std::pair<const char*, CodecAlgorithm> kCodecAlgorithms[] = {
    {"ANS", CodecAlgorithm::ANS}, {"BITCOMP", CodecAlgorithm::BITCOMP},
    {"CASCADED", CodecAlgorithm::CASCADED}, {"GDEFLATE", CodecAlgorithm::GDEFLATE},
    {"DEFLATE", CodecAlgorithm::DEFLATE}, {"LZ4", CodecAlgorithm::LZ4},
    {"SNAPPY", CodecAlgorithm::SNAPPY}, {"ZSTD", CodecAlgorithm::ZSTD}};
inline constexpr std::pair<const char*, DataType> kDataTypes[] = {
    {"CHAR", DataType::CHAR}, {"UCHAR", DataType::UCHAR},
    {"SHORT", DataType::SHORT}, {"USHORT", DataType::USHORT},
    {"INT", DataType::INT}, {"UINT", DataType::UINT},
    {"LONGLONG", DataType::LONGLONG}, {"ULONGLONG", DataType::ULONGLONG},
    {"FLOAT16", DataType::FLOAT16}, {"FLOAT8_E4M3", DataType::FLOAT8_E4M3}};
inline constexpr std::pair<const char*, ANSCompressionType> kAnsSchemes[] = {
    {"AUTO", ANSCompressionType::AUTO}, {"RANS", ANSCompressionType::RANS}};
inline constexpr std::pair<const char*, BitcompAlgorithm> kBitcompAlgorithms[] = {
    {"DEFAULT", BitcompAlgorithm::DEFAULT}, {"SPARSE", BitcompAlgorithm::SPARSE}};
inline constexpr std::pair<const char*, DeflateAlgorithm> kDeflateAlgorithms[] = {
    {"ENTROPY_ONLY", DeflateAlgorithm::ENTROPY_ONLY},
    {"LOW_COMPRESSION", DeflateAlgorithm::LOW_COMPRESSION},
    {"MEDIUM_COMPRESSION", DeflateAlgorithm::MEDIUM_COMPRESSION},
    {"RESERVED_MEDIUM", DeflateAlgorithm::RESERVED_MEDIUM},
    {"HIGH_COMPRESSION", DeflateAlgorithm::HIGH_COMPRESSION},
    {"MAX_COMPRESSION", DeflateAlgorithm::MAX_COMPRESSION}};
inline constexpr std::pair<const char*, BatchedCodecBackend> kCodecBackends[] = {
    {"LOW_LEVEL", BatchedCodecBackend::LOW_LEVEL}};

// Valid enum membership is distinct from what the current backend can execute.
void validate_low_level_features(const CodecOptions& opts);
void validate_cascaded_internal_chunk_bytes(int bytes);
void validate_codec_backend(BatchedCodecBackend backend);
std::size_t codec_element_bytes(DataType type);

enum class DecompressBackend { DEFAULT, CUDA, HARDWARE };
// One parser is used by validation and vendor conversion. It does not mutate opts.
DecompressBackend parse_decompress_backend(const std::string& value);

}  // namespace tlrc::nvcomp_codec
