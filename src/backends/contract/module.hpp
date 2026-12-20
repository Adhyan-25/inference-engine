#pragma once

#include "module.h"
#include <cstdint>
#include <memory>
#include <new>
#include <utility>

namespace inference::contract {

// Run inside the exporting module, before returning through its C entry point.
template<class F>
std::int32_t guard(F&& operation) noexcept {
    try {
        return operation();
    } catch (const std::bad_alloc&) {
        return IE_OUT_OF_MEMORY;
    } catch (...) {
        return IE_FAILURE;
    }
}

inline bool compatible(const ie_module_v1& table) noexcept {
    return table.version == IE_MODULE_V1 && table.size_bytes == sizeof(table)
        && table.open && table.release;
}

inline std::int32_t publish(const ie_module_v1& table, std::uint32_t version,
                            std::uint32_t capacity, void* out) noexcept {
    if (!out || version != IE_MODULE_V1 || capacity < sizeof(table) || !compatible(table))
        return IE_INCOMPATIBLE;
    *static_cast<ie_module_v1*>(out) = table;
    return IE_OK;
}

using Device = std::unique_ptr<ie_device, ie_release_fn>;
struct DeviceResult {
    std::int32_t status;
    Device device{nullptr, nullptr};
};

[[nodiscard]] inline DeviceResult open_device(ie_query_fn query, std::uint32_t ordinal) noexcept {
    if (!query) return {IE_INCOMPATIBLE};
    ie_module_v1 table{};
    auto status = query(IE_MODULE_V1, sizeof(table), &table);
    if (status != IE_OK) return {status};
    if (!compatible(table)) return {IE_INCOMPATIBLE};

    ie_device* raw = nullptr;
    status = table.open(ordinal, &raw);
    Device owner{raw, table.release};
    if (status != IE_OK) return {status};
    if (!owner) return {IE_FAILURE};
    return {IE_OK, std::move(owner)};
}

} // namespace inference::contract
