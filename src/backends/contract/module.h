#ifndef INFERENCE_MODULE_H
#define INFERENCE_MODULE_H

#include <stdint.h>

#ifdef _WIN32
#define IE_CALL __cdecl
#else
#define IE_CALL
#endif

#ifdef __cplusplus
#define IE_NOEXCEPT noexcept
extern "C" {
#else
#define IE_NOEXCEPT
#endif

#define IE_MODULE_V1 UINT32_C(1)
#define IE_OK INT32_C(0)
#define IE_INCOMPATIBLE INT32_C(1)
#define IE_OUT_OF_MEMORY INT32_C(2)
#define IE_FAILURE INT32_C(3)

typedef struct ie_device ie_device;

/* Every non-null output transfers one release obligation, even on failure. */
typedef int32_t (IE_CALL *ie_open_fn)(uint32_t ordinal, ie_device** out) IE_NOEXCEPT;
typedef void (IE_CALL *ie_release_fn)(ie_device* device) IE_NOEXCEPT;

typedef struct ie_module_v1 {
    uint32_t version;
    uint32_t size_bytes;
    ie_open_fn open;
    ie_release_fn release;
} ie_module_v1;

/* The provider exports ie_module_query. The caller owns the destination. */
typedef int32_t (IE_CALL *ie_query_fn)(uint32_t version, uint32_t capacity,
                                     void* out) IE_NOEXCEPT;
int32_t IE_CALL ie_module_query(uint32_t version, uint32_t capacity, void* out) IE_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#undef IE_NOEXCEPT
#endif
