#ifndef IE_TOKENIZER_BRIDGE_H
#define IE_TOKENIZER_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ie_tok ie_tok;
enum { IE_TOK_ABI = 1, IE_TOK_OK = 0, IE_TOK_INVALID = 1, IE_TOK_SHORT = 2,
       IE_TOK_FAILURE = 3, IE_TOK_PANIC = 4 };

/* Private C ABI. Pass a null-initialized slot. The module owns its allocation.
   Close after all calls return. A second close on the cleared slot is safe. */
int32_t ie_tok_open(uint32_t version, const uint8_t* json, uint64_t bytes, ie_tok** slot);
int32_t ie_tok_close(ie_tok** slot);

/* All ranges are borrowed, aligned, non-overlapping and valid for the call.
   A zero-length range may be null. Capacity and used count elements, not bytes
   of the ID array. IE_TOK_SHORT sets the required size without partial output.
   UTF-8 is length-delimited. No NUL terminator is appended. */
int32_t ie_tok_encode(const ie_tok*, const uint8_t* text, uint64_t bytes,
                      uint32_t* out, uint64_t capacity, uint64_t* used);
int32_t ie_tok_decode(const ie_tok*, const uint32_t* ids, uint64_t count,
                      uint8_t* out, uint64_t capacity, uint64_t* used);
int32_t ie_tok_normalize(const ie_tok*, const uint8_t* text, uint64_t bytes,
                         uint8_t* out, uint64_t capacity, uint64_t* used);

#ifdef __cplusplus
}
#endif
#endif
