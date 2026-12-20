//! Private, offline Tokenizers adapter. The C header defines the memory contract.
use std::{panic::{catch_unwind, AssertUnwindSafe}, ptr, slice, str};
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

const INVALID: i32 = 1;
const SHORT: i32 = 2;
const FAILURE: i32 = 3;
const PANIC: i32 = 4;
type Status = Result<(), i32>;

fn guard(f: impl FnOnce() -> Status) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(code)) => code,
        Err(payload) => {
            // Dropping an arbitrary panic payload can itself unwind.
            std::mem::forget(payload);
            PANIC
        }
    }
}

// The caller guarantees a live, aligned allocation for each nonempty range.
unsafe fn input<'a, T>(data: *const T, count: u64) -> Result<&'a [T], i32> {
    if count == 0 { return Ok(&[]); }
    if data.is_null() || count > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(INVALID);
    }
    Ok(slice::from_raw_parts(data, count as usize))
}

unsafe fn output<T: Copy>(values: &[T], out: *mut T, cap: u64, used: *mut u64) -> Status {
    let length = values.len() as u64;
    *used = length;
    if length > cap { return Err(SHORT); }
    if length != 0 {
        if out.is_null() { return Err(INVALID); }
        ptr::copy_nonoverlapping(values.as_ptr(), out, values.len());
    }
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn ie_tok_open(version: u32, data: *const u8, len: u64,
                                      out: *mut *mut Tokenizer) -> i32 {
    guard(|| {
        if out.is_null() || !(*out).is_null() || version != 1 || len > 32 * 1024 * 1024 {
            return Err(INVALID);
        }
        let mut tok = Tokenizer::from_bytes(input(data, len)?).map_err(|_| FAILURE)?;
        // Always return the complete sequence, even if a source file requests truncation.
        tok.with_truncation(None).map_err(|_| FAILURE)?;
        tok.with_padding(None);
        *out = Box::into_raw(Box::new(tok));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn ie_tok_close(handle: *mut *mut Tokenizer) -> i32 {
    guard(|| {
        if handle.is_null() { return Err(INVALID); }
        let token = ptr::replace(handle, ptr::null_mut());
        if !token.is_null() { drop(Box::from_raw(token)); }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn ie_tok_encode(tok: *const Tokenizer, data: *const u8, len: u64,
                                       ids: *mut u32, capacity: u64, used: *mut u64) -> i32 {
    guard(|| {
        *used.as_mut().ok_or(INVALID)? = 0;
        let tok = tok.as_ref().ok_or(INVALID)?;
        let text = str::from_utf8(input(data, len)?).map_err(|_| INVALID)?;
        let result = tok.encode_fast(text, false).map_err(|_| FAILURE)?;
        output(result.get_ids(), ids, capacity, used)
    })
}

#[no_mangle]
pub unsafe extern "C" fn ie_tok_decode(tok: *const Tokenizer, ids: *const u32, len: u64,
                                       out: *mut u8, capacity: u64, used: *mut u64) -> i32 {
    guard(|| {
        *used.as_mut().ok_or(INVALID)? = 0;
        let tok = tok.as_ref().ok_or(INVALID)?;
        let ids = input(ids, len)?;
        // Tokenizers silently skips unknown IDs when decoding.
        if ids.iter().any(|&id| tok.id_to_token(id).is_none()) { return Err(INVALID); }
        let result = tok.decode(ids, false).map_err(|_| FAILURE)?;
        output(result.as_bytes(), out, capacity, used)
    })
}

#[no_mangle]
pub unsafe extern "C" fn ie_tok_normalize(tok: *const Tokenizer, data: *const u8, len: u64,
                                          out: *mut u8, capacity: u64, used: *mut u64) -> i32 {
    guard(|| {
        *used.as_mut().ok_or(INVALID)? = 0;
        let tok = tok.as_ref().ok_or(INVALID)?;
        let text = str::from_utf8(input(data, len)?).map_err(|_| INVALID)?;
        let mut normalized = NormalizedString::from(text);
        if let Some(normalizer) = tok.get_normalizer() {
            normalizer.normalize(&mut normalized).map_err(|_| FAILURE)?;
        }
        output(normalized.get().as_bytes(), out, capacity, used)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panic_stays_inside_the_module() {
        assert_eq!(guard(|| panic!("injected failure")), PANIC);
        assert_eq!(guard(|| Ok(())), 0);
    }
}
