#![no_main]

#[path = "../../src/arans.rs"]
mod arans;
// Keep the division-based implementation as a byte-for-byte reference.
#[path = "arans_enc.rs"]
mod reference;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let encoded = arans::encode_stream(data);
    assert_eq!(encoded, reference::encode_stream(data));
    assert_eq!(data, arans::decode_stream(&encoded).unwrap());
    assert_eq!(data, reference::decode_stream(&encoded).unwrap());
});
