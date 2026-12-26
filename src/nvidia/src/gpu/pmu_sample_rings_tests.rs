use super::*;

/// The request `_nv052316rm` hands to `_nv052461rm` for a buffer at 0x5000000, from
/// `tools/check_gpu_pmu_sample_rings_binary.py`.
#[test]
fn request_is_the_originals() {
    let oracle = include_str!("pmu_sample_rings_vectors.txt").trim();
    assert_eq!(oracle.len(), 2 * REQUEST_BYTES);
    for (at, byte) in request(0x500_0000).into_iter().enumerate() {
        let want = u8::from_str_radix(&oracle[2 * at..2 * at + 2], 16);
        assert_eq!(want, Ok(byte), "byte {at:#x}");
    }
}

#[test]
fn rings_follow_each_other_inside_the_buffer() {
    let end = RINGS.iter().fold(0, |end, &(_, offset, bytes)| {
        assert_eq!(offset, end);
        offset + bytes
    });
    assert!(end <= BUFFER_BYTES);
}

#[test]
fn answer_is_the_word_after_the_header() {
    let mut reply = request(0);
    idx::put_u32(&mut reply, 0x10, 0x184c);
    assert_eq!(write_positions(&reply), 0x184c);
}
