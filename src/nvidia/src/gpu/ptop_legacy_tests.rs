use super::*;

/// Builds a PTOP table from (type, runlist, instance) engines: DATA, ENUM, ENGINE_TYPE.
fn table(engines: &[(u32, u32, u32)]) -> [u32; 64] {
    let mut words = [0u32; 64];
    let mut i = 0;
    for &(t, rl, inst) in engines {
        words[i] = 0x8000_0000 | inst << 26 | 1;
        words[i + 1] = 0x8000_0000 | rl << 21 | 0x10 | 2;
        words[i + 2] = t << 2 | 3;
        i += 3;
    }
    words
}

#[test]
fn m40_table_puts_ce2_on_the_gr_runlist() {
    let words = table(&[
        (TOP_GR, 0, 0),
        (TOP_CE0, 4, 0),
        (0x02, 5, 0),
        (TOP_CE2, 0, 0),
        (TOP_NVDEC, 1, 0),
        (TOP_SEC, 3, 0),
        (TOP_NVENC0, 2, 0),
        (TOP_NVENC1, 6, 0),
    ]);
    let rl = runlists(|addr| words[((addr - 0x2_2700) / 4) as usize]).unwrap();
    assert_eq!(rl.get(0x01), Some(0));
    assert_eq!(rl.get(0x09), Some(4));
    assert_eq!(rl.get(0x0a), Some(5));
    assert_eq!(rl.get(0x0b), Some(0));
    assert_eq!(rl.get(0x13), Some(1));
    assert_eq!(rl.get(0x1b), Some(2));
    assert_eq!(rl.get(0x1c), Some(6));
    assert_eq!(rl.get(0x26), Some(3));
    assert_eq!(rl.get(0x0c), None);
}

#[test]
fn pascal_ce_entries_use_the_instance() {
    let words = table(&[(TOP_GR, 0, 0), (TOP_CE, 0, 2), (TOP_CE, 3, 0)]);
    let rl = runlists(|addr| words[((addr - 0x2_2700) / 4) as usize]).unwrap();
    assert_eq!(rl.get(0x0b), Some(0));
    assert_eq!(rl.get(0x09), Some(3));
}

#[test]
fn a_pri_error_is_not_an_empty_table() {
    assert_eq!(runlists(|_| 0xbad0_0100), None);
    assert_eq!(runlists(|_| u32::MAX), None);
    assert_eq!(runlists(|_| 0), Some(Runlists::empty()));
}

#[test]
fn nvenc_instances_map_to_their_own_engines() {
    let words = table(&[(TOP_NVENC0, 2, 0), (TOP_NVENC0, 6, 1), (TOP_NVENC0, 7, 2)]);
    let rl = runlists(|addr| words[((addr - 0x2_2700) / 4) as usize]).unwrap();
    assert_eq!(rl.get(0x1b), Some(2));
    assert_eq!(rl.get(0x1c), Some(6));
    assert_eq!(rl.get(0x1d), Some(7));
}
