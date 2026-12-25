//! KernelGraphics controls the kernel side answers from the GR static info it loads from GSP-RM
//! (`kgraphicsLoadStaticInfo_KERNEL`).
use crate::le::idx;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// `NV2080_CTRL_CMD_GR_GET_SM_ISSUE_THROTTLE_CTRL` (flags 0x8, no ROUTE_TO_PHYSICAL: CPU-RM's).
pub const CMD_GET_SM_ISSUE_THROTTLE_CTRL: u32 = 0x2080_123d;
/// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_SM_ISSUE_THROTTLE_CTRL`: GSP-RM's static list, one per GR engine.
pub const CMD_INTERNAL_STATIC_GET_SM_ISSUE_THROTTLE_CTRL: u32 = 0x2080_0b05;
/// `NV2080_CTRL_GR_SM_ISSUE_THROTTLE_CTRL_MAX_LIST_SIZE`.
pub const SM_ISSUE_THROTTLE_MAX_LIST: u32 = 0xff;
/// One list: `smIssueThrottleCtrlListSize` and 255 `{ index, data }` pairs. Both the control's parameters
/// (`NV2080_CTRL_GR_GET_SM_ISSUE_THROTTLE_CTRL_PARAMS`) and one GR engine's static entry
/// (`NV2080_CTRL_INTERNAL_STATIC_GR_SM_ISSUE_THROTTLE_CTRL`) have this layout.
pub const SM_ISSUE_THROTTLE_LIST_BYTES: usize = 4 + 8 * SM_ISSUE_THROTTLE_MAX_LIST as usize;
/// The internal query's parameters: a list for each of `NV2080_CTRL_INTERNAL_GR_MAX_ENGINES` (8) GR engines.
pub const INTERNAL_STATIC_SM_ISSUE_THROTTLE_BYTES: usize = 8 * SM_ISSUE_THROTTLE_LIST_BYTES;

/// `findSmIssueThrottleCtrl` (580.178.04 `kernel_graphics.c:3337-3353`): the data of the first static entry with
/// `index`.
fn find_sm_issue_throttle(table: &[u8], index: u32) -> Option<u32> {
    let count = idx::u32(table, 0).min(SM_ISSUE_THROTTLE_MAX_LIST) as usize;
    (0..count)
        .find(|&i| idx::u32(table, 4 + 8 * i) == index)
        .map(|i| idx::u32(table, 8 + 8 * i))
}

/// `subdeviceCtrlCmdKGrGetSmIssueThrottleCtrl_IMPL` (580.178.04 `kernel_graphics.c:3362-3431`, 620.85.02
/// `kernel_graphics.c:3468-3537`) after it has found the GR engine. `table` is that engine's static list, `None` when
/// GSP-RM answered the internal query NOT_SUPPORTED at static-info load (`pSmIssueThrottleCtrl` NULL; GA102 is one,
/// stock 620.85.02 answers 0x56 there): NOT_SUPPORTED.
///
/// A list size of 255 or more is INVALID_ARGUMENT. A non-zero size asks for the data of the caller's indices, each
/// of which must be in the static list (INVALID_ARGUMENT before anything is written); size 0 asks for the whole
/// static list, indices first.
pub fn sm_issue_throttle_ctrl(params: &mut [u8], table: Option<&[u8]>) -> NvStatus {
    let Some(table) = table else {
        return status::NOT_SUPPORTED;
    };
    if params.len() < SM_ISSUE_THROTTLE_LIST_BYTES || table.len() < SM_ISSUE_THROTTLE_LIST_BYTES {
        return status::INVALID_PARAM_STRUCT;
    }
    let mut size = idx::u32(params, 0);
    if size >= SM_ISSUE_THROTTLE_MAX_LIST {
        return status::INVALID_ARGUMENT;
    }
    if size != 0 {
        for i in 0..size as usize {
            if find_sm_issue_throttle(table, idx::u32(params, 4 + 8 * i)).is_none() {
                return status::INVALID_ARGUMENT;
            }
        }
    } else {
        // the static size is not checked against the maximum here either: it came from GSP-RM in this layout
        size = idx::u32(table, 0).min(SM_ISSUE_THROTTLE_MAX_LIST);
        idx::put_u32(params, 0, size);
        for i in 0..size as usize {
            idx::put_u32(params, 4 + 8 * i, idx::u32(table, 4 + 8 * i));
        }
    }
    for i in 0..size as usize {
        match find_sm_issue_throttle(table, idx::u32(params, 4 + 8 * i)) {
            Some(data) => idx::put_u32(params, 8 + 8 * i, data),
            None => return status::INVALID_ARGUMENT,
        }
    }
    status::OK
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    fn list(entries: &[(u32, u32)]) -> std::vec::Vec<u8> {
        let mut b = std::vec![0u8; SM_ISSUE_THROTTLE_LIST_BYTES];
        idx::put_u32(&mut b, 0, entries.len() as u32);
        for (i, &(index, data)) in entries.iter().enumerate() {
            idx::put_u32(&mut b, 4 + 8 * i, index);
            idx::put_u32(&mut b, 8 + 8 * i, data);
        }
        b
    }

    /// No static list (GA102: GSP-RM answers the internal query NOT_SUPPORTED) is NOT_SUPPORTED before the
    /// parameters are read, as stock 620.85.02 answered the sweep's all-0xa5 buffer.
    #[test]
    fn no_static_list_is_not_supported_and_writes_nothing() {
        let mut p = [0xa5u8; SM_ISSUE_THROTTLE_LIST_BYTES];
        assert_eq!(sm_issue_throttle_ctrl(&mut p, None), status::NOT_SUPPORTED);
        assert!(p.iter().all(|&b| b == 0xa5));
    }

    #[test]
    fn size_zero_returns_the_static_list_and_a_named_index_its_data() {
        let table = list(&[(3, 0x30), (7, 0x70), (9, 0x90)]);
        let mut p = [0xa5u8; SM_ISSUE_THROTTLE_LIST_BYTES];
        idx::put_u32(&mut p, 0, 0);
        assert_eq!(sm_issue_throttle_ctrl(&mut p, Some(&table)), status::OK);
        assert_eq!(p[..28], table[..28]);
        assert!(p[28..].iter().all(|&b| b == 0xa5));

        let mut p = [0u8; SM_ISSUE_THROTTLE_LIST_BYTES];
        idx::put_u32(&mut p, 0, 2);
        idx::put_u32(&mut p, 4, 9);
        idx::put_u32(&mut p, 12, 3);
        assert_eq!(sm_issue_throttle_ctrl(&mut p, Some(&table)), status::OK);
        assert_eq!([idx::u32(&p, 8), idx::u32(&p, 16)], [0x90, 0x30]);
    }

    #[test]
    fn an_unknown_index_or_a_full_list_is_invalid_argument_before_any_write() {
        let table = list(&[(3, 0x30)]);
        let mut p = [0u8; SM_ISSUE_THROTTLE_LIST_BYTES];
        idx::put_u32(&mut p, 0, 2);
        idx::put_u32(&mut p, 4, 3);
        idx::put_u32(&mut p, 12, 4);
        let before = p;
        assert_eq!(
            sm_issue_throttle_ctrl(&mut p, Some(&table)),
            status::INVALID_ARGUMENT
        );
        assert_eq!(p, before);
        let mut p = [0xa5u8; SM_ISSUE_THROTTLE_LIST_BYTES];
        idx::put_u32(&mut p, 0, SM_ISSUE_THROTTLE_MAX_LIST);
        assert_eq!(
            sm_issue_throttle_ctrl(&mut p, Some(&table)),
            status::INVALID_ARGUMENT
        );
        // the sweep's input: size 0xa5a5a5a5
        let mut p = [0xa5u8; SM_ISSUE_THROTTLE_LIST_BYTES];
        assert_eq!(
            sm_issue_throttle_ctrl(&mut p, Some(&table)),
            status::INVALID_ARGUMENT
        );
    }
}
