//! Size and node rules of the original escape dispatcher `_nv000800rm` (RmIoctl).
//!
//! The open kernel interface layer handles `NV_ESC_CARD_INFO`, `ATTACH_GPUS_TO_FD`,
//! `CHECK_VERSION_STR`, `SYS_PARAMS`, `NUMA_INFO`, `SET_NUMA_STATUS`, `QUERY_DEVICE_INTR`,
//! `EXPORT_TO_DMABUF_FD`, `WAIT_OPEN_COMPLETE` and the XFER envelope itself; `rm_ioctl`
//! handles 0xce, 0xcf and 0x52. Everything else reaches `_nv000800rm`, whose table this is.
//! Each row was observed by executing the original for every escape number, the sizes
//! around each accepted size, both node kinds and the class boundaries of `NV_ESC_RM_ALLOC`
//! (12,344 cases, `tools/check_rmapi_binary.py`).
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

pub const RM_ALLOC_MEMORY: u32 = 0x27;
pub const RM_ALLOC_OBJECT: u32 = 0x28;
pub const RM_FREE: u32 = 0x29;
pub const RM_CONTROL: u32 = 0x2a;
pub const RM_ALLOC: u32 = 0x2b;
pub const RM_CONFIG_GET: u32 = 0x32;
pub const RM_CONFIG_SET: u32 = 0x33;
pub const RM_DUP_OBJECT: u32 = 0x34;
pub const RM_SHARE: u32 = 0x35;
pub const RM_CONFIG_GET_EX: u32 = 0x37;
pub const RM_CONFIG_SET_EX: u32 = 0x38;
pub const RM_I2C_ACCESS: u32 = 0x39;
pub const RM_IDLE_CHANNELS: u32 = 0x41;
pub const RM_VID_HEAP_CONTROL: u32 = 0x4a;
pub const RM_ACCESS_REGISTRY: u32 = 0x4d;
pub const RM_MAP_MEMORY: u32 = 0x4e;
pub const RM_UNMAP_MEMORY: u32 = 0x4f;
pub const RM_GET_EVENT_DATA: u32 = 0x52;
pub const RM_ALLOC_CONTEXT_DMA2: u32 = 0x54;
pub const RM_BIND_CONTEXT_DMA: u32 = 0x59;
pub const RM_UPDATE_DEVICE_MAPPING_INFO: u32 = 0x5e;
pub const REGISTER_FD: u32 = 0xc9;
pub const STATUS_CODE: u32 = 0xd1;
pub const LOCKLESS_DIAGNOSTIC: u32 = 0x5f;

/// Which node kinds an escape is accepted on (`nv_state_t+0x10` bit 2 is the control node).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Node {
    Control,
    Device,
    Any,
}

/// What `_nv000800rm` does once the size and node checks pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// Calls the original thunk `_nv<number>rm`.
    Thunk(u32),
    /// `NV_ESC_REGISTER_FD`: handled inline (API lock, `nv_get_file_private`).
    RegisterFd,
    /// `NV_ESC_STATUS_CODE`: `nv_get_adapter_state`, then `_nv054156rm`.
    StatusCode,
    /// 0x5f: administrator check, then one of `_nv019661rm`..`_nv019663rm`.
    Lockless,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule {
    pub escape: u32,
    pub size: u32,
    pub node: Node,
    pub target: Target,
}

const fn rule(escape: u32, size: u32, node: Node, target: Target) -> Rule {
    Rule {
        escape,
        size,
        node,
        target,
    }
}

/// `NV_ESC_RM_ALLOC` is separate: it accepts two sizes and has per-class node rules.
pub static RULES: [Rule; 24] = [
    rule(RM_ALLOC_MEMORY, 0x38, Node::Device, Target::Thunk(636)),
    rule(0x28, 0x14, Node::Control, Target::Thunk(637)),
    rule(RM_FREE, 0x10, Node::Control, Target::Thunk(641)),
    rule(RM_CONTROL, 0x20, Node::Control, Target::Thunk(653)),
    rule(0x32, 0x14, Node::Device, Target::Thunk(638)),
    rule(0x33, 0x18, Node::Device, Target::Thunk(639)),
    rule(0x34, 0x1c, Node::Control, Target::Thunk(655)),
    rule(0x35, 0x18, Node::Control, Target::Thunk(663)),
    rule(0x37, 0x20, Node::Device, Target::Thunk(650)),
    rule(0x38, 0x20, Node::Device, Target::Thunk(651)),
    rule(0x39, 0x20, Node::Device, Target::Thunk(656)),
    rule(0x41, 0x38, Node::Control, Target::Thunk(657)),
    rule(0x4a, 0xb8, Node::Control, Target::Thunk(669)),
    rule(0x4d, 0x48, Node::Control, Target::Thunk(54151)),
    rule(0x4e, 0x38, Node::Control, Target::Thunk(661)),
    rule(0x4f, 0x20, Node::Control, Target::Thunk(667)),
    rule(0x54, 0x38, Node::Control, Target::Thunk(644)),
    rule(0x57, 0x40, Node::Control, Target::Thunk(659)),
    rule(0x58, 0x30, Node::Control, Target::Thunk(665)),
    rule(0x59, 0x10, Node::Control, Target::Thunk(649)),
    rule(0x5e, 0x28, Node::Control, Target::Thunk(54198)),
    rule(LOCKLESS_DIAGNOSTIC, 0x3c34, Node::Control, Target::Lockless),
    rule(REGISTER_FD, 4, Node::Any, Target::RegisterFd),
    rule(STATUS_CODE, 0xc, Node::Control, Target::StatusCode),
];

/// Thunks of `NV_ESC_RM_ALLOC`: NVOS21 (0x20 bytes) and NVOS64 (0x30 bytes).
pub const ALLOC_THUNK_NVOS21: u32 = 647;
pub const ALLOC_THUNK_NVOS64: u32 = 646;
pub const ROOT_CLIENT_CLASS: u32 = 0x41;
/// `NV01_ROOT_NON_PRIV`: a client that never counts as an administrator's (`rmclientIsAdmin`).
pub const ROOT_NON_PRIV_CLASS: u32 = 1;

/// One `rm_kernel_rmapi_op` command of `nvidia-modeset.ko`: the user-facing escape whose
/// parameter block it carries, the block length, and the node kind the user dispatcher
/// would require for it.
///
/// `rm_kernel_rmapi_op` (`nv-kernel.o_binary` 0x6ed9510) dispatches on the `u32` at
/// `ops_cmd+0`; the block starts at `ops_cmd+8`. Its thunks are the kernel siblings of the
/// `NV_ESC_RM_*` ioctl thunks and take the same `NVOSxx_PARAMETERS` structs, except that
/// the node-kind check of `_nv000800rm` does not run:
///
/// | op   | thunk        | escape | block | status |
/// |------|--------------|--------|-------|--------|
/// | 0x00 | `_nv000640rm`| 0x29   | 0x10  | +0x0c  |
/// | 0x02 | `_nv000635rm`| 0x27   | 0x38  | +0x28  |
/// | 0x15 | `_nv000645rm`| 0x2b   | 0x30  | +0x28  |
/// | 0x20 | `_nv000668rm`| 0x4a   | 0xb8  | +0x14 (pointer at `ops_cmd+8`) |
/// | 0x21 | `_nv000660rm`| 0x4e   | 0x38  | +0x28  |
/// | 0x22 | `_nv000666rm`| 0x4f   | 0x20  | +0x18  |
/// | 0x27 | `_nv000643rm`| 0x54   | 0x38  | +0x30  |
/// | 0x2e | `_nv000658rm`| 0x57   | 0x40  | +0x38  |
/// | 0x2f | `_nv000664rm`| 0x58   | 0x30  | +0x28  |
/// | 0x31 | `_nv000648rm`| 0x59   | 0x10  | +0x0c  |
/// | 0x36 | `_nv000652rm`| 0x2a   | 0x20  | +0x1c  |
/// | 0x37 | `_nv000654rm`| 0x34   | 0x1c  | +0x18  |
///
/// The lengths were confirmed against the kernel thunks: `_nv014199rm` (op 0x15) writes
/// its status at `+0x28` of the 0x30-byte `NVOS64` block, and `_nv014202rm` (op 0x21)
/// at `+0x28` of the 0x38-byte `NVOS33` block. `rm_kernel_rmapi_op` never dispatches
/// 0x3d/0x3e (`NVOS61`/`NVOS62`, `_nv000642rm`/`_nv000662rm`), and `nvidia-modeset`
/// has no wrapper for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelOp {
    pub escape: u32,
    pub size: usize,
    /// The user dispatcher accepts `NV_ESC_RM_ALLOC_MEMORY` on a device node only; the
    /// kernel client has no node kind, so the node path is driven as a device would be.
    pub device_node: bool,
    /// `ops_cmd+8` holds a pointer to the `size`-byte block rather than the block itself
    /// (`NV_ESC_RM_VID_HEAP_CONTROL` passes `NVOS32_PARAMETERS *`).
    pub indirect: bool,
}

const fn kernel_rule(escape: u32, size: usize, device_node: bool, indirect: bool) -> KernelOp {
    KernelOp {
        escape,
        size,
        device_node,
        indirect,
    }
}

/// The escape of kernel op `op`, or `None` for the ops `rm_kernel_rmapi_op` does not
/// dispatch (`0x3d`, `0x3e`) and every unknown number.
pub const fn kernel_op(op: u32) -> Option<KernelOp> {
    match op {
        0x00 => Some(kernel_rule(RM_FREE, 0x10, false, false)),
        0x02 => Some(kernel_rule(RM_ALLOC_MEMORY, 0x38, true, false)),
        0x15 => Some(kernel_rule(RM_ALLOC, 0x30, false, false)),
        0x20 => Some(kernel_rule(RM_VID_HEAP_CONTROL, 0xb8, false, true)),
        0x21 => Some(kernel_rule(RM_MAP_MEMORY, 0x38, false, false)),
        0x22 => Some(kernel_rule(RM_UNMAP_MEMORY, 0x20, false, false)),
        0x27 => Some(kernel_rule(RM_ALLOC_CONTEXT_DMA2, 0x38, false, false)),
        0x2e => Some(kernel_rule(0x57, 0x40, false, false)),
        0x2f => Some(kernel_rule(0x58, 0x30, false, false)),
        0x31 => Some(kernel_rule(RM_BIND_CONTEXT_DMA, 0x10, false, false)),
        0x36 => Some(kernel_rule(RM_CONTROL, 0x20, false, false)),
        0x37 => Some(kernel_rule(RM_DUP_OBJECT, 0x1c, false, false)),
        _ => None,
    }
}

#[cfg(test)]
fn rule_of(escape: u32, size: usize, device_node: bool) -> KernelOp {
    KernelOp {
        escape,
        size,
        device_node,
        indirect: false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// The dispatcher's own return value; the escape block is not touched.
    Fail(NvStatus),
    /// Proceed to `target`. For `NV_ESC_RM_ALLOC`, `class` is the class the thunk sees.
    Accept { target: Target, class: u32 },
}

/// Classes 0, 1 and 0x41 are client allocations: control node only, rewritten to 0x41.
pub const fn is_client_class(class: u32) -> bool {
    class < 2 || class == ROOT_CLIENT_CLASS
}

/// Event classes (0x05, 0x78, 0x79, 0x7e) are accepted on any node.
const fn alloc_any_node(class: u32) -> bool {
    matches!(class, 5 | 0x78 | 0x79 | 0x7e)
}

/// `class` is the `hClass` field of the request (offset 0xc); it only matters for
/// `NV_ESC_RM_ALLOC`.
pub fn route(escape: u32, size: usize, control_node: bool, class: u32) -> Route {
    if escape == RM_ALLOC {
        if size != 0x20 && size != 0x30 {
            return Route::Fail(status::INVALID_ARGUMENT);
        }
        let target = Target::Thunk(if size == 0x30 {
            ALLOC_THUNK_NVOS64
        } else {
            ALLOC_THUNK_NVOS21
        });
        if is_client_class(class) {
            return if control_node {
                Route::Accept {
                    target,
                    class: ROOT_CLIENT_CLASS,
                }
            } else {
                Route::Fail(status::INVALID_ARGUMENT)
            };
        }
        return if control_node || alloc_any_node(class) {
            Route::Accept { target, class }
        } else {
            Route::Fail(status::INVALID_ARGUMENT)
        };
    }
    let Some(rule) = RULES.iter().find(|rule| rule.escape == escape) else {
        return Route::Fail(status::UNKNOWN_ESCAPE);
    };
    let node_ok = match rule.node {
        Node::Control => control_node,
        Node::Device => !control_node,
        Node::Any => true,
    };
    if size != rule.size as usize || !node_ok {
        return Route::Fail(status::INVALID_ARGUMENT);
    }
    Route::Accept {
        target: rule.target,
        class,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rmapi::node::status_offset;
    #[test]
    fn workload_escapes() {
        assert_eq!(
            route(RM_ALLOC, 0x30, true, 0),
            Route::Accept {
                target: Target::Thunk(646),
                class: 0x41
            }
        );
        assert_eq!(
            route(RM_ALLOC, 0x30, false, 0x79),
            Route::Accept {
                target: Target::Thunk(646),
                class: 0x79
            }
        );
        assert_eq!(
            route(RM_ALLOC, 0x30, false, 0x80),
            Route::Fail(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            route(RM_ALLOC, 0x28, true, 0),
            Route::Fail(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            route(RM_FREE, 0x10, false, 0),
            Route::Fail(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            route(RM_ALLOC_MEMORY, 0x38, true, 0),
            Route::Fail(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            route(0x2c, 0x20, true, 0),
            Route::Fail(status::UNKNOWN_ESCAPE)
        );
        assert!(matches!(
            route(REGISTER_FD, 4, false, 0),
            Route::Accept {
                target: Target::RegisterFd,
                ..
            }
        ));
    }
    #[test]
    fn table_is_sorted_and_unique() {
        for pair in RULES.windows(2) {
            assert!(pair[0].escape < pair[1].escape);
        }
        assert!(RULES.iter().all(|rule| rule.escape != RM_ALLOC));
    }

    #[test]
    fn legacy_and_vmware_escapes_0x56_0x5c_0x5d_0xdb_match_stock_nv000800rm() {
        // Stock 580.178.04 Linux `_nv000800rm` rejects 0x56 (ADD_VBLANK_CALLBACK),
        // 0x5c (EXPORT_OBJECT_TO_FD, superseded by 0x00003d05), 0x5d (IMPORT_OBJECT_FROM_FD,
        // superseded by 0x00003d06), and 0xdb (VMware-only INIT_GPUS) with UNKNOWN_ESCAPE.
        for esc in [0x56u32, 0x5c, 0x5d, 0xdb] {
            for control in [false, true] {
                assert_eq!(
                    route(esc, 0x20, control, 0),
                    Route::Fail(status::UNKNOWN_ESCAPE),
                    "escape {esc:#x} (control={control}) must match stock _nv000800rm"
                );
            }
        }
    }

    #[test]
    fn kernel_ops_are_the_rm_kernel_rmapi_op_table() {
        // Every op `rm_kernel_rmapi_op` dispatches, with the block it hands its thunk.
        assert_eq!(kernel_op(0x00), Some(rule_of(RM_FREE, 0x10, false)));
        assert_eq!(kernel_op(0x02), Some(rule_of(RM_ALLOC_MEMORY, 0x38, true)));
        assert_eq!(kernel_op(0x15), Some(rule_of(RM_ALLOC, 0x30, false)));
        assert_eq!(
            kernel_op(0x20),
            Some(KernelOp {
                escape: RM_VID_HEAP_CONTROL,
                size: 0xb8,
                device_node: false,
                indirect: true,
            })
        );
        assert_eq!(kernel_op(0x21), Some(rule_of(RM_MAP_MEMORY, 0x38, false)));
        assert_eq!(kernel_op(0x22), Some(rule_of(RM_UNMAP_MEMORY, 0x20, false)));
        assert_eq!(
            kernel_op(0x27),
            Some(rule_of(RM_ALLOC_CONTEXT_DMA2, 0x38, false))
        );
        assert_eq!(kernel_op(0x2e), Some(rule_of(0x57, 0x40, false)));
        assert_eq!(kernel_op(0x2f), Some(rule_of(0x58, 0x30, false)));
        assert_eq!(
            kernel_op(0x31),
            Some(rule_of(RM_BIND_CONTEXT_DMA, 0x10, false))
        );
        assert_eq!(kernel_op(0x36), Some(rule_of(RM_CONTROL, 0x20, false)));
        assert_eq!(kernel_op(0x37), Some(rule_of(RM_DUP_OBJECT, 0x1c, false)));
        // NVOS61/NVOS62 are kernel-only and are not dispatched to a user escape.
        assert_eq!(kernel_op(0x3d), None);
        assert_eq!(kernel_op(0x3e), None);
        assert_eq!(kernel_op(0x01), None);
        assert_eq!(kernel_op(0xffff_ffff), None);
    }

    #[test]
    fn kernel_op_blocks_are_ones_the_dispatcher_accepts() {
        // The block length must be a length `escape::route` accepts, and the status field
        // must be known (the kernel block has no separate params copy; it is the escape).
        for op in 0u32..=0x40 {
            let Some(k) = kernel_op(op) else { continue };
            assert!(
                matches!(
                    route(k.escape, k.size, !k.device_node, 0),
                    Route::Accept { .. }
                ),
                "op {op:#x} escape {:#x} len {:#x}",
                k.escape,
                k.size
            );
            assert!(
                status_offset(k.escape, k.size).is_some(),
                "op {op:#x} has no status field"
            );
        }
    }
}
