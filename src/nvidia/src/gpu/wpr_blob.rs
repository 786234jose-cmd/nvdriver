//! The WPR image the light-secure Falcon manager composes for the HS ACR:
//! a table of 24-byte WPR headers at offset 0 with a terminator, and per
//! client a 240-byte LSB header, its ucode image on a 4 KiB boundary and, for
//! clients with a loader descriptor, an 84-byte boot descriptor in the 256
//! bytes reserved after the image.
//!
//! Original: OBJLSFM InitLocked `_nv043236rm` (headers through `_nv043182rm`,
//! placement, region request), OBJLSFM Load `_nv043238rm` (a sub-descriptor
//! of the region per Falcon) and the writer `_nv043215rm` that OBJACR Load
//! reaches through `_nv016931rm`, with the boot descriptor of `_nv028607rm`
//! and the image copy of `_nv028571rm`. Header fields, placement and the boot
//! descriptor are in `lsf_entry`; this module orders the clients, writes the
//! caller's buffer and selects the GV100 records.
//!
//! Compared with the original instructions over client subsets, owner and
//! lazy-bootstrap settings, signature states, region addresses, DMEM sizes,
//! image lengths and descriptor words (tools/check_gpu_wpr_blob_binary.py,
//! reports/gpu-wpr-blob-validation.json). The image produced from the GV100
//! firmware container equals the one the original driver wrote on a Tesla
//! V100 wherever the trace recorded data.
//!
//! Nothing here authenticates an image, allocates the region, or writes
//! hardware. The caller owns the output buffer and copies it to the region.
use super::firmware_pack::{Pack, Record};
use super::firmware_unpack::{self, Limits, Workspace};
use super::gr_images::{self, Architecture, Images};
use super::gr_netlist::{self, Netlist};
use super::lsf_entry::{
    self, AllocationRequest, BootstrapOwner, Entry, Loader, Placement, Policy, Segments,
};
use super::lsf_image::{self, Assets, Kind, Plan, Signature};

/// Most clients one image holds; the selected chip has five.
pub const MAX_CLIENTS: usize = 8;
pub const WPR_HEADER_BYTES: usize = 24;
pub const LSB_HEADER_BYTES: usize = 240;
pub const BOOT_DESCRIPTOR_BYTES: usize = 84;
/// Falcon ids of the LSF structures.
pub const FALCON_PMU: u32 = 0;
pub const FALCON_FECS: u32 = 2;
pub const FALCON_GPCCS: u32 = 3;
pub const FALCON_NVDEC: u32 = 4;
pub const FALCON_SEC2: u32 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Entry(lsf_entry::Error),
    Image(lsf_image::Error),
    Images(gr_images::Error),
    Netlist(gr_netlist::Error),
    Unpack(firmware_unpack::Kind),
    /// The container lacks the record with this descriptor address.
    Record(u32),
    /// A record's size is not the one its consumer reads.
    RecordSize(u32),
    /// No client, more than `MAX_CLIENTS`, or two with one Falcon id.
    Clients,
    /// The output buffer is smaller than the image.
    Output,
    /// The scratch buffer is smaller than `gv100_scratch_bytes`.
    Scratch,
    /// The image bytes supplied for this Falcon id do not cover its length.
    ImageBytes(u32),
    /// A required client (PMU, SEC2) has no signature for the current mode.
    Unsigned(u32),
    /// The inputs select records the container does not carry.
    Unsupported(Unsupported),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unsupported {
    /// Bit 0 of register 0x21644 is clear: the original takes the NVDEC
    /// image and descriptor from OBJBSP+0x278 and +0x2c0 instead.
    NvdecAlternateRecords,
}
impl From<lsf_entry::Error> for Error {
    fn from(error: lsf_entry::Error) -> Self {
        Self::Entry(error)
    }
}

/// Where a client's image bytes come from.
#[derive(Clone, Copy)]
pub enum Image<'a> {
    /// Decoded bytes; the first `image_bytes` of them are used.
    Bytes(&'a [u8]),
    /// A packed container record, decoded straight into the output.
    Packed(Record<'a>),
    /// A FECS or GPCCS image assembled from the netlist.
    Assembled(&'a Plan<'a>),
}

pub struct Client<'a> {
    pub entry: Entry<'a>,
    pub image: Image<'a>,
    /// Falcon field +560, the DMA context index of the boot descriptor.
    pub dma_context: u32,
    /// DMEM offset of the argument block, when the client has one.
    pub arguments: Option<u32>,
    /// The original adds the PMU and SEC2 directly and fails when their
    /// signature for the current mode is missing; any other Falcon without
    /// one is dropped from the image while those two are looked up.
    pub required: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    pub falcon_id: u32,
    pub image_bytes: u32,
    pub boot_descriptor: bool,
    pub placement: Placement,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Composed {
    /// Bytes of the image: the last client's end rounded up to 4 KiB.
    pub total_bytes: u32,
    /// The region the manager requests from OBJACR for it.
    pub request: AllocationRequest,
    pub count: usize,
    pub clients: [Option<Placed>; MAX_CLIENTS],
}

impl Composed {
    /// No client. `request` is the request of an empty image.
    pub const EMPTY: Self = Self {
        total_bytes: 0,
        request: AllocationRequest {
            logical_bytes: 0,
            allocation_bytes: 0,
            alignment: 0,
            attributes: [0, 0],
        },
        count: 0,
        clients: [None; MAX_CLIENTS],
    };
}

/// `_nv043197rm`: with the GPU not a guest device, a Falcon is managed only
/// if the 32 signature bytes of the current mode are not all zero
/// (production keys at +0, debug keys at +32).
fn signed(signature: &Signature<'_>, debug_mode: bool) -> bool {
    let start = if debug_mode { 32 } else { 0 };
    signature.bytes()[start..start + 32]
        .iter()
        .any(|byte| *byte != 0)
}

fn limits(bytes: usize) -> Limits {
    Limits {
        max_output: bytes,
        max_blocks: 4096,
        max_symbols: 1 << 24,
    }
}

/// Not inlined, so that a kernel build holds the decoder's frame once.
#[inline(never)]
fn decode(record: &Record<'_>, target: &mut [u8], workspace: &mut Workspace) -> Result<(), Error> {
    let bytes = record.header.decoded_size as usize;
    let target = target
        .get_mut(..bytes)
        .ok_or(Error::RecordSize(record.descriptor))?;
    firmware_unpack::unpack(
        record.header,
        record.stored,
        target,
        workspace,
        limits(bytes),
    )
    .map(|_| ())
    .map_err(|failure| Error::Unpack(failure.kind))
}

fn store(output: &mut [u8], offset: usize, value: u32) {
    for (destination, source) in output[offset..offset + 4]
        .iter_mut()
        .zip(value.to_le_bytes())
    {
        *destination = core::hint::black_box(source);
    }
}

/// Compose the image of `clients`, given in image order, into `output`.
///
/// `region_base` is the address of the region as the Falcons will see it; it
/// enters the boot descriptors. `debug_mode` is bit 20 of register 0x10ac08.
/// The first `total_bytes` of `output` are written completely: bytes the
/// original never stores are zero, as in a freshly allocated region.
pub fn compose(
    clients: &mut [Client<'_>],
    region_base: u64,
    debug_mode: bool,
    workspace: &mut Workspace,
    output: &mut [u8],
) -> Result<Composed, Error> {
    let mut composed = Composed::EMPTY;
    compose_into(
        clients,
        region_base,
        debug_mode,
        workspace,
        output,
        &mut composed,
    )?;
    Ok(composed)
}

/// `compose` with the description written through `composed`: no value
/// larger than a few words is moved, which the kernel module's code
/// generation rules require. `composed` is unspecified after an error.
///
/// The clients are taken through `BorrowMut`, so a caller may keep them in
/// several frames and pass references.
#[inline(never)]
pub fn compose_into<'c, C: core::borrow::BorrowMut<Client<'c>>>(
    clients: &mut [C],
    region_base: u64,
    debug_mode: bool,
    workspace: &mut Workspace,
    output: &mut [u8],
    composed: &mut Composed,
) -> Result<(), Error> {
    if clients.len() > MAX_CLIENTS {
        return Err(Error::Clients);
    }
    let mut kept = [false; MAX_CLIENTS];
    let mut count = 0u16;
    for (index, client) in clients.iter().enumerate() {
        let client = client.borrow();
        let signature = client.entry.signature();
        if clients[..index]
            .iter()
            .any(|other| other.borrow().entry.signature().falcon_id() == signature.falcon_id())
        {
            return Err(Error::Clients);
        }
        if signed(&signature, debug_mode) {
            kept[index] = true;
            count += 1;
        } else if client.required {
            return Err(Error::Unsigned(signature.falcon_id()));
        }
    }
    if count == 0 {
        return Err(Error::Clients);
    }
    let mut cursor = lsf_entry::initial_cursor(count, 0)?;
    for (client, _) in clients.iter_mut().zip(kept).filter(|(_, kept)| *kept) {
        cursor = client.borrow_mut().entry.place(cursor)?.next_offset;
    }
    let total_bytes = cursor
        .checked_add(4095)
        .map(|end| end & !4095)
        .ok_or(Error::Entry(lsf_entry::Error::Overflow))?;
    let request = AllocationRequest::for_lsf(total_bytes, false, false, false)?;
    let output = output
        .get_mut(..total_bytes as usize)
        .ok_or(Error::Output)?;
    for byte in output.iter_mut() {
        *byte = core::hint::black_box(0);
    }
    composed.total_bytes = total_bytes;
    composed.request = request;
    composed.count = usize::from(count);
    for client in composed.clients.iter_mut() {
        *client = core::hint::black_box(None);
    }
    let mut slot = 0;
    for (client, _) in clients.iter().zip(kept).filter(|(_, kept)| *kept) {
        let client = client.borrow();
        let entry = &client.entry;
        let placement = entry.placement().ok_or(Error::Clients)?;
        let falcon_id = entry.signature().falcon_id();
        // The headers go straight into the image: the table entry lies below
        // every client's LSB header.
        let header = slot * WPR_HEADER_BYTES;
        let offset = placement.lsb_offset as usize;
        if header + WPR_HEADER_BYTES > offset || offset + LSB_HEADER_BYTES > output.len() {
            return Err(Error::Output);
        }
        let (table, rest) = output.split_at_mut(offset);
        entry.write_headers(
            &mut table[header..header + WPR_HEADER_BYTES],
            &mut rest[..LSB_HEADER_BYTES],
            true,
        )?;
        if entry.has_boot_descriptor() {
            let offset = placement.bootloader_data_offset as usize;
            entry.write_boot_descriptor(
                region_base,
                client.dma_context,
                client.arguments,
                &mut output[offset..offset + BOOT_DESCRIPTOR_BYTES],
            )?;
        }
        // `_nv028571rm` copies whole 32-bit words.
        let bytes = (entry.image_bytes() & !3) as usize;
        let start = placement.image_offset as usize;
        let target = &mut output[start..start + entry.image_bytes() as usize];
        match client.image {
            Image::Bytes(source) => {
                let source = source.get(..bytes).ok_or(Error::ImageBytes(falcon_id))?;
                for (destination, value) in target.iter_mut().zip(source) {
                    *destination = core::hint::black_box(*value);
                }
            }
            Image::Packed(record) => {
                if record.header.decoded_size != entry.image_bytes() || bytes != target.len() {
                    return Err(Error::ImageBytes(falcon_id));
                }
                decode(&record, target, workspace)?;
            }
            Image::Assembled(plan) => {
                if plan.layout().total_bytes != entry.image_bytes() || bytes != target.len() {
                    return Err(Error::ImageBytes(falcon_id));
                }
                plan.assemble(target).map_err(Error::Image)?;
            }
        }
        composed.clients[slot] = Some(Placed {
            falcon_id,
            image_bytes: entry.image_bytes(),
            boot_descriptor: entry.has_boot_descriptor(),
            placement,
        });
        slot += 1;
    }
    store(output, slot * WPR_HEADER_BYTES, u32::MAX);
    Ok(())
}

/// The DMEM size `_nv028454rm` and `_nv052190rm` take from a Falcon's
/// configuration register (base + 0x108).
pub fn dmem_bytes(hwcfg: u32) -> u32 {
    (hwcfg >> 1) & 0x1ff00
}

/// Descriptor addresses of the GV100 records, as the original getters
/// select them on the traced board (reports/gpu-wpr-blob-original.json).
pub mod gv100 {
    pub const NETLIST: u32 = 0x1148528;
    pub const FECS_BOOTLOADER: u32 = 0x1149308;
    pub const FECS_METADATA: u32 = 0x1149410;
    pub const FECS_SIGNATURE: u32 = 0x1148cd8;
    pub const GPCCS_BOOTLOADER: u32 = 0x114a478;
    pub const GPCCS_METADATA: u32 = 0x114a568;
    pub const GPCCS_SIGNATURE: u32 = 0x1149e90;
    pub const NVDEC_IMAGE: u32 = 0x1147220;
    pub const NVDEC_SEGMENTS: u32 = 0x11471f0;
    pub const NVDEC_SIGNATURE: u32 = 0x1147610;
    pub const PMU_IMAGE: u32 = 0x114f6f8;
    pub const PMU_LOADER: u32 = 0x114f6e0;
    pub const PMU_SIGNATURE: u32 = 0x114b138;
    pub const SEC2_IMAGE: u32 = 0x1153b38;
    pub const SEC2_LOADER: u32 = 0x1153b50;
    pub const SEC2_SIGNATURE: u32 = 0x1153b68;
    /// Bytes of the PMU and SEC2 argument blocks (`_nv052149rm` for a Falcon
    /// core, `_nv055734rm`); the block sits at the top of DMEM.
    pub const PMU_ARGUMENT_BYTES: u32 = 0x30;
    pub const SEC2_ARGUMENT_BYTES: u32 = 0x78;
    /// Falcon field +560 after the engine constructors: `_nv052061rm` clears
    /// it for the PMU, FECS and GPCCS clear it in `_nv027356rm` and
    /// `_nv029623rm`, SEC2 keeps the 6 of `_nv028533rm` and `_nv055612rm`.
    pub const SEC2_DMA_CONTEXT: u32 = 6;
    /// The netlist slot the graphics engine selects on GV100.
    pub const NETLIST_SLOT: u32 = 3;
}

/// Values the build takes from the device and its environment on a GV100.
///
/// The SEC2 record getter `_nv055780rm` also asks the GPU+0x20c8 object's
/// function at +0x270, but acts on the answer only when OBJSEC2+0x518 is
/// set, which the GV100 constructor leaves clear: the original composes the
/// same image for either answer, so it is not an input here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv100Inputs {
    /// Address of the region in framebuffer memory.
    pub region_base: u64,
    /// Register 0x10ac08; bit 20 is the debug mode.
    pub pmu_debug_word: u32,
    /// Register 0x21644 for a registered NVDEC engine; bit 0 selects its records.
    pub nvdec_select_word: Option<u32>,
    /// Registers 0x10a108 and 0x87108, the PMU and SEC2 configuration words.
    pub pmu_hwcfg: u32,
    pub sec2_hwcfg: u32,
}

fn record<'a>(pack: &Pack<'a>, descriptor: u32) -> Result<Record<'a>, Error> {
    pack.descriptor(descriptor).ok_or(Error::Record(descriptor))
}

/// A record the original stores unpacked (signatures, FECS/GPCCS metadata).
fn stored<'a>(pack: &Pack<'a>, descriptor: u32, bytes: usize) -> Result<&'a [u8], Error> {
    let record = record(pack, descriptor)?;
    if record.header.flags & 1 != 0 || record.stored.len() != bytes {
        return Err(Error::RecordSize(descriptor));
    }
    Ok(record.stored)
}

fn signature<'a>(pack: &Pack<'a>, descriptor: u32, falcon_id: u32) -> Result<Signature<'a>, Error> {
    let signature = Signature::parse(stored(pack, descriptor, 192)?).map_err(Error::Image)?;
    if signature.falcon_id() != falcon_id {
        return Err(Error::RecordSize(descriptor));
    }
    Ok(signature)
}

/// A descriptor record decoded to the start of the scratch buffer.
#[inline(never)]
fn small<'s>(
    pack: &Pack<'_>,
    descriptor: u32,
    scratch: &'s mut [u8],
    workspace: &mut Workspace,
) -> Result<&'s [u8], Error> {
    let record = record(pack, descriptor)?;
    decode(&record, scratch, workspace)?;
    Ok(&scratch[..record.header.decoded_size as usize])
}

/// Scratch bytes `compose_gv100` needs for this container: the decoded
/// netlist, the two 512-byte bootloaders and the largest descriptor.
pub fn gv100_scratch_bytes(pack: &Pack<'_>) -> Result<usize, Error> {
    let mut total = 0usize;
    for descriptor in [
        gv100::NETLIST,
        gv100::FECS_BOOTLOADER,
        gv100::GPCCS_BOOTLOADER,
    ] {
        total += record(pack, descriptor)?.header.decoded_size as usize;
    }
    let mut small = 0;
    for descriptor in [gv100::NVDEC_SEGMENTS, gv100::PMU_LOADER, gv100::SEC2_LOADER] {
        small = small.max(record(pack, descriptor)?.header.decoded_size as usize);
    }
    Ok(total + small)
}

#[inline(never)]
fn gv100_decode_and_plan<'a>(
    pack: &Pack<'a>,
    scratch: &'a mut [u8],
    workspace: &mut Workspace,
    fecs_out: &mut Option<Plan<'a>>,
    gpccs_out: &mut Option<Plan<'a>>,
) -> Result<(), Error> {
    let netlist_record = record(pack, gv100::NETLIST)?;
    let fecs_record = record(pack, gv100::FECS_BOOTLOADER)?;
    let gpccs_record = record(pack, gv100::GPCCS_BOOTLOADER)?;
    let (netlist_bytes, rest) = scratch.split_at_mut(netlist_record.header.decoded_size as usize);
    let (fecs_bootloader, rest) = rest.split_at_mut(fecs_record.header.decoded_size as usize);
    let gpccs_bootloader = rest
        .get_mut(..gpccs_record.header.decoded_size as usize)
        .ok_or(Error::Scratch)?;
    decode(&netlist_record, netlist_bytes, workspace)?;
    decode(&fecs_record, fecs_bootloader, workspace)?;
    decode(&gpccs_record, gpccs_bootloader, workspace)?;
    let netlist = Netlist::parse(
        netlist_bytes,
        gr_netlist::Limits {
            max_bytes: netlist_bytes.len(),
            max_regions: 4096,
        },
    )
    .map_err(Error::Netlist)?;
    let images = Images::from_selected(&netlist, gv100::NETLIST_SLOT, Architecture::Falcon)
        .map_err(Error::Images)?;
    *fecs_out = Some(
        Plan::selected_gv100(
            &images,
            Kind::Fecs,
            Assets {
                bootloader: fecs_bootloader,
                metadata: stored(pack, gv100::FECS_METADATA, 24)?,
                signature: stored(pack, gv100::FECS_SIGNATURE, 192)?,
            },
            1,
            false,
        )
        .map_err(Error::Image)?,
    );
    *gpccs_out = Some(
        Plan::selected_gv100(
            &images,
            Kind::Gpccs,
            Assets {
                bootloader: gpccs_bootloader,
                metadata: stored(pack, gv100::GPCCS_METADATA, 24)?,
                signature: stored(pack, gv100::GPCCS_SIGNATURE, 192)?,
            },
            1,
            false,
        )
        .map_err(Error::Image)?,
    );
    Ok(())
}

/// The GV100 image for GPCCS, FECS, PMU and SEC2, with NVDEC when registered.
///
/// Order: `_nv043236rm` adds SEC2, then the PMU, then every other registered
/// Falcon, each at the head of its list; the Falcons are registered in the
/// order FECS, GPCCS, NVDEC, PMU, SEC2. Every client but the PMU is marked
/// for lazy bootstrap (interface byte +0x13 set by `_nv003365rm`, copied by
/// the engine constructors; the PMU constructor clears it) and the bootstrap
/// owner is SEC2 (OBJACR+0x37f set, +0x388 clear).
pub fn compose_gv100(
    pack: &Pack<'_>,
    inputs: &Gv100Inputs,
    workspace: &mut Workspace,
    scratch: &mut [u8],
    output: &mut [u8],
) -> Result<Composed, Error> {
    let mut composed = Composed::EMPTY;
    compose_gv100_into(pack, inputs, workspace, scratch, output, &mut composed)?;
    Ok(composed)
}

/// `compose_gv100` with the description written through `composed` (see
/// `compose_into`).
#[inline(never)]
pub fn compose_gv100_into(
    pack: &Pack<'_>,
    inputs: &Gv100Inputs,
    workspace: &mut Workspace,
    scratch: &mut [u8],
    output: &mut [u8],
    composed: &mut Composed,
) -> Result<(), Error> {
    if inputs.nvdec_select_word.is_some_and(|word| word & 1 == 0) {
        return Err(Error::Unsupported(Unsupported::NvdecAlternateRecords));
    }
    if scratch.len() < gv100_scratch_bytes(pack)? {
        return Err(Error::Scratch);
    }
    // Small descriptors first: their fields are copied out of the scratch.
    let nvdec_segments = if inputs.nvdec_select_word.is_some() {
        Some(Segments::parse(small(
            pack,
            gv100::NVDEC_SEGMENTS,
            scratch,
            workspace,
        )?)?)
    } else {
        None
    };
    let pmu_loader = Loader::parse(small(pack, gv100::PMU_LOADER, scratch, workspace)?)?;
    let sec2_loader = Loader::parse(small(pack, gv100::SEC2_LOADER, scratch, workspace)?)?;

    let mut fecs = None;
    let mut gpccs = None;
    gv100_decode_and_plan(pack, scratch, workspace, &mut fecs, &mut gpccs)?;
    let (Some(fecs), Some(gpccs)) = (fecs.as_ref(), gpccs.as_ref()) else {
        return Err(Error::Clients);
    };

    gv100_clients(
        pack,
        inputs,
        Gv100Parts {
            nvdec_segments,
            pmu_loader,
            sec2_loader,
            fecs,
            gpccs,
        },
        workspace,
        output,
        composed,
    )
}

/// What the client stage of `compose_gv100_into` takes from the stage
/// before it.
struct Gv100Parts<'a> {
    nvdec_segments: Option<Segments>,
    pmu_loader: Loader,
    sec2_loader: Loader,
    fecs: &'a Plan<'a>,
    gpccs: &'a Plan<'a>,
}

/// The first three clients, then `gv100_last`: the five clients do not fit
/// one kernel stack frame.
#[inline(never)]
fn gv100_clients(
    pack: &Pack<'_>,
    inputs: &Gv100Inputs,
    parts: Gv100Parts<'_>,
    workspace: &mut Workspace,
    output: &mut [u8],
    composed: &mut Composed,
) -> Result<(), Error> {
    let mut nvdec = if let Some(segments) = parts.nvdec_segments {
        let image = record(pack, gv100::NVDEC_IMAGE)?;
        Some(Client {
            entry: Entry::from_segments(
                signature(pack, gv100::NVDEC_SIGNATURE, FALCON_NVDEC)?,
                segments,
                image.header.decoded_size,
                GV100_LAZY,
            ),
            image: Image::Packed(image),
            dma_context: 0,
            arguments: None,
            required: false,
        })
    } else {
        None
    };
    let mut gpccs = Client {
        entry: Entry::from_plan(parts.gpccs, GV100_LAZY),
        image: Image::Assembled(parts.gpccs),
        dma_context: 0,
        arguments: None,
        required: false,
    };
    let mut fecs = Client {
        entry: Entry::from_plan(parts.fecs, GV100_LAZY),
        image: Image::Assembled(parts.fecs),
        dma_context: 0,
        arguments: None,
        required: false,
    };
    gv100_last(
        pack,
        inputs,
        (parts.pmu_loader, parts.sec2_loader),
        (nvdec.as_mut(), [&mut gpccs, &mut fecs]),
        workspace,
        output,
        composed,
    )
}

/// Every client but the PMU is marked for lazy bootstrap.
const GV100_LAZY: Policy = Policy {
    bootstrap_owner: BootstrapOwner::Seven,
    falcon_3a2: true,
    owner_513: false,
};

/// Add PMU and SEC2 and write the registered clients in order.
#[inline(never)]
fn gv100_last<'a>(
    pack: &Pack<'a>,
    inputs: &Gv100Inputs,
    loaders: (Loader, Loader),
    first: (Option<&mut Client<'a>>, [&mut Client<'a>; 2]),
    workspace: &mut Workspace,
    output: &mut [u8],
    composed: &mut Composed,
) -> Result<(), Error> {
    let pmu_image = record(pack, gv100::PMU_IMAGE)?;
    let sec2_image = record(pack, gv100::SEC2_IMAGE)?;
    let mut pmu = Client {
        entry: Entry::from_loader(
            signature(pack, gv100::PMU_SIGNATURE, FALCON_PMU)?,
            loaders.0,
            pmu_image.header.decoded_size,
            Policy {
                falcon_3a2: false,
                ..GV100_LAZY
            },
        ),
        image: Image::Packed(pmu_image),
        dma_context: 0,
        arguments: Some(dmem_bytes(inputs.pmu_hwcfg).wrapping_sub(gv100::PMU_ARGUMENT_BYTES)),
        required: true,
    };
    let mut sec2 = Client {
        entry: Entry::from_loader(
            signature(pack, gv100::SEC2_SIGNATURE, FALCON_SEC2)?,
            loaders.1,
            sec2_image.header.decoded_size,
            GV100_LAZY,
        ),
        image: Image::Packed(sec2_image),
        dma_context: gv100::SEC2_DMA_CONTEXT,
        arguments: Some(dmem_bytes(inputs.sec2_hwcfg).wrapping_sub(gv100::SEC2_ARGUMENT_BYTES)),
        required: true,
    };
    let (nvdec, [gpccs, fecs]) = first;
    let mut video_clients;
    let mut compute_clients;
    let clients: &mut [&mut Client<'_>] = if let Some(nvdec) = nvdec {
        video_clients = [nvdec, gpccs, fecs, &mut pmu, &mut sec2];
        &mut video_clients
    } else {
        compute_clients = [gpccs, fecs, &mut pmu, &mut sec2];
        &mut compute_clients
    };
    compose_into(
        clients,
        inputs.region_base,
        inputs.pmu_debug_word & 0x10_0000 != 0,
        workspace,
        output,
        composed,
    )
}

/// GM200 (HAL chip `0x1a`) records in `gm20x.fw`; see `legacy_hal::pre_gsp_boot::gm200_gr_ls`.
pub mod gm200 {
    pub use crate::gpu::legacy_hal::pre_gsp_boot::gm200_gr_ls::*;
    pub use crate::gpu::legacy_hal::pre_gsp_boot::gm200_pmu_ls::{
        DESCRIPTOR as PMU_DESCRIPTOR, IMAGE as PMU_IMAGE, SIGNATURE as PMU_SIGNATURE,
    };
    /// Bytes of the PMU argument block at the top of DMEM: `_nv052149rm` returns 0x30 for a
    /// Falcon core (0xa8 for RISC-V), independent of the chip.
    pub const PMU_ARGUMENT_BYTES: u32 = 0x30;
    /// The netlist slot the graphics engine selects on GM200 (`_nv005889rm` slot `0x12b0`).
    pub const NETLIST_SLOT: u32 = 2;
}

/// Scratch bytes `compose_gm200_into` needs: the decoded netlist and both bootloaders.
/// `compose_gm200_rtos_into` also decodes the PMU descriptor there.
pub fn gm200_scratch_bytes(pack: &Pack<'_>) -> Result<usize, Error> {
    let mut total = 0usize;
    for descriptor in [
        gm200::NETLIST,
        gm200::FECS_BOOT_LOADER,
        gm200::GPCCS_BOOT_LOADER,
    ] {
        total += record(pack, descriptor)?.header.decoded_size as usize;
    }
    if let Some(pmu) = pack.descriptor(gm200::PMU_DESCRIPTOR) {
        total += pmu.header.decoded_size as usize;
    }
    Ok(total)
}

/// No PMU RTOS runs on this path, so nothing is lazy: the HS ACR on the PMU bootstraps FECS
/// and GPCCS itself. Bootstrap owner word 0 is the PMU. Not REA-derived: the 580 driver also
/// places its PMU LS RTOS in the WPR and lets it bootstrap GR lazily. This follows nouveau
/// `gm200_acr_wpr_build` (`bootstrap_owner = PMU`, `lazy_bootstrap = rtos && id != rtos`).
const GM200_DIRECT: Policy = Policy {
    bootstrap_owner: BootstrapOwner::None,
    falcon_3a2: false,
    owner_513: false,
};

/// The 580 policy on GM200 with its PMU RTOS: bootstrap owner word 0 (the PMU; the OBJACR
/// property initializer `_nv005809rm` clears +0x37f and +0x388 for HAL chips 0x1a..0x1c) and
/// every client but the PMU lazy (interface byte +0x13 from `_nv003365rm`, cleared by the PMU
/// constructor), so the ACR bootstraps the PMU and the PMU loads FECS and GPCCS on request.
const GM200_LAZY: Policy = Policy {
    bootstrap_owner: BootstrapOwner::None,
    falcon_3a2: true,
    owner_513: false,
};

/// The GM200 image with the two clients GPCCS and FECS (no RTOS).
///
/// `region_base` is the framebuffer address the image is written to (it enters the boot
/// descriptors). `debug_mode` is bit 20 of the PMU register `0x10ac08`.
#[inline(never)]
pub fn compose_gm200_into(
    pack: &Pack<'_>,
    region_base: u64,
    debug_mode: bool,
    workspace: &mut Workspace,
    scratch: &mut [u8],
    output: &mut [u8],
    composed: &mut Composed,
) -> Result<(), Error> {
    compose_gm200_with(
        pack,
        region_base,
        debug_mode,
        None,
        workspace,
        scratch,
        output,
        composed,
    )
}

/// The 580 GM200 image: GPCCS and FECS (lazy) and the PMU LS RTOS, in the order of
/// `_nv043236rm` (the PMU at the head of the list, then the registered Falcons, each at the
/// head: FECS, GPCCS registered in that order). `pmu_hwcfg` is register `0x10a108`; the
/// argument block sits at the top of the DMEM it describes.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn compose_gm200_rtos_into(
    pack: &Pack<'_>,
    region_base: u64,
    debug_mode: bool,
    pmu_hwcfg: u32,
    workspace: &mut Workspace,
    scratch: &mut [u8],
    output: &mut [u8],
    composed: &mut Composed,
) -> Result<(), Error> {
    compose_gm200_with(
        pack,
        region_base,
        debug_mode,
        Some(pmu_hwcfg),
        workspace,
        scratch,
        output,
        composed,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn compose_gm200_with(
    pack: &Pack<'_>,
    region_base: u64,
    debug_mode: bool,
    pmu_hwcfg: Option<u32>,
    workspace: &mut Workspace,
    scratch: &mut [u8],
    output: &mut [u8],
    composed: &mut Composed,
) -> Result<(), Error> {
    if scratch.len() < gm200_scratch_bytes(pack)? {
        return Err(Error::Scratch);
    }
    let netlist_record = record(pack, gm200::NETLIST)?;
    let fecs_record = record(pack, gm200::FECS_BOOT_LOADER)?;
    let gpccs_record = record(pack, gm200::GPCCS_BOOT_LOADER)?;
    let (netlist_bytes, rest) = scratch.split_at_mut(netlist_record.header.decoded_size as usize);
    let (fecs_bootloader, rest) = rest.split_at_mut(fecs_record.header.decoded_size as usize);
    let (gpccs_bootloader, rest) = rest.split_at_mut(gpccs_record.header.decoded_size as usize);
    // The PMU descriptor is decoded first and only its words are kept (`Loader`).
    let pmu = match pmu_hwcfg {
        Some(hwcfg) => Some((gm200_pmu_loader(pack, rest, workspace)?, hwcfg)),
        None => None,
    };
    decode(&netlist_record, netlist_bytes, workspace)?;
    decode(&fecs_record, fecs_bootloader, workspace)?;
    decode(&gpccs_record, gpccs_bootloader, workspace)?;
    let netlist = Netlist::parse(
        netlist_bytes,
        gr_netlist::Limits {
            max_bytes: netlist_bytes.len(),
            max_regions: 4096,
        },
    )
    .map_err(Error::Netlist)?;
    let images = Images::from_selected(&netlist, gm200::NETLIST_SLOT, Architecture::Falcon)
        .map_err(Error::Images)?;
    let fecs = Plan::selected_gm200(
        &images,
        Kind::Fecs,
        Assets {
            bootloader: fecs_bootloader,
            metadata: stored(pack, gm200::FECS_METADATA, 24)?,
            signature: stored(pack, gm200::FECS_SIGNATURE, 192)?,
        },
    )
    .map_err(Error::Image)?;
    let gpccs = Plan::selected_gm200(
        &images,
        Kind::Gpccs,
        Assets {
            bootloader: gpccs_bootloader,
            metadata: stored(pack, gm200::GPCCS_METADATA, 24)?,
            signature: stored(pack, gm200::GPCCS_SIGNATURE, 192)?,
        },
    )
    .map_err(Error::Image)?;
    match pmu {
        Some((loader, hwcfg)) => gm200_rtos_clients(
            pack,
            &fecs,
            &gpccs,
            loader,
            hwcfg,
            region_base,
            debug_mode,
            workspace,
            output,
            composed,
        ),
        None => gm200_clients(
            &fecs,
            &gpccs,
            region_base,
            debug_mode,
            workspace,
            output,
            composed,
        ),
    }
}

/// The PMU descriptor words, decoded in a frame of their own (kernel stack gate).
#[inline(never)]
fn gm200_pmu_loader(
    pack: &Pack<'_>,
    scratch: &mut [u8],
    workspace: &mut Workspace,
) -> Result<Loader, Error> {
    Ok(Loader::parse(small(
        pack,
        gm200::PMU_DESCRIPTOR,
        scratch,
        workspace,
    )?)?)
}

/// The client stage of `compose_gm200_rtos_into`, in its own frame (kernel stack gate).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn gm200_rtos_clients(
    pack: &Pack<'_>,
    fecs: &Plan<'_>,
    gpccs: &Plan<'_>,
    pmu_loader: Loader,
    pmu_hwcfg: u32,
    region_base: u64,
    debug_mode: bool,
    workspace: &mut Workspace,
    output: &mut [u8],
    composed: &mut Composed,
) -> Result<(), Error> {
    let pmu_image = record(pack, gm200::PMU_IMAGE)?;
    let mut pmu = Client {
        entry: Entry::from_loader(
            signature(pack, gm200::PMU_SIGNATURE, FALCON_PMU)?,
            pmu_loader,
            pmu_image.header.decoded_size,
            Policy {
                falcon_3a2: false,
                ..GM200_LAZY
            },
        ),
        image: Image::Packed(pmu_image),
        dma_context: 0,
        // The argument block sits at the top of DMEM; a DMEM that cannot hold it (for
        // example a failed HWCFG read decoding to 0) is refused.
        arguments: Some(
            dmem_bytes(pmu_hwcfg)
                .checked_sub(gm200::PMU_ARGUMENT_BYTES)
                .ok_or(Error::Clients)?,
        ),
        required: true,
    };
    let mut gpccs_client = Client {
        entry: Entry::from_plan(gpccs, GM200_LAZY),
        image: Image::Assembled(gpccs),
        dma_context: 0,
        arguments: None,
        required: true,
    };
    let mut fecs_client = Client {
        entry: Entry::from_plan(fecs, GM200_LAZY),
        image: Image::Assembled(fecs),
        dma_context: 0,
        arguments: None,
        required: true,
    };
    compose_into(
        &mut [&mut gpccs_client, &mut fecs_client, &mut pmu],
        region_base,
        debug_mode,
        workspace,
        output,
        composed,
    )
}

/// The client stage of `compose_gm200_into`, in its own frame (kernel stack gate).
#[inline(never)]
fn gm200_clients(
    fecs: &Plan<'_>,
    gpccs: &Plan<'_>,
    region_base: u64,
    debug_mode: bool,
    workspace: &mut Workspace,
    output: &mut [u8],
    composed: &mut Composed,
) -> Result<(), Error> {
    let mut gpccs_client = Client {
        entry: Entry::from_plan(gpccs, GM200_DIRECT),
        image: Image::Assembled(gpccs),
        dma_context: 0,
        arguments: None,
        required: true,
    };
    let mut fecs_client = Client {
        entry: Entry::from_plan(fecs, GM200_DIRECT),
        image: Image::Assembled(fecs),
        dma_context: 0,
        arguments: None,
        required: true,
    };
    compose_into(
        &mut [&mut gpccs_client, &mut fecs_client],
        region_base,
        debug_mode,
        workspace,
        output,
        composed,
    )
}

#[cfg(test)]
#[path = "wpr_blob_tests.rs"]
pub(crate) mod tests;
