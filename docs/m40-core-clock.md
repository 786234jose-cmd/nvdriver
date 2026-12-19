# Tesla M40 Core Clock Analysis and Safe Opt-In Design

This document records the merge and adaptation of `sithglan/feat/gm200-clock-boost`
(PR #1602, commit `056d4326ff98cef9c087b442198292a219618b02`) for the Tesla M40
(`10de:17fd`, subvendor/subdevice `10de:1173`, VBIOS `84.00.56.00.03`).

Nothing in this branch has been loaded or run on the M40 yet. Every new behavior
is off by default (`gm200_core_clock=0`).

## 1. What happened on 2026-12-06 (the `0x137000` / `0x137100` wedge)

Source: owner notes in `/Users/jose/Desktop/What I told Colab - Qwen4 on the M40.md`
(lines 3420-3422 and 3605-3617).

- Stable divider result first: stepping `GPC_ALT_DIV` (`0x1371d0`) from
  `0x8710_0003` (divide by 5 = `324 MHz 1x`) through `0x8710_0002` (`405 MHz`) and
  `0x8710_0001` (`540 MHz`) to `0x8710_0000` (divide by 2 = `810 MHz 1x`) worked;
  stepping `0x1371d4`/`0x1371d8` from divide-by-4 to divide-by-3 (`1080 MHz 2x` =
  `540 MHz 1x`, the VBIOS P0 value) also worked.
- What wedged the GPU: enabling `GPCPLL` (`0x137000`) with its preset boot
  coefficient `0x0001_4201` (where the lock bit read set), then setting `SEL_VCO`
  (`0x137100`) bit 0. Every subsequent PRI register read (including `0x120xxx` and
  `0x88000`) returned `0xbad00100`; only PMC and PTIMER answered. Recovery required
  a GPU reset (VM 106 restart).
- Arithmetic explanation (confirmed against M40 VBIOS `84.00.56.00.03` table `0x4d19`):
  - On GM200, `GPC_REF_SRC` (`0x137120`) = `3` (`SPPLL0 = 1620 MHz`) and
    `GPC_REF_DIV` (`0x137140`) = `0x8710_0606` (`/4`), so `ref = 405 MHz` (not the
    27 MHz crystal).
  - Preset `0x0001_4201` encodes `PL = 1`, `N = 66 (0x42)`, `M = 1`.
  - On a `405 MHz` reference: `u = ref / M = 405 MHz` (VBIOS `max_u = 110 MHz`),
    `VCO = 405 * 66 / 1 = 26,730 MHz` (VBIOS `max_vco = 2,800 MHz`),
    `1x = 13,365 MHz` (VBIOS boost cap `1,112 MHz`).
  - Even under the mistaken `27 MHz` reference assumption, `M = 1` violates the
    VBIOS limits (`M = 8..=8` in `rec[0]`, `M = 10..=10` in `rec[1]`) and `u = 27 MHz`
    is below `min_u = 50 MHz` (`rec[0]`) / `40 MHz` (`rec[1]`).

## 2. Tesla M40 VBIOS `84.00.56.00.03` decoded limits (values only; ROM not committed)

All offsets are relative to the start of `m40_vbios.bin` (524,288 bytes, `BIT` at `0x1e0`,
`PCIR` image 0 length `0xf200`, `10de:17fd`).

- **PLL Info Table v0x40** (`BIT 'C'` v1 at `0x29f`, `+0x08` u16 = `0x4d19`, header
  `[0x40, 5, 0x10, 0x0d, 0x10]`; layout verified in `pll_limits.rs` from 580.178.04
  `_nv000280rm`):
  - `GPCPLL` (`id = 0x08`, `reg = 0x0013_7000`, `rptr = 0x4e5e`, `rcnt = 2`):
    - Reference range `w1..=w2`: **`405..=405 MHz`**.
    - Entry words `w3 = 1771 MHz`, `w4 = 1800 MHz` (meaning not relied upon here).
    - `rec[0]`: `VCO = 1400..=2800 MHz`, `u = 50..=110 MHz`, `M = 8..=8`,
      `N = 8..=255`, `PL = 1..=2`, `flags = 0x0238`.
    - `rec[1]`: `VCO = 900..=1800 MHz`, `u = 40..=110 MHz`, `M = 10..=10`,
      `N = 8..=255`, `PL = 1..=2`, `flags = 0x0238`.
  - `LTCPLL` (`0x0a`, `0x137020`), `XBARPLL` (`0x0b`, `0x137040`), `SYSPLL` (`0x07`,
    `0x1370e0`): `w1 = w2 = 810 MHz`, `rec[0]`: `1400..=2800 MHz`, `u = 25..=60 MHz`.
  - `REFMPLL` (`0x0c`, `0x132020`): `w1 = w2 = 27 MHz`, `rec[0]`: `600..=1200 MHz`,
    `u = 25..=75 MHz`, `M = 1..=255`, `N = 8..=255`, `PL = 1..=63`.
  - `SPPLL0`/`SPPLL1` (`0x41`/`0x42`, `0x00e800`/`0x00e820`): `w1 = w2 = 27 MHz`,
    `rec[0]`: `800..=1620 MHz`, `u = 25..=75 MHz`.
- **Virtual P-state Table v1.0** (`BIT 'P'` v2 at `0x2e9`, `+0x38` = `0x6ebc`; verified
  in `nvml_ctrl.rs` `read_prom_vbios_vpstate_v10_boost_khz` from 580.178.04
  `_nv000272rm`/`_nv058431rm`):
  - `row[0]` (`boost_row = hdr[16] = 0`): P0 (`0x0f`), `0x08b0` = `2224 * 500 kHz` =
    **`1,112,000 kHz` (`1,112.0 MHz 1x`)**.
  - `row[1]` (`hdr[17] = 1`): P0 (`0x0f`), `0x0767` = `1895 * 500 kHz` =
    `947,500 kHz` (`947.5 MHz 1x`, matching M40 base spec).
- **P-state Table v4.0** (`BIT 'P' + 0x00` = `0x6a3f`; `clk[3]` verified in `nvml_ctrl.rs`,
  other slots cross-checked with 2026-12-06 note):
  - P8 (`0x07`): `clk[0]=648` (GPC2CLK = `324 MHz 1x`), `clk[1]=clk[2]=clk[4]=810`
    (`405 MHz 1x`), `clk[3]=405` (MCLK).
  - P0 (`0x0f`): `clk[0]=1190` (GPC2CLK), `clk[1]=clk[2]=clk[4]=1080`
    (`540 MHz 1x`), `clk[3]=3004` (MCLK).
- **Clock Range observation** (`BIT 'P' + 0x30` = `0x6b8a`; **not** independently
  verified against stock disassembly, recorded for transparency only):
  - Bytes at `0x6bcc`: `e0 01 27 04 b4 08` -> `0x0427 = 1063 MHz 2x` (`531.5 MHz 1x`),
    `0x08b4 = 2228 MHz 2x` (`1,114.0 MHz 1x`), matching the 2026-12-06 observation of
    stock boost at `1,114 MHz`.
  - Code enforces the verified VPSTATE v1.0 ceiling (`1,112,000 kHz`), **not** `0x6b8a`.
- **Voltage Device Table v5.0** (`BIT 'P' + 0x0c` = `0x75a0`; verified in `nvml_ctrl.rs`
  `read_prom_vbios_volt_pwm_v50` from 580.178.04 `_nv000251rm`):
  - PWM mode `3`: `min_uv = 600,090`, `max_uv = 1,275,000`, `base_uv = 600,090`,
    `offset_scale_uv = 674,390`.
  - With cold-boot `0x20340 = 0x6c` (108):
    - `0x20344 = 0x3c` (60): **`974,751 uV`** (~0.975 V, M40 cold boot, 2026-12-06)
    - `0x20344 = 0x43` (67): `1,018,461 uV` (~1.019 V, tested manually 2026-12-06)
    - `0x20344 = 0x4c` (76): `1,074,660 uV` (~1.075 V, stock boost state 2026-12-06)

### Why `N = 43` (`1,088.437 MHz`) vs `N = 44` (`1,113.75 MHz`)

On `ref = 405 MHz`, `M = 8`, `PL = 1` (`u = 50.625 MHz`, inside `50..=110 MHz`):

| Coeff | `N` | VCO (MHz) | 1x Clock (kHz) | vs VPSTATE `1,112,000 kHz` | vs `0x6b8a` `1,114 MHz` |
|---|---|---|---|---|---|
| `0x0001_2808` | `40` | `2025.000` | `1,012,500` | OK (PR #1602 default) | OK |
| `0x0001_2b08` | `43` | `2176.875` | `1,088,437` | OK (highest integer `<= 1,112 MHz`) | OK |
| `0x0001_2c08` | `44` | `2227.500` | `1,113,750` | **Rejected** (`+1,750 kHz`) | Below `1,114` |

`gm200_clock_boost` clamps strictly to the verified `nvml_ctrl` VPSTATE v1.0 ceiling
(`1,112,000 kHz`). It therefore picks `N = 43` (`1,088.437 MHz`) when asked for
`1,113,750` or higher, and rejects `0x0001_2c08` (`N = 44`) directly.

## 3. Differences between PR #1602 (GTX 980 Ti) and Tesla M40

1. **Unconditional execution:** PR #1602 boosted every `ChipId::Gm200` automatically.
   This branch gates everything behind `gm200_core_clock` (default `0` = off, zero
   clock register reads or writes, no spurious `restore_err` on teardown).
2. **Cold-boot `GPC_ALT_DIV`:** PR #1602 required `0x8710_0002` (`405 MHz`) and restored
   to `405 MHz`. M40 cold boot is `0x8710_0003` (`324 MHz`). Modes `1`/`2` accept both
   `324` and `405` MHz and restore every domain to its exact saved boot divider.
3. **`LTC`/`XBAR`/`SYS` target:** PR #1602 stepped all four domains to `810 MHz 1x`
   (`1620 MHz 2x`). M40 VBIOS P0 lists `1080 MHz 2x` (`540 MHz 1x`), so modes `1`/`2`
   cap `LTC`/`XBAR`/`SYS` at `0x8710_0001` (`540 MHz 1x`).
4. **No VBIOS limit checks:** PR #1602 hardcoded `GPC_COEFF_1012_MHZ` without parsing
   the VBIOS. Mode `2` parses `BIT 'C'` v1/v2 -> PLL Info Table v0x40 (`id=0x08`),
   VPSTATE v1.0, and Voltage Device Table v5.0 directly from BAR0 `PROM_BASE` (`0x30_0000`)
   with zero heap/stack ROM buffer.
5. **Direct CPU `REFMPLL` switch:** PR #1602 switched DRAM onto `OneSrc` and reprogrammed
   `REFMPLL` from `405` to `486 MHz`. On M40, direct CPU MCLK switching broke PMU
   bring-up (#859). That path is isolated in mode `3` and **refused on `0x17fd`**.
6. **Rollback bug in PR #1602:** When `GPC_COEFF` write/verify failed before enable,
   PR #1602's rollback still executed `wr(io, GPC_PLL, PLL_IDLE | PLL_ENABLE)` to clear
   `PLL_SYNC` — which would assert `PLL_ENABLE` with M40's unsafe preset `0x0001_4201`.
   Fixed by tracking `sync_touched` and only writing `PLL_IDLE | PLL_ENABLE` during
   rollback if `PLL_SYNC` was actually written.
7. **Voltage:** PR #1602 left boot voltage unchanged (`~973 mV` on 980 Ti). M40 cold boot
   is `~975 mV`, whereas stock boost at `1,114 MHz` used `~1.075 V` (`0x4c`). Whether
   `1,012.5 MHz` or `1,088.4 MHz` is stable at `~975 mV` on M40 is **untested**. This
   code never writes `0x20340`/`0x20344`.
8. **Merge note (`rmapi_node.rs`):** PR #1602's `rmapi_node.rs` change is retained from
   the merge: on GM200, if live MCLK reading/decoding fails (`Err(Unreadable)` or
   `Ok(None)`), it clears `live_mclk_khz`/`live_mclk_observed` and sets `State::Failed`
   instead of retaining a stale sample.

## 4. Module parameters (default off)

| Parameter | Default | Values |
|---|---|---|
| `gm200_core_clock` | `0` | `0` = off (no reads/writes); `1` = OneSrc dividers only (`GPC` -> `810`, `LTC`/`XBAR`/`SYS` -> `540`); `2` = OneSrc + VBIOS-checked integer `GPCPLL` (no MCLK); `3` = legacy PR #1602 full boost incl. `REFMPLL` `486 MHz` (refused on M40 `0x17fd`). Unknown values fail closed to `0`. |
| `gm200_gpc_khz` | `0` | Target 1x GPC clock in kHz for mode `2`. `0` = `1_012_500` kHz (`N=40`), clamped to VBIOS VPSTATE v1.0 ceiling. |

## 5. Checks before every hardware step

### Before any write (all modes > 0)
1. `mode != Off`; reject unknown mode values (fail closed).
2. If `mode.touches_mclk()` (mode `3`): refuse if `pci_device == 0x17fd` (Tesla M40).
3. Reserve a verified identity slot (`reserve_gm200_clock_recovery`: non-zero PCIe DSN
   or BAR0 silicon fuse UUID, plus module pin) so teardown can recover on failure.
4. Read every preflight/snapshot register and abort on any PRI fault (`0xbad*` or
   `0xffff_ffff`): `SEL_VCO`, `SPPLL0_CFG/COEFF`, `GPC/LTC/XBAR/SYS` alt src and div,
   `GPC_PLL/COEFF/DVFS1/REF_SRC/REF_DIV`, `DRAMCLK_*`, `REFMPLL_*`.
5. Require `SEL_VCO == 0`, `SPPLL0` locked at `1620 MHz` (`0x0506_3c01`),
   `GPC/XBAR/SYS` alt src `== 3`, `XBAR/SYS` div `== 0x8710_0002`, and `GPC` div in
   `{0x8710_0003, 0x8710_0002}` (mode `3`: `0x8710_0002` only).

### Additional pre-write checks for mode `2` (`GpcPllNoMclk`)
6. `GPC_PLL & (LOCKED | SYNC | ENABLE) == 0`, `GPC_REF_SRC == 3`, `GPC_REF_DIV == 0x8710_0606`.
7. Parse `GpcVbiosLimits` from BAR0 `PROM_BASE` (`0x30_0000`) with bus-fault tracking;
   require `BIT 'C'` v1/v2 -> PLL Info Table v0x40 `id=0x08` (`reg=0x137000`) AND
   VPSTATE v1.0 boost limit (`Some(cap)`).
8. Compute live `ref_khz` from `0x101000`, `0xe800`/`0xe804`, `0x137120`, `0x137140`
   (do not assume 27 MHz or 405 MHz) and check `ref_min_mhz..=ref_max_mhz`.
9. Run `plan_gpc_pll_coeff` and `validate_gpc_pll_coeff`: require non-zero `M, N, PL`,
   upper bits clear, `M/N/PL/u/VCO` inside VBIOS record bounds, and `out_1x_khz <= cap`.
10. If VBIOS Voltage Device Table v5.0 is present, read `0x20340`/`0x20344` read-only
    and require a valid voltage inside `min_uv..=max_uv` (never write PWM registers).

### Step 1: OneSrc bypass dividers
11. Step upward one half-step at a time: (`324 -> 405` if GPC started at `324`),
    `405 -> 540` (all active domains), `540 -> 810` (`GPC` only in modes `1`/`2`; all
    active domains in mode `3`). Verify readback after every write before delaying
    `20 us` and advancing. On failure, step back down to saved `orig_*_div`.

### Step 2: `GPCPLL` integer mode (modes `2` and `3` only)
12. Write and read-back-verify `GPC_DVFS1 = orig_gpc_dvfs1 & 0x8000_ffff`.
13. Write and read-back-verify `GPC_COEFF = target_coeff`.
14. Re-read `GPC_REF_SRC`, `GPC_REF_DIV`, and `GPC_COEFF`, and (mode `2`) re-run
    `validate_gpc_pll_coeff(ref_khz, readback_coeff, limits)` **before** setting
    `PLL_ENABLE`.
15. Write `GPC_PLL = PLL_IDLE | PLL_ENABLE`, poll `PLL_LOCKED` up to `500 us` (aborting
    on any PRI fault).
16. Write `GPC_PLL = PLL_IDLE | PLL_ENABLE | PLL_SYNC` and verify `PLL_ACTIVE_MASK`,
    `GPC_COEFF`, `GPC_DVFS1`, `GPC_REF_SRC`, `GPC_REF_DIV`, `SEL_VCO == orig_sel_vco`,
    and `GPC_ALT_SRC == orig_gpc_alt_src` **before** touching `SEL_VCO`.
17. Flip `SEL_VCO` (`orig_sel_vco | 1`) and verify, then `GPC_ALT_SRC`
    (`orig_gpc_alt_src | (1 << 28)`) and verify.

### Teardown / rollback
18. Revert `GPC_ALT_SRC` to `orig_gpc_alt_src` and verify, then `SEL_VCO` to
    `orig_sel_vco & !1` and verify **before** disabling `GPCPLL`.
19. Clear `PLL_SYNC` / `PLL_ENABLE` (`GPC_PLL = PLL_IDLE`) and poll until
    `PLL_ACTIVE_MASK == 0` (up to `500 us`).
20. **Only after** step 19 succeeds, restore `orig_gpc_coeff` (which may be M40's unsafe
    preset `0x0001_4201`), `orig_gpc_dvfs1`, and `orig_gpc_pll`.
21. Step active OneSrc dividers back down (`540 -> 405 -> 324` as needed) to each
    domain's exact saved `orig_*_div`, verifying every write. Retain snapshot and pin
    module if any step fails to confirm.

## 6. Register provenance summary

| Register(s) | Value(s) | Source |
|---|---|---|
| `0x10_1000` | crystal strap | `maxwell_clock.rs` (580.178.04 `_nv020150rm`/`_nv020152rm`) |
| `0x00_e800`, `0x00_e804` | `SPPLL0`, `0x0506_3c01` | `maxwell_clock.rs` (`_nv021066rm`), PR #1602, M40 VBIOS `id=0x41` |
| `0x13_7100` | `SEL_VCO`, bit 0 | `maxwell_clock.rs`, `gm107_p0_boost.rs`, 2026-12-06 M40 recording |
| `0x13_7000`, `0x13_7004` | `GPCPLL` ctl/coeff | `maxwell_clock.rs`, `gm107_p0_boost.rs`, M40 VBIOS `id=0x08`, 2026-12-06 recording |
| `0x13_7014` | `DVFS1 & 0x8000_ffff` | `maxwell_clock.rs` (`_nv021016rm`); mask from PR #1602 (`_nv021098rm`, **untested on M40**) |
| `0x13_7120`, `0x13_7140` | `3`, `0x8710_0606` | `maxwell_clock.rs`, `gm107_p0_boost.rs`, PR #1602, 2026-12-06 M40 recording |
| `0x13_7160`, `0x13_7168`, `0x13_717c` | `3`, bit 28 | `maxwell_clock.rs`, `gm107_p0_boost.rs`, PR #1602 |
| `0x13_7164` | `LTC_ALT_SRC = 3` | PR #1602 only (not independently in `maxwell_clock.rs` or M40 recording) |
| `0x13_71d0`, `0x13_71d4`, `0x13_71d8` | `0x8710_0003..0` | `maxwell_clock.rs`, PR #1602, 2026-12-06 M40 recording |
| `0x13_726c` | `SYS_ALT_DIV` | `maxwell_clock.rs`, PR #1602 (**not individually tested on M40**) |
| `0x02_0340`, `0x02_0344` | read-only PWM check | `nvml_ctrl.rs` (580.178.04 `_nv059252rm`/`_nv000251rm`), 2026-12-06 M40 recording |
| `0x13_7300..0x13_73f4`, `0x13_2020..0x13_2034` | mode `3` only | PR #1602 (GTX 980 Ti, 580.178.04 refs); M40 VBIOS confirms `0x132020` (`id=0x0c`), **refused on M40** |
| `500 us`, `20 us`, `10 us`, `5 us` | delays/timeouts | PR #1602 / `gm107_p0_boost.rs` (**not independently verified in 580.196.07**) |

## 7. Unproven / Needs the owner

- **Not tested on M40 silicon** (no driver build/load/GPU access permitted):
  - `gm200_core_clock=1` (especially `SYS_ALT_DIV = 0x13726c` at `540 MHz` and
    `LTC_ALT_SRC = 0x137164` readback value on M40 cold boot — if M40 reads a value
    other than `3`, `ltc_boosted` simply stays `false` and `LTC` is skipped).
  - `gm200_core_clock=2` at `~975 mV` boot voltage (`1,012.5 MHz` `N=40` and
    `1,088.437 MHz` `N=43`), and whether `DVFS1 & 0x8000_ffff` matches M40's `GPCPLL`.
  - Whether M40 `0x30_0000` PROM shadow is readable right after `activate_legacy_runtime`
    without toggling `0x88050` bit 0 (if unreadable, mode `2` fails closed cleanly).
  - Whether `N=44` (`1,113.75 MHz`) requires `0x4c` (`~1.075 V`) voltage or SDM, and
    why `VPSTATE v1.0` reports `1,112 MHz` while `0x6b8a` shows `2,228 MHz 2x` (`1,114 MHz`).
- **Needs the owner:**
  - Approve a future M40 hardware test starting with `gm200_core_clock=1` first (safe
    divider path) before ever attempting `gm200_core_clock=2`.
  - Decide whether to add M40 V/F voltage stepping (only after stock `580.196.07`
    GPCPLL + voltage trace confirmation) to reach `1,113.75 MHz` (`N=44`) safely.
