# Tesla M40 Read-Only Stock 580 Register Snapshot Plan (405 MHz & 3004 MHz)

Prepared (not run) for future owner-approved execution on the tower under NVIDIA's stock `580.196.07` driver.

- Script: [tools/m40-stock-snapshot.py](../tools/m40-stock-snapshot.py)
- **Status:** Prepared and syntax/self-tested offline on Mac only. **Never run against hardware, tower, or `sudo`.**
- Does **not** touch `~/qwen_swap.py`, `~/serve_qwen4.sh`, `~/llama-deploy/`, or memory clock offsets.

## What this snapshot settles

From `docs/m40-vbios-crosscheck.md` (`agent/b-vbios-crosscheck`, section 5):

1. **`0x132004`, `0x132024`, `0x132030`, `0x132034`, `0x1373f4` at P0 (3004 MHz):** settles whether stock passes `1_502_000` (`P2=2`, bit 28 set) or `3_004_000` (`P2=1`) and whether stock puts fractional SDM on MPLL or REFPLL.
2. **`0x10f348` (MR7) at P8 (405 MHz) and P0 (3004 MHz):** settles bit 8 (`0x100`), where `memclk_switch::adjust_348` writes `0` while `mclk.py` left it at `1`.
3. **All 26 `P0_EXTRA` registers (`0x10f288/2c4/2c8/2e0/2ec`, `0x10f67c/6a8/6ac/6b0/6b4`, `0x10f6c0..0x10f6fc`) and `0x10f200` bits `[29:27]` (`0x38000000`):** confirms values under live stock 580 at P8 vs P0.
4. **Core clock & voltage baseline:** confirms live `GPCPLL`/`XBARPLL`/`SYSPLL`/`SPPLL0`/`SPPLL1`, OneSrc dividers (`0x1371d0/d4/d8`, `0x13726c`), and `VID0` PWM (`0x020340/020344`) at idle and P0 without touching `GPCPLL` or `SEL_VCO`.

## Safety rules enforced by the script

- **Read-only BAR0 only:** opens `/sys/bus/pci/devices/<bdf>/resource0` with `os.O_RDONLY | os.O_NOFOLLOW`, verifies regular file and size `>= 16 MiB`, and maps with `mmap.PROT_READ`. Zero BAR0 write helpers, zero `O_RDWR`/`PROT_WRITE`/`struct.pack_into`, zero `/dev/mem` fallback (`O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW` is allowed strictly in `write_snapshot_json` for `--out`, refusing symlinks and overwrites).
- **Concurrency lock & subprocess timeout:** acquires non-blocking exclusive `flock` on `/tmp/m40.lock` (refusing symlinks/non-regular files) around live snapshots per `HANDOFF.md`, and enforces `timeout=30` on `nvidia-smi` queries.
- **Explicit dual flag:** defaults to `--dry-run` (touches no hardware files). Live reading requires **both** `--run-on-tower` and `--owner-approved`.
- **Before-and-after checks:** verifies `vendor=0x10de`, `device=0x17fd` (Tesla M40), bound driver `nvidia`, `enable=1`, `power/runtime_status=active` (when present), `PMC_BOOT_0` (`0x120xxxxx` GM200), and read-only `nvidia-smi` (`driver_version`, `pstate`, `clocks.gr`, `clocks.mem`, `power.draw`, `temperature.gpu`, `memory.used`). Aborts if `driver_version`, `pstate`, `clocks.gr`, `clocks.mem`, `PMC_BOOT_0`, or `CRYSTAL_STRAP` changes between start and end.
- **Immediate fault abort:** stops on the first `0xffffffff` or `0xbadx_xxxx` read (same mask as `src/nvidia/src/gpu/bar0_poll.rs::is_pri_fault_word`).
- **Partition safety:** reads `0x110974 + i * 0x1000` only after confirming `1 <= PARTS (0x022438) <= 16` and skipping bits set in `PMASK (0x021d38)`.
- **Optional narrower passes:** `--skip-p0-extra` and `--skip-fbpa-status` let the owner run a smaller first snapshot if desired.

## Included registers (131 static + active FBPA status)

Every register below is already read by our code, stock `580.196.07` (`nv-kernel.o_binary`), or `m40-recordings/` (with `p0_extra` explicitly noted as observed written by stock 580 on this M40).

### 1. Identity & Straps (`identity`, 4 regs)

| Offset | Name | Source | Why reading is harmless |
|---|---|---|---|
| `0x000000` | `PMC_BOOT_0` | `gm107_clock.rs:111`, `maxwell_clock.rs:141`, `gm200_clock_boost.rs:740` | Static chip ID latch; pure read (re-read at end). |
| `0x101000` | `CRYSTAL_STRAP` | `gm107_clock.rs:34`, `maxwell_clock.rs:18`, `mclk.py:58` | Power-on strap latch; pure read (re-read at end). |
| `0x022438` | `PTOP_FBPA_COUNT` | `mclk.py:226` | Hardware partition count fuse; pure read. |
| `0x021d38` | `FBP_DISABLE_MASK` | `mclk.py:227` | Floorsweep disable mask; pure read. |

### 2. Voltage PWM (`voltage`, 2 regs)

| Offset | Name | Source | Why reading is harmless |
|---|---|---|---|
| `0x020340` | `VID0_PWM_PERIOD` | `nvml_ctrl.rs:6193,6274`, `gm107_p0_boost.rs:18` | PWM period config latch; pure read. |
| `0x020344` | `VID0_PWM_DUTY` | `nvml_ctrl.rs:6193,6274`, `gm107_p0_boost.rs:19` | PWM duty config latch; pure read. |

### 3. Core PLLs, Muxes & Dividers (`core_clocks`, 33 regs)

| Offset(s) | Name(s) | Source | Why reading is harmless |
|---|---|---|---|
| `0x00e800`, `0x00e804` | `SPPLL0_CFG`, `SPPLL0_COEFF` | `gm200_clock_boost.rs:53,55,745,749`, `pmu_level.rs` | Control/lock status and coeff latch; no read-to-clear. |
| `0x00e820`, `0x00e824` | `SPPLL1_CFG`, `SPPLL1_COEFF` | `maxwell_clock.rs:21,22` | Control/lock status and coeff latch; no read-to-clear. |
| `0x137100` | `SEL_VCO` | `maxwell_clock.rs:19`, `gm200_clock_boost.rs:65,1155` | Mux select latch; pure read. |
| `0x137000`, `0x137004`, `0x13700c`, `0x137014` | `GPCPLL_CFG`, `COEFF`, `CFG2`, `DVFS1` | `maxwell_clock.rs:66-70`, `gm200_clock_boost.rs:72-77` | Pure reads. Note: the 2026-12-06 M40 wedge required *writing* `0x137000` enable with preset `0x0001_4201` and then *writing* `0x137100` bit 0; reading does not disturb `GPCPLL`. |
| `0x137040`, `0x137044`, `0x13704c`, `0x137050` | `XBARPLL_CFG`, `COEFF`, `CFG2`, `SSD0` | `maxwell_clock.rs:80-84` | PLL status and coeff/SDM latches; pure read. |
| `0x1370e0`, `0x1370e4`, `0x1370ec`, `0x1370f0` | `SYSPLL_CFG`, `COEFF`, `CFG2`, `SSD0` | `maxwell_clock.rs:94-98` | PLL status and coeff/SDM latches; pure read. |
| `0x137120`, `0x137128`, `0x13713c` | `GPC`/`XBAR`/`SYS_REF_SRC` | `maxwell_clock.rs:64,78,92` | Refclk mux select latches; pure read. |
| `0x137140`, `0x137148`, `0x13715c` | `GPC`/`XBAR`/`SYS_REF_DIV` | `maxwell_clock.rs:65,79,93` | Refclk LDIV latches; pure read. |
| `0x137160`, `0x137164`, `0x137168`, `0x13717c`, `0x137180` | `GPC`/`LTC`/`XBAR`/`SYS_ALT_SRC`, `NVDCLK_SRC` | `maxwell_clock.rs:62,76,90,102`, `gm200_clock_boost.rs:86-92,1158-1161` | OneSrc mux select latches; pure read. |
| `0x1371d0`, `0x1371d4`, `0x1371d8`, `0x13726c`, `0x137270` | `GPC`/`LTC`/`XBAR`/`SYS_ALT_DIV`, `NVDCLK_LDIV` | `maxwell_clock.rs:63,77,91,103`, `gm200_clock_boost.rs:94-100,1162-1165` | OneSrc LDIV latches; pure read. |

### 4. Memory PLLs & Muxes (`mclk_plls`, 19 regs)

| Offset(s) | Name(s) | Source | Why reading is harmless |
|---|---|---|---|
| `0x132000`, `0x132004` | `DRAMPLL_CFG`, `DRAMPLL_COEFF` | `gm107_clock.rs:41-42`, `mclk.py:314,328,674` | MPLL control/status and coeff latch; no read-to-clear. |
| `0x132020`, `0x132024`, `0x132028`, `0x13202c`, `0x132030`, `0x132034` | `REFMPLL_CFG`, `COEFF`, `CFG2_STEP`, `MODE`, `SSD0`, `SSD1` | `gm107_clock.rs:37-40`, `gm200_clock_boost.rs:144-149`, `mclk.py:313-323,668-669` | REFMPLL config/coeff/SDM latches; pure read. |
| `0x132040` | `REFMPLL_CTRL_40` | Stock `_nv020816rm` Phase A (`m40-mclk-builder.md:144`), `mclk.py:402,423` | Read by stock before switching; pure config latch. |
| `0x137300`, `0x137310`, `0x137320`, `0x137360`, `0x137380` | `DRAMCLK_ALT_*`, `REFMPLL_REF_SRC` | `gm107_clock.rs:36`, `gm200_clock_boost.rs:133-137,770-773` | Bypass mux/div/mode latches; pure read. |
| `0x137390` | `FBPA_PLL_STATUS` | `gm200_clock_boost.rs:138,791`, `mclk.py:322,330` | Repeatedly polled PLL ready/lock status; no read-to-clear. |
| `0x1373ec`, `0x1373f0`, `0x1373f4`, `0x1373f8` | `FBIO_MODE_3EC`, `DRAMCLK_BYPASS_CTRL`, `FBIO_MODE_SWITCH`, `FBIO_MODE_3F8` | `gm107_clock.rs:35`, `gm200_clock_boost.rs:139-140`, stock `_nv020816rm` Phase A, `mclk.py:339,341,667` | Read by stock & `mclk.py`; pure mux/mode latches. |

### 5. GDDR5 Mode Registers (`fb_mode_regs`, 10 regs)

| Offset(s) | Name(s) | Source | Why reading is harmless |
|---|---|---|---|
| `0x10f300`, `0x10f330`, `0x10f334`, `0x10f338`, `0x10f33c`, `0x10f340`, `0x10f344`, `0x10f348`, `0x10f34c`, `0x10f354` | `MR0`..`MR8`, `MR15` | `mclk.py:224-225,914`; `0x10f33c,348` read in `_nv020816rm` Phase A; `0x10f338` in Phase E; `0x10f300,330,334,340,344,348,354` in `_nv045782rm` | Shadowed mode-register latches; reading does not issue a DRAM MRS command. |

### 6. FBPA / FBHUB Timings & Config (`fb_timings`, 37 regs)

| Offset(s) | Source | Why reading is harmless |
|---|---|---|
| `0x10f200` | Stock `_nv045581rm(0x200)` in `_nv020816rm` Phase A; `mclk.py:369,465,491,616` | FBPA config latch (bit 31 triggers only on write). |
| `0x10f224`, `0x10f248`, `0x10f24c`, `0x10f250`, `0x10f290`, `0x10f294`, `0x10f298`, `0x10f29c`, `0x10f2a0`, `0x10f2a4`, `0x10f2a8`, `0x10f2ac`, `0x10f2cc`, `0x10f2e8`, `0x10fec4`, `0x10fec8` | Stock `_nv045806rm` / `_nv045703rm` (`m40-mclk-builder.md:88,214`); `mclk.py:479-482,544-552` | Pure FBPA timing config latches (read-modify-written via `fuc.mask`). |
| `0x10f604`, `0x10f60c`, `0x10f610`, `0x10f614`, `0x10f65c`, `0x10f670`, `0x10f694`, `0x10f698`, `0x10f69c`, `0x10f6b8`, `0x10f6bc` | Stock `_nv020816rm` Phase A (`0x604,60c,670,694`), `_nv045806rm` (`0x610,614`), `_nv045822rm` (`0x65c`); `mclk.py:381-382,438-468` | Pure FBIO / byte-lane config latches. |
| `0x10f800`, `0x10f808`, `0x10f824`, `0x10f82c`, `0x10f830`, `0x10f870`, `0x10f978` | Stock `_nv020816rm` Phase A (`0x800,808,824,830,978`), `_nv045806rm` (`0x82c,870`); `mclk.py:384-527,581` | Pure FBIO config latches. Note: `0x10f830` bit 24 stalls FB clients only when *written*. |
| `0x100770`, `0x100778` | Stock `_nv045806rm`; `mclk.py:536,543` | Pure FBHUB config latches. |

*(Count check: `4 + 2 + 33 + 19 + 10 + 37 + 26 = 131` static registers, plus dynamic active FBPA `0x110974..`.)*

### 7. `P0_EXTRA` Extended Timings & Pads (`p0_extra`, 26 regs, optional `--skip-p0-extra`)

- `0x10f288`, `0x10f2c4`, `0x10f2c8`, `0x10f2e0`, `0x10f2ec`
- `0x10f67c`, `0x10f6a8`, `0x10f6ac`, `0x10f6b0`, `0x10f6b4`
- `0x10f6c0..0x10f6fc` (16 consecutive 32-bit regs, stride `4`)
- **Provenance & harmlessness note (honesty check):** `mclk.py:20-22,485` writes these with `fuc.wr` rather than reading them, and `_nv045806rm` in 580.196.07 does not reference them directly. All except `0x10f67c` appear in the earlier live M40 stock 580 P0 note (`What I told Colab - Qwen4 on the M40.md:3543`, `[O]`); `0x10f67c` appears only in `mclk.py:21` / `mclk_run.log:151`. Treat them as **assumed latches (not read by `mclk.py` or `_nv045806rm`)**, and use `--skip-p0-extra` if you want to skip them on a first pass.

### 8. Active FBPA Training Status (`fbpa_train_status`, dynamic, optional `--skip-fbpa-status`)

- `0x110974 + i * 0x1000` for `i in 0..PARTS` where `(PMASK & (1 << i)) == 0` (on M40 with `PARTS=6, PMASK=0`: `0x110974..0x115974`).
- Source: stock `_nv044272rm` (`m40-mclk-builder.md:70`) and `mclk.py:238-240`.
- Harmlessness: repeatedly polled in a loop waiting for nibble `[3:0] == 0`, so not read-to-clear. Gated by `PARTS` (`1..=16`) and `PMASK` so fused-off partitions are never touched.

## Explicitly excluded registers (potential side effects or unneeded)

| Register(s) | Reason excluded |
|---|---|
| `0x10f310`, `0x10f314`, `0x10f318` | Write-1 MR / precharge / refresh trigger registers (never read in `mclk.py` or stock). |
| `0x10f210` | Self-refresh / precharge command trigger (written `0`/`0x80000000` only). |
| `0x10f090` | Sequencer / FBPA command latch (write-only sequence in `mclk.py` and stock). |
| `0x10f910`, `0x10f914` | Bit 31 launches GDDR5 link training. Excluded conservatively even though stock `_nv020816rm` Phase A reads `0x914`. |
| `0x10f900`/`904`, `0x10f918`/`91c`, `0x10f920`/`924`, `0x10f968`/`96c` | Indirect link-training table index/data ports (`mclk.py:722-729`); reading/writing interacts with indexed table access and is unneeded for clock/FB diff. |
| `0x100710`, `0x100750` | FBHUB training handshake/trigger (`0x100750 |= 8`, `0x100710 = 0`, polled for bit 31); unproven whether reading clears status. |
| `0x002100`, `0x00254c` | PFIFO interrupt and scheduler error status registers (`mclk.py:856`); excluded to avoid any read-to-clear risk. |
| `0x001620`, `0x002630`, `0x002640`, `0x0026f0`, `0x002a0c`, `0x409c18`, `0x409c24`, `0x41ac24` | PFIFO / host-interface quiesce and FECS ctxctl status registers; outside clock/FB scope. |
| `0x10a1c0..0x10a1c8` | Falcon DMEM auto-increment read/write ports — reading advances the internal address pointer! |
| `0x10a250` (`SCTL1`), `0x10a7c0`, `0x10a7e0`, `0x10a7e4` | Falcon security/PMU MEM_PAUSE mailboxes (`mclk.py:35` even special-cases `0x10a7c0 == 0xffffffff`). |
| `0x00d604`, `0x00d638` | GPIO output/trigger registers. |
| `0x088050` | ROM shadow enable register (not needed). |
| `0x700000..0x7fffff` | PRAMIN VRAM window (not a clock register; outside scope). |
| `0x10f400/410/420/430/440/444/468` | Already 100% matched in `b-vbios-crosscheck` Section 3A; omitted to keep snapshot minimal. |
| `0x10f30c`, `0x10f324`, `0x10f328`, `0x10f35c`, `0x10fa04`, `0x10fb20..b7c`, `0x10fc20..c7c`, `0x10fd40`, `0x10f4c0`, `0x10fe00`, `0x137330`, `0x1328a0` | Either write-only/secondary/GDDR5X-gated or not read in `mclk.py` / not needed for open questions. |

## Owner runbook (ONLY when you choose to run it on the tower)

```bash
# 1. Preview the exact register plan (touches nothing):
python3 tools/m40-stock-snapshot.py --label dry

# 2. Capture idle P8 (405 MHz) under stock 580:
sudo python3 tools/m40-stock-snapshot.py --pci 0000:01:00.0 --label 405 \
  --run-on-tower --owner-approved --out /tmp/m40-snap-405.json

# 3. While card is steady at P0 (3004 MHz) under stock 580:
sudo python3 tools/m40-stock-snapshot.py --pci 0000:01:00.0 --label 3004 \
  --run-on-tower --owner-approved --out /tmp/m40-snap-3004.json

# 4. Compare offline:
python3 tools/m40-stock-snapshot.py --diff /tmp/m40-snap-405.json /tmp/m40-snap-3004.json
```

*(Note: verify `sudo` is only needed for `resource0` read permission; keep clocks steady during each capture or the script aborts and reports the drift.)*

## Local Mac verification vs unproven

- **Verified on Mac:** `python3 -m py_compile`, `--selftest` (AST read-only check keeping `O_WRONLY` strictly inside `write_snapshot_json`, PCI identity rejection, GM200 `PMC_BOOT_0` check, immediate fault abort on `0xffffffff`/`0xbad00100`/`0xbadf1200`, `PARTS`/`PMASK` filtering, before/after state-drift detection, `/tmp/m40.lock` contention & symlink rejection, `resource0` symlink/size checks, `--out` symlink/overwrite refusal, `nvidia-smi` timeout abort, offline `--diff`), `--dry-run`, and CLI refusal when missing either `--run-on-tower` or `--owner-approved`.
- **Unproven (needs owner on tower):** actual sysfs `resource0` read permissions/behavior under stock `580.196.07` (whether any of the 26 `P0_EXTRA` or `fb_timings` regs return `0xbadfxxxx` under stock P8/P0 clock gating), and the live 405 MHz / 3004 MHz register values themselves.
