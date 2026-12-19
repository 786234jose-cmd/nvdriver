# Tesla M40 VBIOS and PLL Cross-Check (405 MHz and 3004 MHz)

Cross-check run on 2026-12-19 against `/Users/jose/nvdriver-dev/inputs/m40_vbios.bin` (524,288 bytes, VBIOS `84.00.56.00.03`, raw image starting with `55 aa`, no `NVGI` header) using the real Rust code in:

- `src/nvidia/src/gpu/vbios_memclk.rs`
- `src/nvidia/src/gpu/pll_limits.rs`
- `src/nvidia/src/gpu/mclk_pll.rs`
- `src/nvidia/src/gpu/memclk_switch.rs`

Compared against:

- `RECORDED` in `src/nvidia/src/gpu/m40_memclk_script_tests.rs:12-115`
- `/Users/jose/nvdriver-dev/m40-recordings/mclk.py`
- `/Users/jose/nvdriver-dev/m40-recordings/mclk_down.log` (3004 -> 405 MHz, step 1 and step 2)
- `/Users/jose/nvdriver-dev/m40-recordings/mclk_run.log` (405 MHz step 1, 3004 MHz step 2, `--p0fix`)
- `/Users/jose/nvdriver-dev/m40-recordings/mclk_hold.log` (405 MHz and 3004 MHz with training + GPIO + `--p0fix`)
- `/Users/jose/nvdriver-dev/m40-recordings/mclk_run1.log`, `mclk_nt.log`, `mclk_sk.log`, `mclk_trace.log`

No VBIOS image or raw ROM dump is committed to this repository. The live-image test `vbios_memclk::tests::tesla_m40_vbios_memclk_crosscheck` is `#[ignore]` and reads `NV_RS_GM200_VBIOS`. Non-ignored tests pin the extracted numeric expectations without needing the VBIOS file.

## Key findings

1. **`RECORDED` in `m40_memclk_script_tests.rs` is mislabeled.** Its doc comment (`m40_memclk_script_tests.rs:9-11`) says *"The first step to 3004 MHz"*. All 102 entries match `mclk_down.log:8-110` (and `mclk_trace.log:1-109`) exactly, with zero differences: it is **step 1 of switching from 3,003,984 kHz down to 405,000 kHz** (`mode 1 from 2`, transition `xits` step carrying `ramcfg_11_02_04`, `ramcfg_11_02_03`, `timing_20_30_07` from 3004 MHz while programming 405 MHz PLL and timing table entry 4).
2. **`TimingInputs::type_2` must be `true` on this M40.** `meminfo[7]` (`m40_vbios.bin @0x4b4a`, `d0 = 0x12501773`) gives `r[0xd] = 2`. With `type_2 = false`, `vbios_memclk::fill_timing` reads `timing[5]` byte `0x2e` bits 5:4 (`1`), yielding `MR1 = 0x100014` for 3004 MHz. With `type_2 = true`, it reads bits 7:6 (`2`), yielding `MR1 = 0x100024` — exact match with `mclk_run.log:88` and `mclk_hold.log:110`. (At 405 MHz, `timing[4]` byte `0x2e` is `0xf0`, where both bit fields are `3`, masking the bug.)
3. **`0x10f348` (MR7) bit 8 (`0x100`) differs between `memclk_switch::adjust_348` and `mclk.py`.** `memclk_switch::update_fb_register(0x348)` calls `adjust_348` (stock `_nv045737rm`), which clears bits 9:8 and sets `0x100` only when `target[0x7b] & 8 == 0` (`s[8] & 0x80 == 0`). Both M40 strap-7 entries have `s[8] & 0x80 != 0` (`0xa4` at `@0x70a8`, `0xd8` at `@0x717e`), so `adjust_348` outputs `0x700088` (405 MHz) and `0x700000` (3004 MHz). `mclk.py:294-295` skips bits 9:8 when `vr` (`ramcfg_11_02_04`) is 0, preserving bit 8 from the prior register state (`0x700188` in `mclk_down.log:89` / `RECORDED:93`; `0x700100` in `mclk_run.log:191`). Unproven which value stock 580 writes on M40 without a live stock BAR0 readback.
4. **Stock `mclk_pll::search_two_stage` and nouveau `mclk.py` split fractional SDM onto different PLLs.** At 3004 MHz, stock `_nv019852rm` keeps REFPLL integer (`M1=1, N1=39, P1=7`, 150.428 MHz) and puts SDM on MPLL (`N2=19, sdm=0xf08` -> 3,004,006 kHz), whereas `mclk.py` puts SDM on REFPLL (`M1=1, N1=41, P1=6, fN1=0x071c`, 187.749 MHz) and keeps MPLL integer (`N2=16` -> 3,003,984 kHz).
5. **No bugs were found in `vbios_memclk.rs`, `pll_limits.rs`, `mclk_pll.rs`, or `memclk_switch.rs` themselves.** No production code was changed; only tests and this document were added.

## 1. VBIOS tables and headers

| Item | VBIOS offset | Rust result (`vbios_memclk` / `pll_limits`) | `mclk.py` / log result | Status |
|---|---|---|---|---|
| BIT header | `@0x1e0` | `locate(image, 0)` = `0x1e0` (`ver=0x100`, 19 tokens) | `d.find(b"\xff\xb8BIT")` = `0x1e0` | Match |
| `BIT 'P'` v2 memclk ptr | `@0x2ed` (`P+4`) | `0x6fc0` | `b32(P+4)` = `0x6fc0` | Match |
| `BIT 'P'` v2 timing ptr | `@0x2f1` (`P+8`) | `0x7204` (read via `perf_tok.data_ptr + 8`) | `b32(P+8)` = `0x7204` | Match |
| `BIT 'C'` v1 PLL info ptr | `@0x2a7` (`C+8`) | `0x4d19` | `b16(C+8)` = `0x4d19` | Match |
| `BIT 'M'` v2 xlat ptr / max | `@0x2d4` | `strap_data_count=8`, `xlat=0x4a56`, `meminfo=0x4b0c` | `xlat=0x4a56` (`xlat[7]=7`) | Match |
| `meminfo[7]` (`hw_strap=7`) | `@0x4b4a` | `map_strap(hw=7, arg=0)` -> `strap=7, largest=8, mem_type=8` (GDDR5), `r[0xd]=2` (`type_2=true`) | `mclk_run.log:1` `ramcfg strap 7 -> index 7` | Match (`r[0xd]=2` only used by Rust) |
| `memclk` header | `@0x6fc0` | `ver=0x11 hsz=0x15 bsz=0x13 ssz=0xb scnt=8 ecnt=5 h[11]=0x6fb4 h[12]=3` | `mclk.py:65` asserts `ver==0x11` | Match (`h[11]` selector table only read by Rust) |
| `memclk[1]` (405 MHz) | base `@0x7040`, strap 7 `@0x70a0` | `used[0]`: `max_khz=540_000`, timing idx `4`, `w1=0x0e610f26`, `w2=0x09dd1804`, `w15=0xc858` | `CFG[1]`: `0..540` MHz, timing `4` | Match (`w15` only in Rust) |
| `memclk[2]` (unused strap 7) | base `@0x70ab`, strap 7 `@0x710b` | `used[1]`: `max_khz=1_200_000`, timing idx `0xff` (no timing; straps 2,3 used) | `CFG[2]`: `541..1200` MHz, timing `0xff` (still feeds `DIFF` in `mclk.py:137-139`) | Match (note `used[1]` has no timing on strap 7) |
| `memclk[3]` (3004 MHz) | base `@0x7116`, strap 7 `@0x7176` | `used[2]`: `max_khz=4_100_000`, timing idx `5`, `w1=0x02400f26`, `w2=0x08df200b`, `w15=0xca84` | `CFG[3]`: `1300..4100` MHz, timing `5` | Match (`w15` only in Rust) |
| `timing` header | `@0x7204` | `ver=0x20 hsz=6 bsz=0x33 ssz=0xc scnt=0 ecnt=18` | `mclk.py:68-69` asserts `ver==0x20` | Match |
| `PLL info` header | `@0x4d19` | `ver=0x40 hdr=5 esz=16 cnt=13 rsz=16` (`PllLimits::gm200_from_vbios` returns `OK`) | `mclk.py:153-162` | Match |
| `MPLL` (id `0x04`, dom `1`) | entry `@0x4d5e`, rec `@0x4e0e` | VCO `[2000,4000]` MHz, PFD `[150,250]`, M `[1,255]`, N `[8,255]`, P `[1,63]`, `0x12=200`, `0x13=250` MHz | `mclk_run.log:2` VCO `[2000000,4000000]`, `refclk=250000` | Match (PFD/M/N/P/`0x12` only in Rust) |
| `REFPLL` (id `0x0c`, dom `0xe`) | entry `@0x4d6e`, rec `@0x4e1e` | VCO `[600,1200]` MHz, PFD `[25,75]`, M `[1,255]`, N `[8,255]`, P `[1,63]`, `0x12=27`, `0x13=27` MHz | `mclk_run.log:2` VCO `[600000,1200000]`, `refclk=27000` | Match (PFD/M/N/P/`0x12` only in Rust) |
| `DCB` / `GPIO 0x2e` | DCB `@0x50c6`, GPIO `@0x4a9e` | Not parsed by `vbios_memclk`/`pll_limits`/`mclk_pll` | `info=0x00002e8a`, line `10`, log `(0,0)` (`mclk_run.log:2`) | Recording / `mclk.py` only |
| `BIT 'P'` `+0x38` (`0x6ebc`) | `@0x6ebc` | `header=[0x10, 0x18, 0x05, 0x02]` (entry size 5; `parse_fb_configs` only reads 1- or 2-byte entries, so `configs=0, flag_2e7=false` was used) | Unused by `mclk.py` (uses `PARTS=6`, `PMASK=0` from `0x22438`/`0x21d38`) | Unproven (exact offset of stock `vbios+0x3e0` not verified here) |
| `M0205` / `M0209` training tables | `@0x8eb9` / `@0x8f00` | Not parsed by `vbios_memclk` | `mclk.py:681-730` (`--train-init`, 1504 ops) | Recording / `mclk.py` only |

`vbios_memclk::build_entries` on strap 7 yields `count=3`, `features=0x0d7effd23383f805`, `flags=1`, `timing_filled=true`, `header_word8=0`. Note `memclk[0]` and `memclk[4]` have `max_khz = 0` and are skipped.

## 2. PLL calculation (`pll_limits.rs` + `mclk_pll.rs`) vs recordings

Source clock for `search_two_stage`: 27,000 kHz crystal (`mclk.py:24`; `gm107_clock.rs:113`).

| Target (kHz) | `mclk_pll::search_two_stage` (stock `_nv019852rm`) | `mclk.py` / recordings | Notes & status |
|---|---|---|---|
| `405_000` | `Err(NvStatus(0x0d))` for all `flags` in `{0,4}`, `clk_7d5` in `{false,true}` | `mode 1`: `REFPLL M=1 N=29 P=2 fN=0x1000` (`405_000` kHz exact, `mclk_down.log:5`, `mclk.py:905-907`). Confirmed by `mclk_pll::config_khz` = `Ok(405_000)`. | Expected: 405 MHz < REFPLL `vco_max` (1200 MHz), so stock uses single-PLL path (not ported). |
| `1_502_000` (half of 3004) | `clk_7d5=false`: `Err(0x0d)`. `clk_7d5=true, flags=0`: `Ok(1_504_280)` (`REFPLL 1/39/7`, `MPLL 1/20/2`). `clk_7d5=true, flags=4`: `Ok(1_502_003)` (`REFPLL 1/39/7`, `MPLL 1/19/2 sdm=0xf08`). | Not run directly (`mclk.py` passes `3_004_000`). | Matches `reports/m40-mclk-search.txt:6-14` (`pll_limits_tests.rs:336`). |
| `3_004_000` | Both `clk_7d5=false` and `true`: `flags=0` -> `Ok(3_008_560)` (`REFPLL 1/39/7` = 150,428 kHz, `MPLL 1/20/1`). `flags=4` -> `Ok(3_004_006)` (`REFPLL 1/39/7`, `MPLL 1/19/1 sdm=0xf08`). | `mode 2`: `REFPLL M=1 N=41 P=6 fN=0x071c` (187,749 kHz), `MPLL M=1 N=16 P=1` (`3_003_984` kHz, `mclk_run.log:76,213`). Confirmed by `mclk_pll::config_khz` = `Ok(3_003_984)`. | **Difference:** stock puts SDM on MPLL (outer) and keeps REFPLL integer; `mclk.py` puts SDM on REFPLL and keeps MPLL integer. |

**Unproven:** whether stock 580 passes `1_502_000` (`P2=2`, as `pll_limits_tests.rs:331` assumed) or `3_004_000` (`P2=1`) into `_nv019852rm` on the M40. Two clues point to `3_004_000`: (a) VBIOS `memclk[3]` range is `1300..4100` MHz (`@0x7116`), and (b) GM107 GTX 750 Ti stock trace uses `P2=1` (`0x132004 = 0x0001_1901` -> `2_700_000` kHz, `gm107_clock.rs:248`). Confirming for M40 requires stock 580 caller disassembly (`a-script-builder`) or a live stock BAR0 readback of `0x132004`/`0x132024`/`0x132030`/`0x132034`.

## 3. Register-by-register comparison

Columns cover all **96 unique registers** across the 6 recorded steps:

- `D1` = `mclk_down.log:7-118` (and `RECORDED` in `m40_memclk_script_tests.rs:12-115` for lines 8-110): step 1 from 3004 -> 405 MHz (`xits`)
- `D2` = `mclk_down.log:129-209`: step 2 to 405 MHz
- `R4` = `mclk_run.log:7-71`: 405 MHz (mode 1 -> 1)
- `R3` = `mclk_run.log:78-210`: 3004 MHz (mode 1 -> 2, `--p0fix`)
- `H4` = `mclk_hold.log:7-87`: 405 MHz with training + GPIO
- `H3` = `mclk_hold.log:100-250`: 3004 MHz with training + `--p0fix`

### 3A. Matches (VBIOS / Rust fields match recorded values)

| Register | 405 MHz (`D1`/`D2`/`R4`/`H4`) | 3004 MHz (`R3`/`H3`) | Rust field / helper | Source |
|---|---|---|---|---|
| `0x10f468` | mask `0x1ff1ff` -> `0x00001005` | mask `0x1ff1ff` -> `0x00050050` | `e[0xb0..0xb2]` (`0x005`/`0x050`) \| `e[0xb2..0xb4]<<12` (`0x001`/`0x050`) | `m40_vbios.bin @0x7049,@0x711f`; `RECORDED:13`; `mclk_run.log:204` |
| `0x10f420` | mask `0x1` -> `0` | mask `0x1` -> `1` | `e.w2` bit 0 (`0`/`1`) | `m40_vbios.bin @0x7049,@0x711f`; `RECORDED:14`; `mclk_run.log:205` |
| `0x10f430` | mask `0x1` -> `0` | mask `0x1` -> `1` | `e.w2` bit 1 (`0`/`1`) | `m40_vbios.bin @0x7049,@0x711f`; `RECORDED:15`; `mclk_run.log:206` |
| `0x10f400` | mask `0x1f` -> `0x7` | mask `0x1f` -> `0xf` | `e[0xb4]` (`0x07`/`0x0f`) | `m40_vbios.bin @0x7049,@0x711f`; `RECORDED:16`; `mclk_run.log:207` |
| `0x10f410` | mask `0x200` -> `0x200` | mask `0x200` -> `0` | `e.w2` bit 2 (`1`/`0`) `<< 9` | `m40_vbios.bin @0x7049,@0x711f`; `RECORDED:17`; `mclk_run.log:208` |
| `0x10f440` | mask `0xffff00` -> `0x00444f00` | mask `0xffff00` -> `0x00f2ff00` | `e[0xb5..0xb6]` (`0x44`/`0xf2`) `<<16` \| `e[0xb9..0xba]` (`0x4f`/`0xff`) `<<8` | `m40_vbios.bin @0x704d..0x704f,@0x7123..0x7125`; `RECORDED:18`; `mclk_run.log:209` |
| `0x10f444` | mask `0xff20` -> `0x0` | mask `0xff20` -> `0x20` | `e[0xb7..0xb8]` (`0`/`0`) `<<8` \| `e.w2` bit 4 `<<7` \| `e.w2` bit 3 `<<5` (`0`/`0x20`) | `m40_vbios.bin @0x704e,@0x7124`; `RECORDED:19`; `mclk_run.log:210` |
| `0x10f248` | `0x041444a6` (`D1`) | `0x931e44a2` (`R3`,`H3`) | `target +0xfc` (`t[10]`) | `m40_vbios.bin @0x72fe,@0x7331`; `RECORDED:69`; `mclk_run.log:137` |
| `0x10f24c` | `0x04050c65` (`D1`) | `0x13050c65` (`R3`,`H3`) | top byte `max(t[10][30:24], target+0x118)` = `0x04`/`0x13`; low 24 bits preserved (`0x050c65`) | `m40_vbios.bin @0x7302,@0x7335`; `RECORDED:81`; `mclk_run.log:175`; `mclk.py:545-548` |
| `0x10f250` | `0xa3` (`D1`) | `0xc3` (`R3`,`H3`) | bits 9:4 = `target+0x114` (`0x0a`/`0x0c` `<< 4`); low nibble `0x3` preserved | `m40_vbios.bin @0x7302,@0x7335`; `RECORDED:80`; `mclk_run.log:174`; `mclk.py:544` |
| `0x10f290` | `0x040e170a` (`D1`) | `0x175ea744` (`R3`,`H3`) | `target +0xd4` (`t[0]`) | `m40_vbios.bin @0x72d6,@0x7309`; `RECORDED:70`; `mclk_run.log:138` |
| `0x10f294` | `0x24210289` (`D1`) | `0x25064295` (`R3`,`H3`) | `target +0xd8` (`t[1]`) | `m40_vbios.bin @0x72da,@0x730d`; `RECORDED:71`; `mclk_run.log:139` |
| `0x10f298` | `0x88050411` (`D1`) | `0x88150800` (`R3`,`H3`) | `target +0xdc` (`t[2]`) | `m40_vbios.bin @0x72de,@0x7311`; `RECORDED:72`; `mclk_run.log:140` |
| `0x10f29c` | `0x220018ac` (`D1`) | `0x220035ee` (`R3`,`H3`) | `target +0xe0` (`t[3]`) | `m40_vbios.bin @0x72e2,@0x7315`; `RECORDED:73`; `mclk_run.log:141` |
| `0x10f2a0` | `0x43618032` (`D1`) | `0x43630032` (`R3`,`H3`) | `target +0xe4` (`t[4]`) | `m40_vbios.bin @0x72e6,@0x7319`; `RECORDED:74`; `mclk_run.log:142` |
| `0x10f2a4` | `0xa6b27092` (`D1`) | `0xa6b270e2` (`R3`,`H3`) | `target +0xe8` (`t[5]`) | `m40_vbios.bin @0x72ea,@0x731d`; `RECORDED:75`; `mclk_run.log:143` |
| `0x10f2a8` | `0x0100860f` (`D1`) | `0x0200860f` (`R3`,`H3`) | `target +0xec` (`t[6]`) | `m40_vbios.bin @0x72ee,@0x7321`; `RECORDED:76`; `mclk_run.log:144` |
| `0x10f2cc` | `0x0a033900` (`D1`) | `0x120f3900` (`R3`,`H3`) | `target +0xf4` (`t[8]`) | `m40_vbios.bin @0x72f6,@0x7329`; `RECORDED:77`; `mclk_run.log:145` |
| `0x10fec4` | `0x00140a05` (`D1`) | `0x00180c06` (`R3`,`H3`) | `target +0x120..0x13c` (`w31=0x3555`/`0x3666`, split at bit 3 in Rust vs 4-bit fields in `mclk.py`) | `m40_vbios.bin @0x7307,@0x733a`; `RECORDED:82`; `mclk_run.log:176`; `vbios_memclk.rs:414-423` |
| `0x10f300` (MR0) | `0x125` | `0x105` | `target +0x34` (WL=5, CL=9/21, WR=5/21) | `vbios_memclk.rs:1406-1422`; `RECORDED:89`; `mclk_run.log:186` |
| `0x10f330` (MR1) | `0x100030` (`D1`) | `0x100024` (`R3`,`H3`) | `target +0x4c` (**requires `type_2 = true`** from `meminfo[7]` `r[0xd]=2`; `0x100014` if `false`) | `vbios_memclk.rs:399-404,1491-1534`; `RECORDED:88`; `mclk_run.log:88` |
| `0x10f354` (MR8) | `0x00800000` (`D1`) | `0x00800003` (`R3`,`H3`) | `memclk_switch::update_fb_register(0x354)` (CL>20, WR>19) | `memclk_switch.rs:129-140`; `RECORDED:90`; `mclk_run.log:187` |
| `0x10f698`, `0x10f69c` | `0` then `0x0b0b0b0b` | `0` only | `memclk_switch::write_byte_lanes(target+0x90)` (`0x0b`/`0x00`; 3004 skips 2nd write due to `ramcfg_11_07_08=1`) | `m40_vbios.bin @0x70a4,@0x717a`; `memclk_switch.rs:92-97`; `RECORDED:33-34,63-64`; `mclk_run.log:100-101` |
| `0x10f6b8`, `0x10f6bc` | `0x01010101` | `0x01010101` | `target +0xb8` (`e[0x5c]=1`) broadcast (note `write_byte_lanes` targets `0x698`/`0x69c`, not `0x6b8`/`0x6bc`) | `m40_vbios.bin @0x70a9,@0x717f`; `RECORDED:61-62`; `mclk_run.log:132-133` |
| `0x10f870` | `0x33333333` | `0x00000000` | `target +0xa0` (`e[0x3f]=3`/`0`) nibble broadcast | `m40_vbios.bin @0x70a3,@0x7179`; `RECORDED:79`; `mclk_run.log:173` |
| `0x1373ec` | `0x00010000` | `0x00030000` | bits 17:16 = `target +0xa4` (`e[0x48]=1`/`3`) | `m40_vbios.bin @0x70a3,@0x7179`; `RECORDED:56`; `mclk_run.log:125` |
| `0x10f60c` | `0xfd002050` (`D1`) | `0xfd0020d0` (`R3`,`H3`) | bit 7 = `mode==2 && target.w78[17]` (`0`/`1`); other bits preserved | `m40_vbios.bin @0x70a8,@0x717e`; `RECORDED:66`; `mclk_run.log:134` |
| `0x10f610`, `0x10f614` | `0x50055e77` (`D2`), `0x60055e77` (`H4` xits) | unchanged in `R3`/`H3` | bits 30:28 = `target +0x16c` (`5`/`6`); other bits preserved | `m40_vbios.bin @0x7306,@0x7339`; `mclk_down.log:169-170`; `mclk_hold.log:48-49` |
| `0x100778` | `0x80000555` (`D2`), `0x80000655` (`H4` xits) | unchanged in `R3`/`H3` | bits 10:8 = `target +0x16c` (`5`/`6`); other bits preserved | `m40_vbios.bin @0x7306,@0x7339`; `mclk_down.log:172`; `mclk_hold.log:51` |
| `0x10f200` (bits 11, 12, 24) | bit 11=`1` (`0x3cf9800`), bit 12=`1`, bit 24=`1` (`D1`) | bit 11=`0`, bit 12=`1`, bit 24=`0` (`0x2cf1000` before `--p0fix`) | `w74[21]` (`1`/`0`), `w74[8]` (`1`/`1`), `w78[24]` (`1`/`0`) | `RECORDED:78,114`; `mclk_run.log:172` (see 3D for bits 31, 15, 23, 29:27) |
| `0x10f830` (bits 14:12) | `0x1000` (`0x00271011`, `D1`) | `0x2000` (`0x0067a010`, `R3`,`H3`) | `e[0xad]` (bit 14), `e[0xae]` (bits 13:12: `1`/`2`) | `m40_vbios.bin @0x70a8,@0x717e`; `RECORDED:68`; `mclk_run.log:136` (see 3D for other bits) |
| `0x10f808` (bits 29,28,25,23,21) | `0x7aa00050` (`D1`) | `0x7aa80050` (`R3`,`H3`) | `w74[5]=1` -> `0x20200000`, `w78[18]=1` -> `0x12800000` (all five bits set) | `mclk.py:511-526`; `RECORDED:36`; `mclk_run.log:129` (bit 19 = mode 2) |

### 3B. Differences (both sides have a value, and they disagree)

| Register / Item | Rust / stock-derived value | Recorded / `mclk.py` value | Why they differ | Source |
|---|---|---|---|---|
| `0x10f348` (MR7) | `0x00700088` (405), `0x00700000` (3004) | `0x00700188` (`D1`), `0x00700100` (`R3`,`H3`) | `memclk_switch::adjust_348` clears bits 9:8 when `target[0x7b]&8 != 0` (`s[8]&0x80!=0` on M40); `mclk.py:294-295` skips bits 9:8 when `vr==0`, keeping prior bit 8 (`0x100`). Bits 3 (`lf`) and 7 (`vh`) match. | `memclk_switch.rs:101-107,141-170`; `m40_vbios.bin @0x70a8,@0x717e`; `RECORDED:93`; `mclk_run.log:191` |
| `0x132004` (MPLL coeff, 3004) | `0x00001301` (`flags=0`: `0x1401`; `flags=4`: `N2=19, M2=1, P2=1` + SDM `0xf08`; `1_502_000` would set bit 28 `P2=2`) | `0x00001001` (`N2=16, M2=1, P2=1`, integer) | Stock puts SDM on MPLL (if `flags=4`); `mclk.py` keeps MPLL integer and puts SDM on REFPLL. | `mclk_pll.rs:178-480`; `mclk_run.log:120` |
| `0x132024` (REFPLL coeff, 3004) | `0x00072701` (`M1=1, N1=39, P1=7`, integer) | `0x00062901` (`M1=1, N1=41, P1=6`) | Same SDM split as `0x132004`. (At 405 MHz, `search_two_stage` returns `Err(0x0d)`; `mclk_down.log:48` writes `0x00021d01`.) | `mclk_pll.rs:178-480`; `mclk_run.log:113`; `RECORDED:48` |
| `0x132030`, `0x132034` (REFPLL SDM, 3004) | `sdm=0` (integer REFPLL) | `0x071c0003`, `0x0b34071c` (`fN1=0x071c`) | Same SDM split. Low/high halves (`0x0003`/`0x0b34`) preserved by `mclk.py:317-318`. At 405 MHz: `0x10000003`, `0x0b341000` (`fN1=0x1000`). | `mclk_run.log:111-112`; `RECORDED:46-47` |
| `0x10f330` (MR1, 3004) when `type_2=false` | `0x00100014` (`type_2=false`), `0x00100024` (`type_2=true`) | `0x00100024` | Caller-supplied flag: `meminfo[7]` has `r[0xd]=2`, so `type_2` must be `true`. | `vbios_memclk.rs:267-269,399-404`; `m40_vbios.bin @0x4b4a`; `mclk_run.log:88` |
| `RECORDED` label | Comment calls it *"first step to 3004 MHz"* | Step 1 of **3004 -> 405 MHz** (`mode 1 from 2`) | Doc-comment error in `m40_memclk_script_tests.rs:9-11`; 102/102 entries equal `mclk_down.log:8-110`. | `m40_memclk_script_tests.rs:9-11`; `mclk_down.log:5,8-110` |

### 3C. Values only in the VBIOS / Rust code (absent from the recordings)

| Item | Value | Why absent from recordings | Source |
|---|---|---|---|
| `0x10f2ac` (`t[7]`) | `0x0034bc00` (both 405 and 3004) | Written via `fuc.mask` (`mclk.py:480-482`); suppressed because hardware already held `0x34bc00`. | `m40_vbios.bin @0x72f2,@0x7325` |
| `0x10f2e8` (`t[9]`) | `0x00000006` (both 405 and 3004) | Same: suppressed by `fuc.mask`. | `m40_vbios.bin @0x72fa,@0x732d` |
| `0x10f224` bits 20:16 (`timing_20_30_f8`) | `2` (405: `0x15>>3`, 3004: `0x16>>3`) | Same: suppressed by `fuc.mask` (`mclk.py:549`). | `m40_vbios.bin @0x7306,@0x7339` |
| `0x10fec8` bits 5, 2:0 (`w31[15],[14:12]`) | `3` (both `0x3555` and `0x3666`) | Same: suppressed by `fuc.mask` (`mclk.py:552`). | `m40_vbios.bin @0x7307,@0x733a` |
| `0x100770`, `0x10f82c` bit 20, `0x10f670`, `0x132040` | `0` (unchanged for M40 strap 7) | `mclk.py` lines 402, 422, 437, 469, 536 either skipped or matched current register value. | `mclk.py:402-539`; `m40_vbios.bin` |
| `memclk` selector table (`h[11]=0x6fb4`) | `[0xc858, 0xc96e, 0xca84]` -> `w15` | `mclk.py` does not parse `h[11]` (it reads `rammap_11_11_0c` directly for `0x10f65c`). | `m40_vbios.bin @0x6fb4`; `vbios_memclk.rs:730` |
| `memclk[2]` (`used[1]`) | `541..1200` MHz, timing `0xff` | No valid timing on strap 7; only contributes to `mclk.py`'s `DIFF` map. | `m40_vbios.bin @0x70ab,@0x710b` |
| PLL PFD / M / N / P / `w2` (`0x12`) limits | MPLL PFD `[150,250]`, `0x12=200`; REFPLL PFD `[25,75]`, `0x12=27` | `mclk.py:153-162` reads only `vco_min`, `vco_max`, `refclk`. (`mclk.py`'s `ref=187.749` MHz happens to lie inside `[150,250]`.) | `m40_vbios.bin @0x4e0e,@0x4e1e`; `pll_limits.rs:249-277` |
| `target +0x3c..+0x48` (transition MR1s) | `0x100024` when going 3004 -> 405 (`+0x4c=0x100030`) | `mclk.py` only emits final `MR1` (`+0x4c`). | `vbios_memclk.rs:1388-1534` |
| `target +0x50..+0x5c` (MR2 template) | `0x20001b` (from `0x10f334=0x1b`) | `mclk.py` never writes `0x10f334` (`MR2 = 0x1b` unchanged in `mclk_run.log:6,77`). | `vbios_memclk.rs:1386,1391-1394` |

### 3D. Values only in `mclk.py` / recordings (not produced by `vbios_memclk`, `pll_limits`, `mclk_pll`, or `memclk_switch`)

| Register(s) | Recorded value(s) | Steps | Origin / comment |
|---|---|---|---|
| `0x00d604`, `0x00d638` | `0x1`, `0x2000` (20 us delay) | `H4` (also `mclk_run1.log`, `mclk_nt.log`, `mclk_sk.log`) | DCB GPIO func `0x2e` line 10 (`m40_vbios.bin @0x4a9e`, `mclk.py:363-368`) |
| `0x10f090` | `0x61`, `0xc000007f`, `0x4000007e` | All | Nouveau `ramgk104.c` fixed sequence (`mclk.py:378-379,553`) |
| `0x10f200` (bits 31, 15, 23, 29:27) | `0x80000000` pulses; `0x8000`/`0x800000` mode; `0x38000000` (`--p0fix` in `R3`/`H3`) | All (`0x38000000`: `R3`,`H3`) | Nouveau `ramgk104.c` (`mclk.py:375-377,405,432`) + `--p0fix` (`mclk.py:615-616`) |
| `0x10f210`, `0x10f310`, `0x10f314`, `0x10f318` | `0`/`0x80000000`; `1` pulses | All | Nouveau self-refresh / precharge constants (`mclk.py:371-376,555-557,578`) |
| `0x10f294` pulse | `0x24064295` -> `0x25064295` | `R3`, `H3` | Nouveau `ramcfg_11_08_10 && mode==2` (`mclk.py:558-562`; `H3` trains in between) |
| `0x10f288`, `0x10f2c4`, `0x10f2c8`, `0x10f2e0`, `0x10f2ec` | `0x1b25`, `0x53991a17`, `0x1f080602`, `0x00170d29`, `0x172c` | `R3`, `H3` | `mclk.py:20-21` `P0_EXTRA` (`--p0fix`; comment cites 580 P0; not in VBIOS timing v0x20) |
| `0x10f67c`, `0x10f6a8`, `0x10f6ac`, `0x10f6b0`, `0x10f6b4` | `0x7f7f0000`, `0x03030303`, `0x03030303`, `0`, `0` | `R3`, `H3` | `mclk.py:21-22` `P0_EXTRA` (`--p0fix`; comment cites 580 P0) |
| `0x10f6c0`, `0x10f6c8`, `0x10f6d0`, `0x10f6d8`, `0x10f6e0`, `0x10f6e8`, `0x10f6f0`, `0x10f6f8` | `0x66666666` (8 even pad regs) | `R3`, `H3` | `mclk.py:22` `P0_EXTRA` (`--p0fix`; comment cites 580 P0) |
| `0x10f6c4`, `0x10f6cc`, `0x10f6d4`, `0x10f6dc`, `0x10f6e4`, `0x10f6ec`, `0x10f6f4`, `0x10f6fc` | `0x00000666` (8 odd pad regs) | `R3`, `H3` | `mclk.py:22` `P0_EXTRA` (`--p0fix`; comment cites 580 P0) |
| `0x10f338` (MR3), `0x10f340` (MR5), `0x10f344` (MR6) | 405: `0x300120`, `0x500004` (`0x500000` first in `R4`/`D2`); 3004: `0x300100`, `0x500000`, `0x600dd8` | `D1`,`R3`,`H3` (MR5: all) | Nouveau `gddr5_calc` (`mclk.py:287-293,563-570,604`); not in `vbios_memclk::target_mode_registers` (MR5/MR6 inputs are in VBIOS `@0x70a6/@0x717c`, `@0x70a7/@0x717d`) |
| `0x10f65c` | `0x0` (405), `0x22` (3004) | All | `0x11 * rammap_11_11_0c` (`mclk.py:439`; raw 2-bit field `e[6]>>2 & 3` not retained in `vbios_memclk` target) |
| `0x10f694` | `0x0b0c0b0c` (lanes 3,1 = `0x0b`, lanes 2,0 preserved = `0x0c`) | `D1`,`D2`,`R4`,`H4` | `mclk.py:448-450` (`mode != 2`) |
| `0x10f800` | `0x0` then `0x4` (bits 5:4 = `0` both) | `R3`, `H3` | `mclk.py:406,426,434,603` (`mode == 2` toggles bit 2) |
| `0x10f824` | 405: `0x0067ffe4` -> `0x0060ffe7`; 3004: `0x806fff84` -> `0xf768ff84` | All | `mclk.py:383-401,453-464`; input bits exist in `vbios_memclk` (`w74`/`w78`/`+0xa4`/`+0xa8`) |
| `0x10f830` (bits other than 14:12) | 405: `0x1672010`, `0x672010`, `0x272011`, `0x271011`, `0x1271011`, `0x271011`; 3004: `0x679010`, `0x67a010` | `D1`,`D2`,`R3`,`H3` | `mclk.py:407-408,428,607-609` (note `mclk.py:16-17` bisected bit 24 pulse as stalling FB clients on GM200) |
| `0x10f910`, `0x10f914` (values) | `0x240c0000`, `0x000c0000`, `0x080c0000`, `0x010c0000`, `0xa4010000`, `0xa40e0000`, `0x880a0000`, `0x250c0000` | `D1`,`D2`,`R3`,`H4`,`H3` | `mclk.py:232-236,370,560,600,611`; `memclk_switch::write_dram_config` picks which regs to write (`0x910`+`0x914` vs `0x914`), not the values |
| `0x10f978` | 405: `0x88fa3e0f`; 3004: `0x88fe1e4f` | All | `mclk.py:581-589` (uses `s[7]` bits 3:2 in `target +0xb0`) |
| `0x110974`, `0x111974`, `0x112974`, `0x113974`, `0x114974`, `0x115974` | wait `& 0xf == 0` (500 us); all timed out at `0xa` in `mclk_down.log` and `mclk_hold.log` | `D1`,`D2`,`H4`,`H3` | Nouveau link-training completion wait (`mclk.py:238-240`); 6 partitions (`PARTS=6, PMASK=0`) |
| `0x132000`, `0x132020`, `0x132028`, `0x137320`, `0x137390`, `0x1373f0`, `0x1373f4` | See `mclk_down.log:36-54`, `mclk_run.log:104-128` | `D1`,`R3`,`H3` (`0x1373f4`: all) | Nouveau `r1373f4_init`/`_fini` (`mclk.py:301-348`); stock `_nv020853rm`/`_nv020830rm` not ported |

All 96 unique registers from `D1`/`D2`/`R4`/`R3`/`H4`/`H3` are accounted for above (35 in 3A, 6 in 3B, and 59 in 3D; `0x10f330` appears in both 3A and 3B for `type_2=true` vs `false`, and `0x10f200`, `0x10f294`, and `0x10f830` appear in both 3A and 3D because individual bitfields or pulses differ in origin; `35 + 6 + 59 - 4 = 96`).

## 4. Tests added

- `vbios_memclk::tests::tesla_m40_vbios_memclk_crosscheck` (`#[ignore]`, reads `NV_RS_GM200_VBIOS`): runs `vbios_memclk`, `pll_limits`, `mclk_pll`, and `memclk_switch` directly on the real `m40_vbios.bin` and asserts every value in sections 1–3.
- `vbios_memclk::tests::tesla_m40_extracted_entries_match_recorded_registers` (runs in `agent_check.sh` without the VBIOS file): minimal synthetic tables with extracted constants citing exact `m40_vbios.bin` offsets and `m40-recordings/` lines; fails if `type_2` handling, timing words, `MR0`, `MR1`, `MR8`, `MR7` (`adjust_348`), `write_byte_lanes`, or `prog_0` packed fields regress.
- `pll_limits::tests::tesla_m40_limits_at_3004_mhz_and_recorded_pll_outputs` (runs in `agent_check.sh` without the VBIOS file): pins `search_two_stage` at `3_004_000` kHz (`clk_7d5` both `false` and `true`) and `405_000` kHz, plus `config_khz` against `mclk_down.log:5` (`405_000` kHz) and `mclk_run.log:76,213` (`3_003_984` kHz).

## 5. Open items (need owner / stock 580 evidence)

- Confirm on real hardware under stock 580 (read-only BAR0 snapshot, needs owner OK):
  1. `0x132004`, `0x132024`, `0x132030`, `0x132034`, `0x1373f4` at P0 (3004 MHz) — settles `1_502_000` (`P2=2`) vs `3_004_000` (`P2=1`) and whether stock uses SDM on MPLL.
  2. `0x10f348` (MR7) at P8 (405 MHz) and P0 (3004 MHz) — settles bit 8 (`0x100`): `adjust_348` clears it to `0`, whereas `mclk.py` left it at `1`.
  3. All 26 `P0_EXTRA` registers (`mclk.py:20-22`) and `0x10f200` bits 29:27 (`0x38000000`) — confirm against stock 580.
- Fix the misleading doc comment on `RECORDED` in `src/nvidia/src/gpu/m40_memclk_script_tests.rs:9-11` (left untouched here to avoid conflicting with sibling branches).
- Ensure any future caller of `vbios_memclk::build_entries` on Maxwell derives `TimingInputs::type_2` from `meminfo` slot byte `0xd == 2`, never hardcoding `false`.
