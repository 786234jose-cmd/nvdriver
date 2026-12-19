# GM200 Memory Clock Switch Script Builder (`_nv020816rm`, 580.196.07)

Source: local read-only disassembly of `/Users/jose/nvdriver-dev/inputs/nv-kernel.o_binary` (driver 580.196.07, ELF64 x86-64 relocatable, unstripped), cross-checked against 580.178.04 references already in `src/nvidia/src/gpu/`. No binary blobs are copied into this repository.

All register values below are **stock disassembly** unless explicitly marked otherwise (`recording` or `unproven`).

---

## 1. Key Findings & Warnings

1. **`op::GATE` (`0x20`) `imm0` polarity disagrees with existing repo code/comments.**
   - In 580.196.07, `_nv056272rm` (`0xa4b2c0`) passes its `esi` argument directly as `imm0` (`edx`) to `_nv056251rm` with `opcode = 0x20` and `imm1 = 0`.
     - `_nv056251rm` (`0xa496d0`) writes header `[0x20, 0x00, 0x01, 0x00]` (then bumps count via `_nv056252rm`), appends `imm0` (`r14d` = `edx`), then appends `imm1` (`r13d` = `ecx` = `0`).
   - `_nv056282rm` (`0xa4a550`, called at `_nv020816rm+0a7d`, **before** the FB/PLL writes) ends by calling `_nv056272rm(seq, 1)` -> **`GATE(1, 0)`**.
   - `_nv056280rm` (`0xa4ab90`, called at `_nv020816rm+1e7c`, **after** the FB/PLL writes) begins by calling `_nv056272rm(seq, 0)` -> **`GATE(0, 0)`**.
   - Contrast with current repo files:
     - `src/nvidia/src/gpu/pmu_seq_script.rs:45` and `:243-246`: documents `imm0 == 0` as gate/hold and `imm0 != 0` (`1`) as ungate/release, emitting `gate(false) -> GATE(0, 0)` first.
     - `src/nvidia/src/gpu/m40_memclk_script.rs:108-115` and `m40_memclk_script_tests.rs:128`: `Hold` emits `GATE(0, 0)`, `Release` emits `GATE(1, 0)`.
   - **Status:** Unverified against the PMU LS firmware image (not present in `inputs/`). Do **not** flip `pmu_seq_script.rs` / `m40_memclk_script.rs` until the PMU LS firmware handler for opcode `0x20` is re-checked directly (possible bug in either our firmware reading or 580.178.04 vs 580.196.07).

2. **GDDR5 link-training poll (`0x10f974` / `0x110974..0x115974`) is inside `fb+0x608` (`_nv044272rm`).**
   - Stock never hardcodes `0x10f974`; it passes offset `0x974` to `fb+0x6d0(mode=1, fbpa_bit, 0x974)` -> `(0x110 + bit) * 0x1000 + 0x974`.
   - For each active partition bit `0..15`, `_nv044272rm` polls `mask = 0xc` when `dram_mode == 1` or `mask = 0xf` otherwise, expecting `0`, with timeout `ecx = 0x1f4` (`500 us`, multiplied by `1000` in `_nv056269rm` -> `500_000 ns`). That matches `RECORDED[89..94]` in `m40_memclk_script_tests.rs`.

3. **`fb+0x650` (`_nv044277rm`) routes GDDR5 (`mem_type == 0x8` or `0x10`) to `fb+0x658` (`_nv044275rm`).**
   - `(mem_type - 8) & ~8 == 0` matches `0x8` (GDDR5) and `0x10`; `0xc` takes the inline body of `_nv044277rm`.

4. **Symbol numbers shifted between 580.178.04 and 580.196.07.**
   - In 580.196.07, `_nv020814rm` (`0xb3dd70`, size `0x1c`) is just a `0x56` (`NOT_SUPPORTED`) stub. The real GM200 MCLK switch builder is `_nv020816rm` (`0x22d390`, size `0x37cb`).

---

## 2. Symbol & HAL-Slot Map (GM200, `hal_idx = 0x1a`)

Resolved by emulating `_nv005864rm`, `_nv005865rm` (CLK HAL) and `_nv005935rm` (FB HAL) with `hal_idx = 0x1a` (`[rsi + 0x10] = 0x1a`). All 6 previously known FB slots in `src/nvidia/src/gpu/memclk_switch.rs` match with a `+6` shift.

### 2.1 CLK HAL (`_nv005864rm`, `_nv005865rm`)

| Slot | 580.196.07 | Address | Size | 580.178.04 / Role |
|---|---|---|---|---|
| `clk+0x1a8` | `_nv021024rm` | — | — | Helper (CLK) |
| `clk+0x230` | `_nv021172rm` | — | — | Called around `0x800`/`0x830` when `from == 2` |
| `clk+0x250` | `_nv020819rm` | `0x2317f0` | `0x1ccb` | `_nv020817rm` (alternate MCLK switch builder) |
| `clk+0x258` | `_nv020816rm` | `0x22d390` | `0x37cb` | `_nv020814rm` (**main GM200 MCLK switch builder**) |
| `clk+0x278` | `_nv020541rm` | — | — | Called before/after `fb+0x6d8` |
| `clk+0x298` | `_nv020672rm` | `0x225f90` | `0x313` | CPU PLL lock wait (domains `1`, `0xe`, `8..=0xd`, `0xf`) |
| `clk+0x2a0` | `_nv020832rm` | `0x226e10` | `0x3a0` | `_nv020830rm` (DRAMPLL `0x132000`, domain `1`) |
| `clk+0x2b0` | `_nv020521rm` | — | — | `_nv020519rm` (source freq kHz) |
| `clk+0x2e8` | `_nv020483rm` | — | — | Provides `edx` arg to `_nv056282rm` |
| `clk+0x2f8` | `_nv020855rm` | `0x226710` | `0x700` | `_nv020853rm` (REFPLL `0x132020`, domain `0xe`) |
| `clk+0x300` | `_nv021104rm` | `0x222760` | `0x40` | Clears `0x132028` bits `[19:18]` (script or MMIO) |
| `clk+0x390` | `_nv020437rm` | — | — | Domain/register helper |
| `clk+0x398` | `_nv020476rm` | — | — | Helper |
| `clk+0x3c0` | `_nv020081rm` | — | — | Helper |
| `clk+0x3f0` | `_nv021012rm` | — | — | Helper |
| `clk+0x410` | `_nv021118rm` | — | — | Helper |
| `clk+0x4e0` | `_nv020787rm` | — | — | Helper |
| `clk+0x590` | `_nv021120rm` | `0x2390e0` | `0x44` | Clamp/round helper (if `cfg+0x20 & 0x40`) |
| `clk+0x5f8` | `_nv020682rm` | `0x2262b0` | `0x1c0` | CPU poll for PLL bypass/unready (`& 0x10000`) |
| `clk+0x600` | `_nv020680rm` | `0x226470` | `0x10a` | Script poll for PLL bypass/unready (`0x137390` bit `0x1` or `0x10000`) |
| `clk+0x6e0` | `_nv020715rm` | `0x2362d0` | `0x14e` | Switch PLL bypass/enable helper |

### 2.2 FB HAL (`_nv005935rm`)

| Slot | 580.196.07 | Address | Size | 580.178.04 / Role |
|---|---|---|---|---|
| `fb+0x590` | `_nv045021rm` | `0x4baf20` | `0x78` | Returns `ceil(val * 1000 / mclk_khz)` (`12`/`40` fallback if `mclk_khz==0`) |
| `fb+0x5d8` | `_nv044299rm` | — | — | Target entry fill (`vbios_memclk::target_entry`) |
| `fb+0x5f0` | `_nv044292rm` | — | — | Target mode regs fill (`vbios_memclk::target_mode_registers`) |
| `fb+0x608` | `_nv044272rm` | `0x4efd90` | `0xca` | Poll unicast `0x974` (`mask=0xc` if `dram_mode==1`, else `0xf`) per active FBPA |
| `fb+0x618` | `_nv045654rm` | — | — | `_nv045648rm`: write `0x10f910` (unless `dram_mode==1`) and `0x10f914` |
| `fb+0x648` | `_nv045822rm` | `0x4f1560` | `0x1d1` | Update `0x65c` nibbles `[7:4]` (and `[3:0]` if `r9b != 0`) |
| `fb+0x650` | `_nv044277rm` | `0x4f74f0` | `0x940` | `mem_type == 0xc` body; for `0x8`/`0x10` tail-calls `fb+0x658` |
| `fb+0x658` | `_nv044275rm` | `0x4f2930` | `0x9fe` | GDDR5 post-timing reconfig (`0x830`, `0x348`, `0x910/914`, `0x974` poll, `0xc20..c74`, `0xb20..b7c`) |
| `fb+0x660` | `_nv044270rm` | `0x4f27a0` | `0x17a` | Optional `0x294`/`0x910/914`/`0x974` transition when `state+0x19a & 2` |
| `fb+0x668` | `_nv045829rm` | `0x4f3360` | `0x168` | Update `0x978` per `state+0x1d0` (`0`, `1`, or `2`) (`0x3f000000 >> 0x1a == 0xf`, bit 0 = 1) |
| `fb+0x678` | `_nv045797rm` | — | — | `_nv045791rm`: update FB register (`0x35c`, `0x348`, `0x354`) |
| `fb+0x680` | `_nv045783rm` | `0x4f80f0` | `0x1e5` | `mem_type == 0xc` writes `0x340/37c/344/380`, then calls `_nv045782rm` (`0x4f3780`, sz `0xa85`) |
| `fb+0x688` | `_nv045975rm` | `0x4f4210` | `0x8d` | Pack bits for `0xec4` |
| `fb+0x690` | `_nv045740rm` | `0x4f42a0` | `0xa8` | Update `0x200` (bits 12, 21, 24) if changed |
| `fb+0x698` | `_nv045806rm` | `0x4f4350` | `0x10ce` | Timing/FBIO/MR registers (`0x82c`, `0x830`, `0x224..0x2e8`, `0x604/614/610`, `0x808`, `0x870`, `0x100770/778`, `0x250/24c/224/ec4`, `0x100750/710` + 200 us poll) |
| `fb+0x6a0` | `_nv045586rm` | `0x48c100` | `0xd` | `(edx >> 24) & 0x3f` |
| `fb+0x6a8` | `_nv044704rm` | `0x4f5430` | `0xf8` | `0x200 |= 0x80000000`, `0x318 = 1`, `0x200 &= 0x7fffffff`, `DELAY_ALT(1 us)` |
| `fb+0x6d0` | `_nv045589rm` | `0x4f5ef0` | `0xe5` | `_nv045583rm`: addr map (`mode=0` -> `0x10f000+off`, `mode=1` -> `(0x110+i)*0x1000+off`, `mode=2` -> `(0x11d+i)*0x1000+off`) |
| `fb+0x6d8` | `_nv045944rm` | `0x4f5fe0` | `0x15e` | Modify `0x824` shadow (bits 0..1, 13, 14, 24..25, 26, 28..30) |
| `fb+0x6e0` | `_nv045941rm` | — | — | Helper called from `_nv045806rm` |
| `fb+0x6e8` | `_nv045838rm` | — | — | Helper called from `_nv020816rm+271c` |
| `fb+0x6f0` | `_nv045703rm` | `0x4f6300` | `0xaa` | RMW `0xec8` bits `[2:0]` and bit `5` if changed |
| `fb+0x6f8` | `_nv045949rm` | — | — | Compute `0x338` target value |
| `fb+0x738` | `_nv044279rm` | — | — | `_nv044273rm`: replicate low byte to `0x698` and `0x69c` |
| `fb+0x740` | `_nv045841rm` | — | — | Helper called at `+10d3`, `+1481` |
| `fb+0x748` | `_nv045052rm` | — | — | `_nv045046rm`: `dram_mode` (`1` or `2` from `0x598 & 3`) |
| `fb+0x768` | `_nv045820rm` | `0x4f8310` | `0x7d` | Update `state+0x20c` bits `[29:28]` (expects `mem_type == 0xc`) |
| `fb+0x770` | `_nv045235rm` | `0x4f8390` | `0xd8` | If `[fb+0x8acc] != 0`, set `0xe00 |= 1` and mask `0x824` |
| `fb+0x778` | `_nv045743rm` | — | — | `_nv045737rm`: `0x348` bits `[9:8] = 1` unless flag |
| `fb+0x798` | `_nv044398rm` | — | — | Helper (7 bytes) |
| `fb+0x7e0..0x830` | 9 stub functions | `0xbb5a00..0xbc1c30` | `0x5` each | All no-op stubs on GM200 (`_nv045564rm`, `_nv044717rm`, `_nv045915rm`, `_nv045323rm`, `_nv045547rm`, `_nv045555rm`, `_nv045549rm`, `_nv045827rm`, `_nv045557rm`) |

### 2.3 OBJSEQ Script Builders (shifted `+6` from 580.178.04)

| 580.196.07 | Address | 580.178.04 | Effect |
|---|---|---|---|
| `_nv056251rm` | `0xa496d0` | `_nv056245rm` | Append 2-operand command `[op, 0, 1, 0], imm0, imm1` |
| `_nv056264rm` | `0xa4a340` | `_nv056258rm` | Finish script (verifies last opcode is `0x16` END) |
| `_nv056266rm` | — | `_nv056260rm` | `STORE_A` (`0x22`/`0x23`) |
| `_nv056267rm` | — | `_nv056261rm` | `TIMESTAMP` (`0x34`/`0x35`) |
| `_nv056269rm` | `0xa4b5e0` | `_nv056263rm` | `POLL` (`0x15`), caches `A`/`B`, multiplies `timeout_us * 1000` |
| `_nv056270rm` | — | `_nv056264rm` | `READ` (`0x0b`) |
| `_nv056271rm` | `0xa4b2a0` | `_nv056265rm` | `END` (`0x16`), `imm0 = 0` |
| `_nv056272rm` | `0xa4b2c0` | `_nv056266rm` | `GATE` (`0x20`), `imm0 = esi & 0xff`, `imm1 = 0` |
| `_nv056273rm` | — | `_nv056267rm` | `DELAY` (`0x13`), `us * 1000` ns |
| `_nv056274rm` | `0xa4b100` | `_nv056268rm` | Unit wait (`0x14`), unit `0x200` in `_nv056282rm` |
| `_nv056275rm` | — | `_nv056269rm` | `DELAY_ALT` (`0x2e`), `us * 1000` ns |
| `_nv056276rm` | — | `_nv056270rm` | `DELAY` (`0x13`), ns directly |
| `_nv056278rm` | — | `_nv056272rm` | `WRITE` (`0x21`), merges while count `<= 0xfd` (`< 0xfe`) |
| `_nv056279rm` | `0xa4a110` | `_nv056273rm` | Open script |
| `_nv056280rm` | `0xa4ab90` | `_nv056274rm` | Exit gate: checks `[seq+0x94] != 0`, emits **`GATE(0, 0)`**, timestamps `[seq+0xa8]` |
| `_nv056282rm` | `0xa4a550` | `_nv056276rm` | Enter gate: sets `[seq+0x94] = 1`, waits unit `0x200` (if enabled), timestamps `[seq+0xa4]`, emits **`GATE(1, 0)`** |

### 2.4 Non-HAL Helpers Used by `_nv020816rm`

| 580.196.07 | Address | Size | Role |
|---|---|---|---|
| `_nv012779rm` | `0x220900` | `0x3f0` | Pre-switch bypass mux (`0x1373f4`), calls REFPLL (`clk+0x2f8`) & DRAMPLL (`clk+0x2a0`) |
| `_nv012780rm` | `0x220820` | `0xd3` | Post-switch mux select on `0x1373f4` (mode `0`, `1`, or `2`) |
| `_nv012827rm` | — | — | GPIO helper (0x3f / 0x19) |
| `_nv012830rm` | — | — | Helper called after `_nv012780rm` |
| `_nv020090rm` | `0x221000` | `0xc8` | Compute `0x137330` pre-divider write value (domain `5` bits `[5:0]`, `6`/`0x11` bits `[13:8]`, else `0`) |
| `_nv020092rm` | `0x224a70` | `0x22e` | Compute source mux reg/value (`0x137320` for domains `1` and `0xe`) |
| `_nv020665rm` | — | — | Returns actual achieved kHz (stored at `cfg+0x0c`) |
| `_nv020670rm` | `0x225e30` | `0x15e` | Script PLL lock poll (clears bit 4 if set; polls `0x137390` mask `2` for `0x132000`/`fb+0xe00`, `0x20000` for `0x132020`/`fb+0xe20`, or `reg` mask `0x20000`; timeout `[clk+0x1300] / 1000` us) |
| `_nv045581rm` | `0x4f01a0` | `0xab` | Read FB register from first active partition of config `ecx` (via `fb+0x6d0(1, bit, off)`) |
| `_nv046054rm` | `0x4f00b0` | `0xe8` | Write FB register to all active partitions of the **secondary** config (`active_idx == 0 ? 1 : 0`) via `fb+0x6d0(1, bit, off)` |

---

## 3. Exact Step Sequence of `_nv020816rm` (`0x22d390`)

Offsets are relative to `_nv020816rm` (`0x22d390`). Register offsets `< 0x1000` are broadcast FB registers passed through `fb+0x6d0(0, 0, off)` -> `0x10f000 + off` unless noted as unicast (`fb+0x6d0(1, bit, off)`).

### Phase A: State Load & Script Open (`+0000..+0a81`)

1. Fetch switch state object `rbx = _nv029331rm(clk + 0x800, 0x100)` (`+0038`).
2. Read initial hardware state via `_nv053913rm` (`+0307..+0572`): `0x60c`, `0x132040`, `0x1373f0`, `0x830`, `0x800`, `0x298`, `0x200` (via `_nv045581rm`), `0x824`, `0x670`, `0x808`, `0x604`, `0x1373ec`, `0x1373f8`, `0x1373f4`, `0x914`, `0xd40`, `0x694`, `0xa04`, `0x33c`, `0x4c0`, `0x348`, `0x978`.
3. Fill target records at `rbx+0x120` (and `rbx+0x2d8` if `num_configs > 1`) via `fb+0x5d8` and `fb+0x5f0`.
4. `+0a32`: Open sequencer script via `_nv056279rm(seq, flags)` (`flags = (state_bit >> 14) & 1`). Abort to `+3220` if non-zero.
5. `+0a5a`: Query `edx` via `clk+0x2e8`.
6. `+0a7d`: Enter gate via `_nv056282rm(seq, esi, edx)` where `esi` sets bit `1` (`| 2`) unless `byte [rbp+0x10]+0x13 & 1`.
   - Emits unit wait `0x200` (when display/head path enabled), timestamp `[seq+0xa4]`, and **`GATE(1, 0)`**.

### Phase B: Pre-Switch FB Setup (`+0a82..+0fd5`)

Unless `[rbx+0x638] != 0` (jumps to `+2918`):
1. `+0a90..+0b62`: If `[rbx+0x15c] != [rbx+0x158]`:
   - If `[rbx+0x1a4] != 0`: `WR(0x10f30c, [rbx+0x15c])`.
   - `WR(0x10f330, [rbx+0x15c])`.
   - If `num_configs > 1 && [rbx+0x314] != [rbx+0x15c]`: unicast secondary `_nv046054rm(0x10f330, [rbx+0x314])`.
2. `+0b63..+0be4`: If `[rbx+0x174] != [rbx+0x170]`:
   - If `[rbx+0x1a4] != 0`: `WR(0x10f328, [rbx+0x174])`.
   - `WR(0x10f334, [rbx+0x174])`.
3. `+0be5..+0c0b`: Optional GPIO `0x3f` handling (`_nv030024rm`/`_nv029984rm`/`_nv012827rm`, when `[rdx]`/`bit 0x26` set -> `+2848`).
4. `+0c0c..+0c6d`: If `[rbx+0x120]` (`0x10f200` shadow) has bit `11` (`0x800`) set: clear bit `11`, `WR(0x10f200, val)`. Also stores `[rbx+0x118] = ([rbx+0x196] & 0x20) != 0` if `bit 23` set.
5. `+0c6e..+0cc0`: If `0x10f200` shadow has bit `29` (`0x20000000`) set: clear bit `29`, `WR(0x10f200, val)`.
6. `+0cc1..+0d0c`: If `[rbp+0xf8] == 0 && byte [fb+0x8ce0] != 0`: clear bit `31` of `0x10fa04`, `WR(0x10fa04, val & 0x7fffffff)`.
7. `+0d0d..+0d39`: `state+0x13c = (state+0x13c & 0x3e9cffff) | 0x000c0000`; call `fb+0x618` (`WR(0x10f910)` unless `dram_mode==1`, then `WR(0x10f914)`).
8. `+0d3a..+0d6e`: `WR(0x10f210, 0x0)`, `DELAY_ALT(1 us)`.
9. `+0d6f..+0da6`: `WR(0x10f310, 0x1)`, `DELAY_ALT(1 us)`.
10. `+0da7..+0dce`: If `byte [fb+0x4393] & 0x2`: call `fb+0x678` for `0x10f35c`.
11. `+0dcf..+0e7d`: Call `fb+0x778` (update `0x10f348` bits `[9:8] = 1` unless flag); read/write `0x10f348` (`+0e44..+0e79`).
12. `+0eb6..+0f53`: `WR(0x10f200, shadow | 0x80000000)`, `WR(0x10f314, 0x1)`, `WR(0x10f200, shadow & 0x7fffffff)`.
13. `+0f54..+0fc2`: `WR(0x10f090, 0x61)`, `WR(0x10f090, 0xc000007f)`, `DELAY_ALT(1 us)`.
14. `+0fc3..+0fd9`: Call `fb+0x738` (`WR(0x10f698, 0)` and `WR(0x10f69c, 0)` when `ecx == 0`).

### Phase C: Clock-Switch Core (`+0fda..+12a6`)

1. `+0fda..+10d7`: Unless `byte [fb+0x8cf1] != 0` (jumps to `+1660`), if `to_mode != 2`: call `clk+0x278`, call `fb+0x6d8` (updates `0x824` shadow), and if `[rbp+0x60] != 0` call `fb+0x740(1)`.
2. `+10d8..+111b`: Clear bit `3` (`~0x8`) of `0x824` shadow; if changed, `WR(0x10f824, val)`.
3. `+111c..+1149`: If `0x132040` initial value has bit `16` (`0x10000`) set: `WR(0x132040, val & 0xfffeffff)`.
4. `+114a..+115d`: Branch on `from_mode` (`[rbp+0x48]`) and `to_mode` (`[rbp+0x20]`):
   - **`from_mode == 2`** (`+1fc0`, `0x22f350`):
     - If `to_mode != 2`: optional `0x10f298 = (val & 0x0ffffff0) | 0x10000001` (if `byte [gpu+0x4df5] != 0`), clear bit `19` of `0x10f808` (`+205d`), `0x10f200` (`+20af`), `0x10f800` (`+20f4`), `clk+0x230`, `0x10f830` (`+2177`, `+21bb`).
     - Call `_nv012779rm(..., from=2, to=to_mode)` (`+21ec`): switches `0x1373f4` bypass mux (`| 0x10`, clears `[1:0]`, then clears `0x14`, sets `0x10100` or `0x100` depending on `to_mode`), programs REFPLL (`_nv020855rm`) when needed.
     - Set `0x1373f0 = (old & ~2) | 1` if changed (`+221d`).
     - Call `_nv012780rm(seq, ..., to_mode)` (`+2251`) and `_nv012830rm` x2 (`+2280`, `+2292`).
     - Update `0x10f800`, `clk+0x230`, `0x10f830` (`+22ec..+2366`).
     - Optional GPIO `0x19` (`+23c1..+2429`).
     - Calls `fb+0x770`, `fb+0x738`, updates `0x10f800`, `_nv012779rm`, `_nv012780rm`, `_nv012830rm` x2, `0x10f800`, `fb+0x6d8`, `0x10f824`, `fb+0x6e8`, `0x10f808`, `clk+0x278`, `0x10f824`, `fb+0x7f0` (stub), `DELAY(300 ns)` (`+27f5`, `_nv056276rm(0x12c)`).
   - **`from_mode != 2 && to_mode == 2`** (`+2d00`, `0x230090`, reached after `+115e` or branch):
     - Clear bit `2` (`~4`) of `0x10f800` (`+2d59`).
     - `WR(0x1373f0, old | 2)` (`+2d6f`).
     - `0x10f830 = (old & 0xff7ffffe) | 0x00408010` (`+2dbe`).
     - Call `_nv012779rm(..., from=from_mode, to=2)` (`+2def`): switches `0x1373f4` bypass mux, calls `_nv020855rm` (REFPLL `0x132020`) and `_nv020832rm` (DRAMPLL `0x132000`).
     - Optional `0x1373ec` if `byte [fb+0x4397] & 1` (`+2df8 -> +3300`).
     - `WR(0x1373f0, (old & ~1) | 2)` (`+2e1a`).
     - Call `_nv012780rm(..., mode=2)` (`+2e36`): clears `[1:0], 0x100, 0x1000` then sets bit `1` (`| 2`) on `0x1373f4`.
     - Call `_nv012830rm` x2 (`+2e68`, `+2e7a`).
     - Update `0x10f800`, `0x10f808`, `0x10f298`, `0x10f200` (`+2ed1..+2f8e`).
   - **`from_mode != 2 && to_mode != 2`** (`+30d0`, `0x230460`):
     - Call `_nv012779rm`, `_nv012780rm`, `_nv012830rm` x2, update `0x10f800` (`+3105..+31cf`).
5. `+1175..+12a6`: If `from_mode == 0 && to_mode == 0`: updates `0x137300`/`0x137310` (`+29ec`, `+2bf8`). If `0x132040` change needed: `WR(0x132040, ...)`, `DELAY_ALT([rbp+0x8c] + 0x14 us)` (`+120d`, or `[rbp+0x8c]` via `+183f` if non-zero). Then `0x10f824` (`+1242`), `0x10fe00` (`+1272`), `fb+0x7e0` (no-op stub on GM200).

### Phase D: Post-Switch FB Config & Training (`+12c1..+18e0`)

1. `+12d2`: Call `fb+0x648` (`_nv045822rm`, updates `0x10f65c`).
2. `+12d7..+131c`: If `[rbp+0x84] == 0x8800`: `WR(0x10f670, old | 0x80000000)`.
3. `+131d..+134a`: If `state+0x1d0 == 0`: call `fb+0x738([rbx+0x1b0])` (`0x10f698` & `0x10f69c`); if `== 1`: `+24d0`.
4. `+1355..+13a5`: Replicate byte `[rbx+0x1b0]` into bits `[31:24]` and `[15:8]` of `0x10f694` (`& 0x00ff00ff | ...`), `WR(0x10f694, val)`.
5. `+13a6..+13e5`: If `0x10f60c` has bit `7` set: clear bit `7` (`& 0x7f`), `WR(0x10f60c, val)`.
6. `+142d`: Call `fb+0x6d8` (updates `0x824` shadow). `+144d`: `fb+0x7e8` (stub). `+1481`: `fb+0x740`. `+14ba`: `WR(0x10f824, val)`. `+14d3`: `fb+0x7f8` (stub).
7. `+14d8..+14e7`: If `[rbp+0x84] == 0x8800` -> `+2800`: `DELAY_ALT(10 us)`, `WR(0x10f670, old & 0x7fffffff)`.
8. `+14f5..+150d`: Set `[rbx+0x1a0] = 1`, call **`fb+0x698` (`_nv045806rm`)**.
   - On error (`eax != 0`): `+1516` calls `_nv056264rm` and aborts.
   - On `0`: jumps to **`+1850`** (`0x22ebe0`).
   - Inside `_nv045806rm`: updates `0x82c`, `0x830` (via `fb+0x6e8`/`0x6e0`), reads `0x614`/`0x610`, writes `0x224, 0x248, 0x290, 0x294, 0x298, 0x29c, 0x2a0, 0x2a4, 0x2a8, 0x2ac, 0x2cc, 0x2e8`, calls `fb+0x690` (`0x200`), writes `0x604, 0x614, 0x610, 0x808, 0x870` (low nibble * `0x11111111`), writes `0x100770`, `0x100778`, `0x250, 0x24c, 0x224, 0xec4`, calls `fb+0x6f0` (`0xec8`), writes `0x100750 |= 0x8`, `0x100710 = 0`, and (if `byte [gpu+0x4df4] == 0`) **`POLL(0x100710, 0x80000000, 0x80000000, 200 us)`** (`+1079`).

### Phase E: Post-Training Restore, Link Retrain & Exit Gate (`+1850..+1f8f`)

1. `+1897..+18a7`: `WR(0x10f090, 0x4000007e)`.
2. `+18c6..+18dc`: Call `fb+0x590` (`_nv045021rm`) -> `DELAY_ALT(result + 1 us)`.
3. `+18e1..+1963`: `WR(0x10f314, 0x1)`, `WR(0x10f310, 0x1)`, `WR(0x10f210, 0x80000000)`.
4. `+1978`: `fb+0x828` (no-op stub).
5. `+19ab..+1ad4`: Read `0x10f338` (via `_nv045581rm`), clear bits `[11:10]`, set bit `5` (`0x20`), compute via `fb+0x6f8`, `WR(0x10f338, val)` if changed; if `num_configs > 1`, read `0x978` for secondary config, set bits `[9:8]` to `1` (`0x100`) if `0x800000` set else `2` (`0x200`), call `_nv046054rm(0x10f338, val)` if changed.
6. `+1afe..+1b26`: `fb+0x810`, `fb+0x820` (no-op stubs).
7. `+1b3e`: Call **`fb+0x680` (`_nv045783rm`)** (for GDDR5, calls `_nv045782rm`: updates `0x304`/`0x30c`, `0x300`/`0x308`, `0x334`/`0x328`, `0x330`/`0x320`, `0x340`, `0x344`, `0x348` via `fb+0x678`, `0x354`, with `DELAY_ALT(1 us)` / `DELAY(2 us)` as needed).
8. `+1b52..+1bc7`: Optional GPIO `0x3f` restore (`_nv029984rm` -> `+33f0`).
9. `+1be0`: Call **`fb+0x6a8` (`_nv044704rm`)**: `WR(0x10f200, old | 0x80000000)`, `WR(0x10f318, 0x1)`, `WR(0x10f200, old & 0x7fffffff)`, `DELAY_ALT(1 us)`.
10. `+1be5..+1c48`: If `num_configs > 1` and `state+0x2d8` changed: `_nv046054rm(0x10f200, val)` (secondary config).
11. `+1c49..+1c74`: If `[fb+0x8ab0] != 1`: call **`fb+0x650` (`_nv044277rm`)**.
    - For GDDR5 (`mem_type == 0x8` or `0x10`), tail-calls **`fb+0x658` (`_nv044275rm`)**:
      - Calls `fb+0x668` (`_nv045829rm`: writes `0x10f978`).
      - For `state+0x1d0` in `{0, 1}`: `WR(0x10f830, old | 1)`, optional `WR(0x10f348, old & ~0xc00)` + `DELAY_ALT(1 us)`, updates `state+0x13c` (`0x88000000` or `0x98000000`, bits `[19:17]`), calls **`fb+0x618`** (`0x10f910`/`0x10f914`), calls **`fb+0x608(timeout=500 us)`** (polls unicast `0x110974..` `mask=0xf` or `0xc` for `0`), `DELAY(1 us)`, writes `0xc20, 0xc2c, 0xc38, 0xc44, 0xc50, 0xc5c, 0xc68, 0xc74` (and secondary via `_nv046054rm`), `DELAY(1 us)`.
      - For `state+0x1d0 == 2`: sets `0xa4000000` (with bits `[19:17]` from `state+0x65c`), optional `0x348` field `[11:10]` (`0x800` -> `DELAY_ALT(1 us)` -> `fb+0x618` -> `fb+0x608(500 us)` -> `0x400` -> `DELAY_ALT(2 us)` -> restore/`0xc00`), calls **`fb+0x618`**, **`fb+0x608(500 us)`**, `DELAY_ALT(1 us)`, `DELAY(1 us)`, loops `0xc20..0xc7c` step 4, `DELAY(1 us)`, loops `0xb20..0xb7c` step 4, `DELAY(1 us)`.
12. `+1c8b..+1ccb`: Set bit `2` (`| 4`) of `0x10f800` if not set.
13. `+1ccc..+1d36`: If `byte [fb+0x4399] & 4`: toggle bit `2` of `0x10f340` (`clear` if `state+0x199 & 0x20`, else `set`), `WR(0x10f340, val)`, `DELAY_ALT(1 us)`.
14. `+1d3e..+1d48`: If `[fb+0x4398] & 0x400000`: `+2a70` writes `WR(0x10f324, 0x5b7)`, `WR(0x10f324, 0x5ca)`.
15. `+1d49..+1dc3`: If `[rbp+0x28] != 0`: pulse `0x10f830` bits `[27:24]` = `1` (`(old & 0xf0ffffff) | 0x01000000`), then restore `old`.
16. `+1dc4..+1e1f`: If `(state+0x199 & 0x20)` and (`state+0x65c == 0` or `bit 8` set) and `byte [fb+0x8ce0] != 0`: `WR(0x10fa04, val | 0x80000000)`.
17. `+1e20..+1e78`: Update `state+0x13c` (`& 0xfffcffff`, then for `state+0x1d0 == 2`: `| 0x40000`, `& 0x3f9fffff`, `| 0x01080000`), call `fb+0x618` (`0x10f910`/`0x10f914`).
18. `+1e7c`: **Exit gate `_nv056280rm(seq)`** -> emits **`GATE(0, 0)`**, timestamps `[seq+0xa8]`.
19. `+1e81..+1f39`: If `([rbx+0x120] >> 11 & 1) != [rbx+0x118]`: update `0x10f200` bit `11` (`0x800`), `WR(0x10f200, val)` (and secondary via `_nv046054rm` if `num_configs > 1`).
20. `+1f3a..+1f7c`: Call `fb+0x808` (if `mem_type == 0x10`) and `fb+0x830` (both no-op stubs on GM200).
21. `+1f80`: **`_nv056271rm(seq)`** -> emits `END(0)`.
22. `+1f88`: **`_nv056264rm(seq)`** -> finishes script.

---

## 4. PLL Helpers Summary (Ported Candidates)

- **`_nv020855rm` (`0x226710`, REFPLL `0x132020`, domain `0xe`):**
  - Reads `0x132020/2c/28/24/30/34`. If `0x132020 & 2 == 0`, checks `0x137390 & 0x10000`; if not ready, pulses bit `1` (`0x2`) on `0x132020` after clearing bits `0` and `2` (`& ~5`), clears bit `1`, waits via `clk+0x5f8` (`_nv020682rm`).
  - Writes `0x132020` (if changed), writes source mux reg/val from `_nv020092rm` (`0x137320`), writes `0x137330` from `_nv020090rm` (if non-zero).
  - Computes:
    - `0x132028 = (old & 0xfff3ffff) | 0x80000`
    - `0x13202c`: clear bit `8`, set bit `8` if `sdm_on != 0`; clear bit `9` (if `clk+0x7ec == 0 && sdm_flag != 0`, sets bit `9` instead, then restores after lock!)
    - `0x132030 = (cfg[0x50] << 16) | ((cfg[0x60] << 12) & 0xffff) | (cfg[0x5c] & 0xfff)`
    - `0x132034 = (cfg[0x54] << 16) | (cfg[0x58] & 0xffff)`
    - `0x132024 = ((cfg[0x44] << 16) & 0x3f0000) | ((cfg[0x40] << 8) & 0xff00) | (cfg[0x3c] & 0xff)`
  - Emits only changed regs in order `0x132030`, `0x132034`, `0x132024`, `0x13202c`, then always `0x132028`, then `0x132020 | 1`.
  - Calls `_nv020670rm(0x132020)` -> polls `0x137390`, `mask = 0x20000`, `val = 0x20000`.
  - Optional post-lock `0x13202c |= 0x200` (if `clk+0x7ec != 0 && cfg[0x4d] != 0`).
  - Calls `clk+0x300` (`_nv021104rm`) -> writes `0x132028 & 0xfff3ffff`.
- **`_nv020832rm` (`0x226e10`, DRAMPLL `0x132000`, domain `1`):**
  - Reads `0x132000`, `0x132004`. Sets bit `31` (`0x80000000`) if clear.
  - If bit `16` (`0x10000`) is clear: pulses bit `1` (`| 2`, then `& ~2`), calls `clk+0x600` (`_nv020680rm`: polls `0x137390` `mask = 1, val = 1`).
  - Clears bit `0` (`& ~1`) on `0x132000`.
  - Computes `0x132004`: low 16 bits = `((N & 0xff) << 8) | (M & 0xff)`; if `P == 2`, `(old & 0xffc00000) | 0x10010000 | low16`, else `(old & 0xefc00000) | 0x00010000 | low16` (lines `+013b..+0174`: `xor r8w, r8w` clears `[15:0]`, `and ebx, 0xffc0ffff` / `and r8d, 0xefc0ffff` clears `[21:16]` and bit `28` when `P != 2`).
  - Writes `0x132004` if changed, then `0x132000 | 1`.
  - Calls `_nv020670rm(0x132000)` -> polls `0x137390`, `mask = 2, val = 2`.
- **`_nv012779rm` (`0x220900`) & `_nv012780rm` (`0x220820`):**
  - Bypass mux on `0x1373f4`:
    - `_nv012779rm`: if `from==1` `| 0x10000`; if `from==2` `| 0x1100` (write if changed). Then `| 0x10` (if changed), then `(& ~3) | 0x10` (if changed).
      - If `to == 0`: disable idle PLL (`0x132000` or `0x132020`, `& ~1`), set `val = (old & ~0x13) | 0x100` (`+013f..+014d`).
      - If `to == 1`: clear `0x13`, call REFPLL (`clk+0x2f8`), set `val = (old & ~0x13) | 0x10100` (`+01bf..+01c2`).
      - If `to == 2`: clear `0x13`, call REFPLL (`clk+0x2f8`), clear `0x10013` (`0xfffeffec`), call DRAMPLL (`clk+0x2a0`), set `val = (old & ~0x10013) | 0x1100` (`+02b7..+0326`).
      - Emit `val` if changed, then `val | 0x10` if changed.
    - `_nv012780rm`:
      - `mode == 0`: write `old & ~0x13`, then `old & ~0x13`.
      - `mode == 1`: write `(old & ~3) | 1`, then `(old & ~0x10003) | 1`.
      - `mode == 2`: write `(old & ~3) | 2`, then `(old & ~0x1103) | 2`.

---

## 5. Comparison vs `m40_memclk_script_tests.rs::RECORDED` (102 Steps)

`RECORDED` is the 2026-12-06 CPU-executed M40 3004 MHz sequence. Comparing it step-by-step against `_nv020816rm`:

| `RECORDED` indices | Steps in `RECORDED` | Matching stock location | Notes / Differences |
|---|---|---|---|
| `0..6` | 7 masked writes to `0x10f468/420/430/400/410/440/444` | Outside `_nv020816rm` | Pre-script setup (not emitted inside `_nv020816rm`). |
| `7` | `Hold` (`GATE(0, 0)` in repo) | `_nv056282rm` (`+0a7d`) | **POLARITY DIFF:** stock emits **`GATE(1, 0)`** after unit wait `0x200`. |
| `8..9` | `0x10f910`, `0x10f914` = `0x240c0000` | `fb+0x618` (`+0d35`) | Exact match. |
| `10..13` | `0x10f210=0`, `1us`, `0x10f310=1`, `1us` | `+0d5d..+0da2` | Exact match (`DELAY_ALT` `0x2e` in stock). |
| `14..19` | `0x10f200|=0x80000000`, `0x10f314=1`, `0x10f200&=~0x80000000`, `0x10f090=0x61`, `0xc000007f`, `1us` | `+0eed..+0fbe` | Exact match (`DELAY_ALT` in stock). |
| `20..21` | `0x10f698=0`, `0x10f69c=0` | `fb+0x738` (`+0fd5`) | Exact match. |
| `22..26` | `0x10f824`, `0x10f808`, `0x10f200`, `0x10f830` pulse | `+1117`, `+2d59..+2dbe` | Matches `to_mode == 2` entry (`0x824`, `0x808`, `0x200`, `0x830`). |
| `27..29` | `0x1373f4` `0x1112 -> 0x1110 -> 0x1100` | `_nv012779rm` (`+2def`) | Exact pattern of bypass mux clearing. |
| `30..39` | `0x132000`, `0x132020`, `0x137320=0`, `0x132030/34/24/28/20`, `Wait(0x137390, 0x20000, 0x20000, 64us)`, `0x132028` | `_nv020855rm` + `_nv020832rm` + `_nv020670rm` + `_nv021104rm` | Matches REFPLL order exactly! Stock timeout is `[clk+0x1300]/1000` us (unproven vs `64 us`). Note `RECORDED` does not show `0x132004` or `0x132000|1` or `0x137390&2` (maybe unchanged or skipped on that step). |
| `40..45` | `0x1373f4` `0x11100 -> 0x11110`, `0x1373f0=1`, `0x1373ec=0x10000`, `0x1373f4` `0x11111 -> 0x1111` | `_nv012779rm` + `+2e1a` + `_nv012780rm` | Exact match to switching onto `mode 1` (REFPLL)! |
| `46..55` | `0x10f830`, `0x10f65c`, `0x10f6b8/bc`, `0x10f698/9c`, `0x10f694`, `0x10f60c`, `0x10f824`, `0x10f830` | `+12d2..+14ba` | Matches `fb+0x648`, `fb+0x738`, `0x694`, `0x60c`, `0x824`. |
| `56..69` | `0x10f248`, `0x10f290..a8`, `0x10f2cc`, `0x10f200`, `0x10f870`, `0x10f250`, `0x10f24c`, `0x10fec4` | `fb+0x698` (`_nv045806rm`, `+1506`) | Matches register family! `RECORDED` omits `0x100750/0x100710` + 200 us poll (may be gated by `fb+0x4df4` or unchanged flags). |
| `70..74` | `0x10f090=0x4000007e`, `2us`, `0x10f314=1`, `0x10f310=1`, `0x10f210=0x80000000` | `+18a7..+195f` | Exact match (`DELAY_ALT` = `fb+0x590 + 1` us). |
| `75..80` | `0x10f338`, `0x10f300`, `0x10f354`, `1us`, `0x10f330`, `0x10f348` | `+1a3c` + `fb+0x680` (`_nv045783rm`/`_nv045782rm`) | Exact match. |
| `81..84` | `0x10f200|=0x80000000`, `0x10f318=1`, `0x10f200&=~0x80000000`, `1us` | `fb+0x6a8` (`_nv044704rm`, `+1be0`) | Exact match. |
| `85..95` | `0x10f978`, `0x10f830`, `0x10f910/914`, 6x `Wait(0x110974..0x115974, 0xf, 0, 500us)`, `1us` | `fb+0x650` -> `fb+0x658` (`_nv044275rm`, `+1c70`) -> `fb+0x668`, `fb+0x618`, `fb+0x608` | **Exact match** on all 6 unicast `0x974` polls (`[89..94]`) and `500 us` (`0x1f4`) timeout! |
| `96..99` | `0x10f340=0x500004`, `1us`, `0x10f830=0x1271011`, `0x10f830=0x271011` | `+1d1e..+1dbf` | Exact match. |
| `100` | `Release` (`GATE(1, 0)` in repo) | `_nv056280rm` (`+1e7c`) | **POLARITY DIFF:** stock emits **`GATE(0, 0)`**. |
| `101` | `0x10f200=0x3cf9800` (sets bit 11) | `+1edb` | Exact match. |

---

## 6. Verified vs Unproven / Unknown

### Verified (from 580.196.07 `nv-kernel.o_binary` disassembly)
- Complete HAL slot resolution for `hal_idx = 0x1a` across `_nv005864rm`, `_nv005865rm`, `_nv005935rm` (matches all 6 existing `memclk_switch.rs` slots shifted `+6`).
- Exact `GATE` (`0x20`) `imm0` arguments passed by `_nv056282rm` (`1`) and `_nv056280rm` (`0`) through `_nv056272rm` -> `_nv056251rm`.
- Complete step order, register offsets, masks, and delays in `_nv020816rm` Phases A-E (main flow) and helpers `_nv056279rm`, `_nv056282rm`, `_nv056280rm`, `_nv056269rm`, `_nv056271rm`, `_nv056274rm`, `_nv056264rm`, `_nv012779rm`, `_nv012780rm`, `_nv020855rm`, `_nv020832rm`, `_nv020670rm`, `_nv020680rm`, `_nv020682rm`, `_nv021104rm`, `_nv020090rm`, `_nv020092rm`, `_nv044272rm`, `_nv044275rm`, `_nv044277rm`, `_nv044270rm`, `_nv044704rm`, `_nv045021rm`, `_nv045235rm`, `_nv045581rm`, `_nv045586rm`, `_nv045589rm`, `_nv045703rm`, `_nv045740rm`, `_nv045782rm`, `_nv045783rm`, `_nv045806rm` (call/reg outline + `0x100750/710` poll), `_nv045820rm`, `_nv045822rm`, `_nv045829rm`, `_nv045944rm`, `_nv045975rm`, `_nv046054rm`.
- Confirmed `fb+0x7e0..0x830` are all 5-byte no-op stubs on GM200.

### Unproven / Not Yet Disassembled or Runtime-Dependent
- **PMU LS firmware handling of `op::GATE` (`0x20`)**: LS image is not in `inputs/`, so the polarity conflict between 580.196.07 host (`1` enter, `0` exit) and `pmu_seq_script.rs:45` (`0` gate, `1` ungate) cannot be resolved locally without re-inspecting the PMU LS image.
- **Why `RECORDED` timed out on `0x110974..0x115974`**: stock emits the same 6 polls with `timeout = 500 us`, so timeout likely stems from CPU vs PMU execution, wrong `GATE` polarity, missing/different `0x100750/710` or `0x10f248..0x10fec4` values, or pre-switch state — unproven without GPU testing.
- **Runtime values on the Tesla M40**: `[clk + 0x1300]` (PLL lock poll timeout in ns; `RECORDED` used `64 us`), `[fb + 0x438c]` (expected `0x8` GDDR5, not yet read back in this session), `[fb + 0x4df4]` (gates `0x100710` poll), `[fb + 0x8a8c]`, `[fb + 0x8ab0]`, `[fb + 0x8ce0]`, `[fb + 0x8cf1]`, `[gpu + 0x4df5]`, `[state + 0x1d0]`, `[state + 0x658/65c]`, GPIO `0x3f` / `0x19` entries.
- **Not yet read in full detail**: `_nv020819rm` (alternate MCLK builder `clk+0x250`, only call summary collected), `_nv021172rm` (`clk+0x230`), `_nv020541rm` (`clk+0x278`), `_nv045838rm` (`fb+0x6e8`), `_nv045941rm` (`fb+0x6e0`), `_nv045949rm` (`fb+0x6f8`), `_nv045841rm` (`fb+0x740`), `_nv012827rm`/`_nv012830rm`, and the exact branch details inside `_nv020816rm`'s rare secondary paths (`+2848..+2917`, `+2918..+2a6f`, `+2a70..+2c07`, `+3220..+37cb`) and `_nv045806rm` lines `+01d5..+0b4f`.
