# GM200 PMU `op::GATE` (`0x20`) Polarity — Independent Decode (`b-vbios-crosscheck`)

Decoded **independently** from `/Users/jose/nvdriver-dev/inputs/gm20x.fw` (NVIDIA 580.178.04 signed GM200 PMU LS bundle `0x0114_3790`, tag `0x12` descriptor `0x29c` bytes, tag `0x23` image `0x25b00` bytes). `gm20x.fw` and extracted firmware images were kept strictly outside the repo and are not committed.

- **Blindness:** Written before reading `agent/a-script-builder` or any other `GATE` polarity output.
- **Scope:** Read-only firmware analysis. `pmu_seq_script.rs` and `m40_memclk_script.rs` are **not** edited here (left for comparison after both independent decodes complete).

## Summary Answer

**`pmu_seq_script.rs:45-46` has `op::GATE` (`0x20`) backwards.**

| `imm0 & 0xff` | Branch in `0x10173` | Critical section (`0x134`/`0x12e`) | `BAR0 0x1620` & `0x26f0` | PMU output / pause | `0x10a7c4 & 4` poll | Effect |
|---|---|---|---|---|---|---|
| **`!= 0`** | falls through to `0x10177` | `call 0x00134` (`bclr` IE0/IE1, `DMEM[0x9e4] += 1`) | **clears** `0x02a2`, `1<<[0x15d0]`, `1<<[0x15ac]`, `0x1620` bit 0, `0x26f0` bit 0 (then reads `0x26f0`) | writes `4` to CSB **`0x7e0`** (`BAR0 0x10a7e0`) | loops while **`== 0`** (waits for bit 2 = `1`), **no timeout** | **GATE / PAUSE memory** |
| **`== 0`** | `cmp.b r10, 0; beq 0x101d7` | `call 0x0012e` (`DMEM[0x9e4] -= 1`, `bset` IE0/IE1 when `0`) | **sets** `0x26f0` bit 0, `0x1620` bit 0, `0x02a2`, `1<<[0x15d0]`, `1<<[0x15ac]` | writes `4` to `0x1410a7e4` (`BAR0 0x10a7e4`) | loops while **`!= 0`** (waits for bit 2 = `0`), **no timeout** | **UNGATE / RESUME memory** |

Additional operand details:
- `0x0fdb4` reads `imm0` with **`ld.b`** (`18 1a 04`), so **only the low byte `(imm0 & 0xff)` is tested** (`imm0 = 0x100` takes the `== 0` ungate branch).
- `0x0fdb7` reads `imm1` with `ld.w` (`98 1b 02`) into `r11`, which `0x10173..0x1022a` never reads.

*(Note: `pmu_seq_script.rs:45` currently claims `imm0 == 0` gates and `imm0 != 0` ungates — exact opposite of the GM200 PMU LS image.)*

## Unpack Layout & Address Mapping

From `NVRSFW01` pack `inputs/gm20x.fw` (bundle `0x0114_3790`, per `firmware_pack.rs` / `adapter_start.rs:2258,3260-3268`):
- Tag `0x12` (descriptor, `0x29c` bytes):
  - `+0x64 = 0x200` (code start offset in tag `0x23`), `+0x68 = 0x25900` (image body size).
  - `+0x80 = 0x1c100` (DMEM offset in tag `0x23`).
  - `+0x158 = (0xf893, 0x1fa)` and `+0x160 = (0xfa8d, 0x79f)` (sequencer interpreter overlay `0xfa8d..0x1022c`).
- Mapping verified empirically across all anchors: **`tag_23_file_offset = IMEM_PC + 0x200`**.
  - `DMEM` `0x1404` word ref (`04 14 00`) appears at file `0x211c` → IMEM `0x1f1b`.
  - `0x10a250` (`50 a2 10`) appears at file `0x3fa9` → IMEM `0x3d8c` (`0x3da8`).
  - `extr r5, r9, 16:23` (`c7 95 f0`) sits at file `0xfd12` → IMEM `0xfb12`.
  - `op::GATE` target (`0xfdb4`) calls `0x10173` (file `0x10373`), containing `0x07e0` (`0x101c0`), `0x07c4` (`0x101c8`, `0x101e1`), and `0x1410a7e4` (`0x101da`).

In GM200 PMU addressing:
- `iowr`/`iord` (`0xf7`/`0xf6`/`0xcf`) address local Falcon CSB (`0x10a000 + off`: `0x7e0` = `0x10a7e0`, `0x7e4` = `0x10a7e4`, `0x7c4` = `0x10a7c4`).
- `0x1400_0000 + bar0_off` is the PMU's direct BAR0 MMIO aperture (`st.w`/`ld.w`), proven by `0x1f26`/`0x1f41` (`WRITE`/`POLL`).

## Decoder Verification Against Known Anchors

A minimal standalone Python Falcon-5 decoder was built in scratch (not committed) and checked against known code in `tag_23.bin`:

| Anchor (source: `pmu_seq_script.rs`) | IMEM PC | Decoded Instructions | Confirmed Encoding |
|---|---|---|---|
| Count extract (`:21`) | `0xfb12` | `c7 95 f0` | `extr r5, r9, 16:23` (bits `16..=23`) |
| `WRITE` store & `0x10a250` trap (`:22-24`) | `0x1f1b..0x1f32` | `89 04 14 00` (`mov.u24 r9, 0x1404`); `bf 99` (`ld.w r9, [r9]`); `a6 a9` (`cmp.w r10, r9`); `f4 0b 0f` (`bra8 eq 0x1f32`); `d9 00 00 00 14` (`mov.u32 r9, 0x14000000`); `ff a9 95` (`add r9, r10, r9`); `a0 9b` (`st.w [r9], r11`); `f8 00` (`ret`); `f8 02` (`halt`) | Confirms `f4 0b` = `beq`/`bz`, `a6` = `cmp.w`, `a0` = `st.w`, `bf` = `ld.w`, `d9` = `mov.u32`, `f8 00` = `ret`, `f8 02` = `halt` |
| `POLL` predicate (`:22`) | `0x1f36..0x1f71` | `98 ae 03` (`ld.w r14, [r10+0xc]`); `bf af` (`ld.w r15, [r10]`); `f4 0b 11` (CSB `iord r13, [r15]` if flag clear vs `0x14000000 + r15` `ld.w`); `98 af 02` (`A`); `98 a9 01` (`imm0`); `ff d9 94` (`r9 = r13 & r9`); `a6 9f` (`cmp.w r9, r15`); `f0 9c 0b` (set eq); `32 9a` (`mov r10, r9`) | Matches `(RD32(B) & imm0) == A` (inverts if `r14 & 2 != 0`) |
| `0x10a250` setup (`:24`) | `0x3da8..0x3db2` | `8f 50 a2 10` (`mov.u24 r15, 0x10a250`); `89 04 14 00` (`mov.u24 r9, 0x1404`); `a0 9f` (`st.w [r9], r15`) | Confirms `DMEM[0x1404] = 0x10a250` |
| `op::WRITE` (`0x21`) dispatch | `0xfbd7` → `0xfccf` | `33 99 21 f8 00` (`cmp.b r9, 0x21; beq16 0xfccf`); calls `0xffa1`/`0xffc3` → `0x1f1b` | Confirms `33 r9 op imm rel16` (`op=0x9` = `beq`, `op=0xd` = `bne`) |
| `op::DELAY` (`0x13`) / `DELAY_ALT` (`0x2e`) | `0xfb82` → `0xfd04`, `0xfc19` → `0xfd02` | `98 1a 01` (`ld.w r10, [r1+4]`); `7e ed 14 00` (`call 0x14ed`); `3e ee fe 00` (`bra 0xfcee`) | Both share `0x14ed` (`DELAY`) |
| `op::POLL` (`0x15`) / `WAIT` (`0x14`) | `0xfd2b..0xfd57` | `call 0x1f73` (`POLL` loop via `0x1f36`); `33 ad 00 a8 01` (`cmp.b r10, 0; bne16 0xfcee`); on timeout `r9 |= 1` into `[r2+0xc]`, then `bra 0xfcee` | Confirms `op=0xd` = `bne` and `POLL` timeout continues script |
| `op::END` (`0x16`) | `0xfb8b` → `0xfd5b` | `98 13 01` (`ld.w r3, [r1+4]`); `3e 22 ff 00` (`bra 0xff22`) | Stores `code` (`+0x10`), `stopped_at` (`+0x12`), `status` (`+0x14`), returns `r10 = 0` |
| `0x0cc0e` / `0x0cc53` (unrelated FW caller) | `0xcc0f..0xcc67` | `0xcc0f`: writes `4` to `0x7e4`, calls `0x1f73` polling `0x7c4 & 4 == 0` (`r12 = 0`), halts on timeout. `0xcc53`: writes `4` to `0x7e0`, calls `0x1f73` polling `0x7c4 & 4 == 4` (`r12 = r11 = 4`) | Independently confirms `0x7e0` **sets** and `0x7e4` **clears** bit 2 of `0x7c4` |
| `0x10d7a..0x10d8c` (bit helper) | `0x10d7a` | `r15 = 0x7e0; if r11 == 0 { r15 = 0x7e4; } wr [r15], 1 << r14` | Independently confirms `0x7e0` = SET, `0x7e4` = CLEAR |
| `0x00134`/`0x0012e` (`0x0a08`/`0x0a1b`) | `0x0a08..0x0a32` | `0x0a08`: `f4 32 10; f4 32 11` (`bclr $flags, 16/17`), `DMEM[0x9e4] += 1`. `0x0a1b`: `DMEM[0x9e4] -= 1`, if `== 0`: `f4 31 10; f4 31 11` (`bset $flags, 16/17`) | Unmistakable nesting `enter_critical` / `exit_critical` |

Branch condition check on `33 rX op imm rel`:
- `op & 0x8`: `1` = 5-byte `rel16` (`0x9`, `0xd`), `0` = 4-byte `rel8` (`0x0`, `0x4`).
- `op & 0x4`: `0` = `beq` (`0x0` at `0x10173`, `0x9` in dispatch tree), `1` = `bne` (`0x4` at `0x0cc25`, `0x0a28`, `0x10d7e`; `0xd` in dispatch tree and `0xfd46`).
- Check on `0xf4 0b` vs `0xf4 1b`: `0x0b` = `beq`/`bz` (verified at `0x1f23` and `0x1f3e`), `0x1b` (`0x0b | 0x10`) = inverted `bne`/`bnz`.

## Decoded `op::GATE` (`0x20`) Handler

### Dispatch (`IMEM 0xfbe3..0xfbec`, `file 0xfde3..0xfdec`)
```
fbe3: 33 9d 20 5a 03   cmp.b r9, 0x20; bne16 0xff3d   ; unknown opcode -> r3=0xff; halt
fbe8: 3e b4 fd 00      bra 0xfdb4
```

### Stub (`IMEM 0xfdb4..0xfdc1`, `file 0xffb4..0xffc1`)
```
fdb4: 18 1a 04         ld.b r10, [r1+0x4]             ; imm0 & 0xff ONLY!
fdb7: 98 1b 02         ld.w r11, [r1+0x8]             ; imm1 (unused by callee)
fdba: 7e 73 01 01      call 0x10173                   ; ONLY caller of 0x10173 in image
fdbe: 3e ee fe 00      bra 0xfcee                     ; continue next command
```

### Callee (`IMEM 0x10173..0x1022a`, `file 0x10373..0x1042a`)
```
; Branch test:
10173: 33 a0 00 64      cmp.b r10, 0x0; beq8 0x101d7  ; imm0 & 0xff == 0 -> UNGATE

; --- imm0 & 0xff != 0 : GATE / PAUSE MEMORY ---
10177: 7e 34 01 00      call 0x00134                  ; enter_critical (bclr IE0/IE1, [0x9e4]++)
1017b: dc 20 16 00 14   mov.u32 r12, 0x14001620       ; BAR0 0x1620
10180: 8f 98 15 00      mov.u24 r15, 0x001598         ; DMEM base 0x1598 (zero in static image)
10184: bf c9            ld.w r9, [r12]
10186: 18 fe 38         ld.b r14, [r15+0x38]          ; DMEM[0x15d0]
10189: 18 fd 14         ld.b r13, [r15+0x14]          ; DMEM[0x15ac]
1018c: 0f 01            mov.u8 r15, 1
1018e: bc fd d4         shl r13, r15, r13             ; r13 = 1 << DMEM[0x15ac] (r15 stays 1)
10191: bb fe 04         shl r15, r15, r14             ; r15 = 1 << DMEM[0x15d0]
10194: b9 dd 00         not r13, r13
10197: b9 ff 00         not r15, r15
1019a: 4e 5d fd         mov.u16 r14, 0xfd5d           ; ~0x02a2 (bits 1,5,7,9)
1019d: fd 9e 04         and r9, r14
101a0: fd 9f 04         and r9, r15
101a3: fd 9d 04         and r9, r13
101a6: a0 c9            st.w [r12], r9                ; WR32(0x1620, r9)
101a8: bf c9            ld.w r9, [r12]
101aa: 0e fe            mov.u8 r14, 0xfe              ; ~0x1
101ac: df f0 26 00 14   mov.u32 r15, 0x140026f0       ; BAR0 0x26f0
101b1: fd 9e 04         and r9, r14
101b4: a0 c9            st.w [r12], r9                ; WR32(0x1620, RD32(0x1620) & ~1)
101b6: bf f9            ld.w r9, [r15]
101b8: fd 9e 04         and r9, r14
101bb: a0 f9            st.w [r15], r9                ; WR32(0x26f0, RD32(0x26f0) & ~1)
101bd: bf ff            ld.w r15, [r15]               ; readback flush RD32(0x26f0)
101bf: 49 e0 07         mov.u16 r9, 0x07e0            ; CSB 0x7e0 = BAR0 0x10a7e0
101c2: 0f 04            mov.u8 r15, 4                 ; bit 2
101c4: f7 9f 00         iowr [r9], r15                ; 0x10a7e0 = 4 (assert pause)
101c7: 4f c4 07         mov.u16 r15, 0x07c4           ; CSB 0x7c4 = BAR0 0x10a7c4
101ca: cf f9 00         iord r9, [r15]
101cd: f0 94 04         and r9, 4
101d0: f4 0b fa         bra8 bz 0x101ca               ; wait until (0x10a7c4 & 4) != 0 (NO timeout)
101d3: 3e 28 02 01      bra 0x10228

; --- imm0 & 0xff == 0 : UNGATE / RESUME MEMORY ---
101d7: 0f 04            mov.u8 r15, 4                 ; bit 2
101d9: d9 e4 a7 10 14   mov.u32 r9, 0x1410a7e4        ; BAR0 0x10a7e4 (via BAR0 aperture)
101de: a0 9f            st.w [r9], r15                ; 0x10a7e4 = 4 (clear pause)
101e0: 4f c4 07         mov.u16 r15, 0x07c4           ; CSB 0x7c4 = BAR0 0x10a7c4
101e3: cf f9 00         iord r9, [r15]
101e6: f0 94 04         and r9, 4
101e9: f4 1b fa         bra8 bnz 0x101e3              ; wait until (0x10a7c4 & 4) == 0 (NO timeout)
101ec: dc f0 26 00 14   mov.u32 r12, 0x140026f0       ; BAR0 0x26f0
101f1: bf c9            ld.w r9, [r12]
101f3: de 20 16 00 14   mov.u32 r14, 0x14001620       ; BAR0 0x1620
101f8: 8f 98 15 00      mov.u24 r15, 0x001598
101fc: 18 fd 14         ld.b r13, [r15+0x14]          ; DMEM[0x15ac]
101ff: f0 95 01         or r9, 1
10202: a0 c9            st.w [r12], r9                ; WR32(0x26f0, RD32(0x26f0) | 1)
10204: bf e9            ld.w r9, [r14]
10206: 18 fc 38         ld.b r12, [r15+0x38]          ; DMEM[0x15d0]
10209: 0f 01            mov.u8 r15, 1
1020b: bc fd d4         shl r13, r15, r13             ; r13 = 1 << DMEM[0x15ac] (r15 stays 1)
1020e: fd 9f 05         or r9, r15                    ; r9 |= 1
10211: a0 e9            st.w [r14], r9                ; WR32(0x1620, RD32(0x1620) | 1)
10213: bf e9            ld.w r9, [r14]
10215: bb fc 04         shl r15, r15, r12             ; r15 = 1 << DMEM[0x15d0]
10218: f1 95 a2 02      or r9, 0x02a2                 ; bits 1,5,7,9
1021c: fd 9f 05         or r9, r15                    ; | (1 << DMEM[0x15d0])
1021f: fd 9d 05         or r9, r13                    ; | (1 << DMEM[0x15ac])
10222: a0 e9            st.w [r14], r9                ; WR32(0x1620, r9)
10224: 7e 2e 01 00      call 0x0012e                  ; exit_critical ([0x9e4]--, bset IE0/IE1 if 0)

10228: 3d a4            mov r10, 0
1022a: f8 00            ret
```

Cross-check with `/Users/jose/nvdriver-dev/m40-recordings/mclk.py:744-770`: `fb_block()` clears `0x1620` mask/bit 0 and `0x26f0` bit 0, writes `0x10a7e0 = 4`, and waits for bit 2 to assert; `fb_unblock()` writes `0x10a7e4 = 4`, waits for bit 2 to clear, and sets `0x26f0` bit 0, `0x1620` bit 0, and `0x1620` mask — matching `imm0 != 0` = pause and `imm0 == 0` = unpause step-for-step.

## What Happens If a Script Ends or Times Out While Memory Is Paused

There is **no automatic ungate anywhere** in the interpreter or its SEQ caller (`0xff44..0xff99`):

1. **`op::END` (`0x16`) at `0xfd5b..0xfd5e` → `0xff22..0xff3c`:** writes `reply.code` (`+0x10`), `reply.stopped_at` (`+0x12`), and `reply.status` (`+0x14`), then returns `r10 = 0` (`fb 85 10`). Never calls `0x10173`, `0x0012e`, or writes `0x10a7e4`/`0x1620`/`0x26f0`. **Memory stays paused and Falcon IE0/IE1 stay disabled.**
2. **`op::POLL` (`0x15`) timeout at `0xfd2b..0xfd57` (and `op::UNIT_WAIT` `0x14` at `0xfd0f..0xfd27`):** sets bit 0 in `DMEM[0x0b3c + 0xc]` and branches to `0xfcee` to **continue executing** the next command. It does not abort or ungate. Only a subsequent explicit `GATE(0)` in the script can resume memory.
3. **Unknown opcode (`0xff3d..0xff40` → `0xff20`):** sets `r3 = 0xff` and executes `f8 02` (`halt`). **PMU halts with memory paused.**
4. **Running off the end of the script without `END` (`0xff13..0xff21`):** if `r15 == 1`, returns via `0xff22` without ungating; otherwise executes `f8 02` (`halt`) without ungating. **Memory stays paused.**
5. **Writing the trapped register (`DMEM[0x1404]` = `0x10a250`):** `0x1f21..0x1f32` executes `f8 02` (`halt`) without ungating.
6. **Inside `GATE` itself (`0x101ca..0x101d0`, `0x101e3..0x101e9`):** both `0x7c4 & 4` poll loops have **no timeout**; if bit 2 never changes, the PMU hangs indefinitely (with interrupts disabled if pausing).
7. **Host-side timeout (`pmu_script_run::run`):** cancelling the host sequence ticket does not send any ungate command to the PMU.
8. **SEQ caller (`0xff44..0xff99`):** never calls `0x10173`; for `function != 1` it halts (`0xff99: f8 02`) without entering the interpreter.

## Unproven / Notes (Not Guessed)

- **Register names for `0x1620`, `0x26f0`, and `0x7c4` vs `0x10a7c0`:** `gm20x.fw` proves the exact addresses (`0x1620`, `0x26f0`, `0x7e0`=`0x10a7e0`, `0x1410a7e4`=`0x10a7e4`, `0x7c4`=`0x10a7c4`), bitmasks (`0x02a2` + `1<<[0x15ac]` + `1<<[0x15d0]`), and ordering. `mclk.py` used `0x10a7c0` for polling and `0x0aa2` for `0x1620`; the reason for those two differences is **not** proven here.
- **Runtime values of `DMEM[0x15ac]` (`0x1598+0x14`) and `DMEM[0x15d0]` (`0x1598+0x38`):** both are `0` in the static DMEM image and are populated at runtime; not traced further here.
- **Why `0x101c4` uses local CSB `iowr [0x7e0]` while `0x101de` uses BAR0 `st.w [0x1410a7e4]`:** observed verbatim in the binary; no reason claimed.
- **Not verified on hardware / no comparison yet:** live M40 execution and comparison against `agent/a-script-builder` remain pending.
- **Minor opcode uncertainty outside `GATE`:** `0x0d5b8`/`0x0d84d` RMW `0x7e4`/`0x7e0` with `| 8` (unrelated to `GATE`'s bit 2); not traced further.
