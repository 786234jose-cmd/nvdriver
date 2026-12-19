# GM200 PMU `op::GATE` (`0x20`) Polarity — Independent Firmware Decode (Agent A)

Source: local read-only unpack of `/Users/jose/nvdriver-dev/inputs/gm20x.fw`
(`180080` bytes, SHA-256 `fde099f3a0591eb66db492933842defd285021fd9d9d0ce1b0ec0506c3e89c9a`),
container magic `NVRSFW01` v1, `GM200_PMU_LS_BUNDLE = 0x0114_3790`:
- Record 14 (`desc=0x114f650`, `tag=0x12`, loader): `decoded=0x29c`, `stored=0x1e3`, `flags=0xb` (raw DEFLATE).
  - `app_start` (`+0x64`) = `0x00000200`
  - `app_size` (`+0x68`) = `0x00025900` (`app_start + app_size = 0x25b00`)
  - `code_size` (`+0x7c`) = `0x000028ac`
  - `data_offset` (`+0x80`) = `0x0001c100`, `data_size` (`+0x84`) = `0x0000194c`
  - Sequencer interpreter overlay entry (`+0x160`, `+0x164`): IMEM `0x0fa8d`, length `0x079f` (`0x0fa8d..0x1022c`).
- Record 15 (`desc=0x114f668`, `tag=0x23`, PMU LS image): `decoded=0x25b00`, `stored=0x12e20`, `flags=0xb` (raw DEFLATE).

No firmware binary or blob is committed to this repository; only short instruction encodings are cited as analysis evidence.
This analysis was performed independently without reading `agent/b-vbios-crosscheck` or any `gate-polarity-b` file.

---

## 1. Verdict

**`op::GATE` (`0x20`) holds/pauses memory when `(imm0 & 0xff) != 0` and releases/un-pauses memory when `(imm0 & 0xff) == 0`. `imm1` is ignored.**

- `GATE(1, 0)` (nonzero low byte of `imm0`) -> **HOLD / PAUSE** (`0x10177..0x101d3`): disables Falcon interrupts (`call 0x00134 -> 0x00a08`), clears bits in `BAR0 0x001620` and bit 0 in `BAR0 0x0026f0`, writes `0x04` to `I[0x7e0]` (`BAR0 0x10a7e0`), and spins until `I[0x7c4] & 0x04 != 0` (`BAR0 0x10a7c4`). Returns with interrupts still disabled.
- `GATE(0, 0)` (zero low byte of `imm0`) -> **RELEASE / UN-PAUSE** (`0x101d7..0x1022a`): writes `0x04` to `BAR0 0x10a7e4` (via `D[0x1410a7e4]`), spins until `I[0x7c4] & 0x04 == 0`, sets bit 0 in `BAR0 0x0026f0`, sets the saved/masked bits back in `BAR0 0x001620`, and re-enables Falcon interrupts (`call 0x0012e -> 0x00a1b`).
- This **agrees** with the stock 580.196.07 host (`_nv020816rm`: `_nv056282rm` emits `GATE(1, 0)` before the FB/PLL writes and `_nv056280rm` emits `GATE(0, 0)` after) and **refutes** the previous `pmu_seq_script.rs` / `m40_memclk_script_tests.rs` polarity (`0` = hold, `1` = release).
- **Note on `0x10a7c0`:** `0x07c0` and `0x10a7c0` do not appear anywhere in the unpacked PMU LS code (`0x00000..0x1c100`) or DMEM. The handshake status register polled by `0x10173` is Falcon I/O `0x07c4` (`BAR0 0x10a7c4`) bit 2 (`0x04`).

---

## 2. Decoder Cross-Check Against Known Opcodes

All offsets below are relative to `app = image[0x200..]` (IMEM addresses). In the interpreter loop (`0x0fb0e`), `r1` points to the current command word, `r2 = 0x0b3c` (state: `+0x04 = A`, `+0x08 = B`, `+0x0c = status`, `+0x10/+0x11 = flags`), `r5` holds the word count (`extr r5, r9, 16:23` at `0x0fb12`: `c7 95 f0`), `r8 = 0x14000000` (MMIO/BAR0 aperture base loaded at `0x0fb02`: `d8 00 00 00 14`), and `r9` is the opcode byte.

| Known opcode | Dispatch | Handler | Verified instructions & cross-check |
|---|---|---|---|
| `LOAD_A` (`0x00`) / `LOAD_B` (`0x01`) | `0x0fb37`: `30 96 01` / `f5 0d f1 00` -> `0x0fc2b` | `0x0fc2b..0x0fc37` | `f0 94 01` (`r9 &= 1`), `98 1f 01` (`r15 = [r1+4]`), `90 99 01` (`r9 += 1`), `jmp 0x0fc64`, `bc 2f 99` (`[r2 + r9*4] = r15`, i.e. `A` or `B`). |
| `READ` (`0x0b`) | `0x0fb21`: `33 99 0b 74 01` -> `0x0fc95` | `0x0fc95..0x0fca3` | `98 19 01` (`r9 = [r1+4]`), `fd 98 05` (`r9 |= r8` = `0x14000000 | imm0`), `bf 99` (`r9 = [r9]`), `b5 29 01` (`[r2+4] = r9`, i.e. `A`). |
| `DELAY` (`0x13`) / `DELAY_ALT` (`0x2e`) | `0x0fb82`: `33 9d 13 bb 03` -> `0x0fd04`; `0x0fc19`: `33 9d 2e 24 03` -> `0x0fd02` | `0x0fd02..0x0fd0e` | `98 1a 01` (`r10 = [r1+4]`), `7e ed 14 00` (`call 0x014ed`), `3e ee fe 00` (`jmp 0x0feee`). `0x014ed` passes `r10` to `0x014ad` (timer delay). |
| `POLL` (`0x15`) | `0x0fb90`: `30 96 16` / `f5 08 98 01` -> `0x0fd2b` | `0x0fd2b..0x0fd5a` | Loads `status=[r2+0xc]`, `B=[r2+8]`, `A=[r2+4]`, `r14=1`, shifts `status <<= 1`, loads `mask=[r1+4]`, `timeout=[r1+8]`, calls `0x01f73` (which uses `0x01f36`). At `0x01f36`: `c4 e9 01; f4 0b 11` selects `BAR0` (`0x14000000 | reg`) when `r14==1`, else `iord I[r15]`; compares `val & mask` to `A`. Back at `0x0fd46`: `33 ad 00 a8 01` jumps to `0x0feee` if `r10 != 0`; else sets `[r2+0x11]=1`, `status |= 1`, `jmp 0x0feee`. |
| `END` (`0x16`) | `0x0fb8b`: `33 99 16 d0 01` -> `0x0fd5b` | `0x0fd5b..0x0fd61` | `98 13 01` (`r3 = [r1+4]`), `3e 22 ff 00` (`jmp 0x0ff22` exit). |
| `WRITE` (`0x21`) | `0x0fbd7`: `33 99 21 f8 00` -> `0x0fccf` | `0x0fccf..0x0fd01` | If `count == 3`, loads `[r1+4],[r1+8]` and calls `0x0ffc3 -> 0x01f1b`; else calls multi-pair loop `0x0ffa1`. At `0x01f1b`: loads `*(u32*)0x1404` (`0x10a250` set at `0x03d8c`); `a6 a9; f4 0b 0f` halts (`0x01f32: f8 02`) if equal, else stores `[0x14000000 | r10] = r11`. Then sets `B` and `A` to the last pair (`0x0fced..0x0fcfe`) and jumps to `0x0feee`. |
| Opcodes `0x1d` / `0x1e` | `0x0fbce` / `0x0fbb2` | `0x0fdc2` / `0x0fdca` | Direct wrappers: `0x1d` calls `0x00134` (`enter_critical`), `0x1e` calls `0x0012e` (`exit_critical`). |
| Unknown opcode | `0x0fb3e`, `0x0fb74`, `0x0fb82`, `0x0fb9c`, `0x0fbce`, `0x0fbe3`, `0x0fc19`, `0x0fc22` all branch to `0x0ff3d` | `0x0ff3d..0x0ff43` | `43 ff 00` (`r3 = 0xff`), `3e 20 ff 00` (`jmp 0x0ff20: f8 02` halt). |

Branch/ALU polarity cross-check:
- `33 r0 imm8 rel8` = `bra.==` (verified at `0x00f8f: 33 a0 00 06 f8 02` after `0x00015`, which returns `r10 = 0` at `0x00024: 3d a4 f8 00`, skipping halt on `0`).
- `33 r4 imm8 rel8` = `bra.!=` (verified at `0x0cc25: 33 a4 00 06 f8 02` after `0x01f73` poll, skipping halt on nonzero success; and `0x10d7e: 33 b4 00 07` picking `0x07e0` when `r11 != 0` and `0x07e4` when `r11 == 0`).
- `33 r9 imm8 rel16` = `bra.==` (`0x0fbd7`: `op == 0x21 -> 0x0fccf`).
- `33 rd imm8 rel16` = `bra.!=` (`0x0fbe3`: `op != 0x20 -> 0x0ff3d`).
- `f4 0b rel8` = `bra.==` (`0x01f23`: halt if `reg == *(u32*)0x1404`; `0x101d0`: loop while `(iord(0x7c4) & 4) == 0`).
- `f4 1b rel8` = `bra.!=` (`0x01496`: loop while `r15 != r9`; `0x101e9`: loop while `(iord(0x7c4) & 4) != 0`).
- `f0 94 imm8` = `r9 &= imm8`, `f0 95 imm8` = `r9 |= imm8` (`0x019b3`, `0x0c1f5`, `0x0d5c0`, `0x0d853`).
- `fd <rD><rS> 04` = `rD &= rS`, `fd <rD><rS> 05` = `rD |= rS` (`0x0fc98`: `r9 |= 0x14000000`, `0x0c23b`, `0x1019d..0x101a3` vs `0x1021c..0x1021f`).
- `bb <rD><rS> 04` = `rD <<= rS` (`0x10d85: 09 01; bb 9e 04; f6 f9 00` writes `1 << r14` to `I[0x7e0]`/`I[0x7e4]`).
- `cf <rA><rB> 00` = `iord rB, I[rA]`; `f6 <rA><rB> 00` = `iowr I[rA], rB`; `f7 <rA><rB> 00` = `iowrs I[rA], rB`.
- `0x07e0` (`BAR0 0x10a7e0`) sets bit 2 (`0x04`) of `0x07c4` (`BAR0 0x10a7c4`) and `0x07e4` (`BAR0 0x10a7e4`) clears it, independently confirmed by `0x0cc53..0x0cc6b` (`iowr I[0x7e0], 4` then poll `I[0x7c4] & 4 == 4`) and `0x0cc0f..0x0cc25` (`iowr I[0x7e4], 4` then poll `I[0x7c4] & 4 == 0`).

---

## 3. Decoded `op::GATE` (`0x20`) Dispatch, Handler, and Helper

### 3.1 Dispatch and Handler (`0x0fbe3..0x0fbeb`, `0x0fdb4..0x0fdc1`)

```text
0fbe3: 33 9d 20 5a 03   bra.!= r9, 0x20 -> 0x0ff3d   (unknown opcode -> halt)
0fbe8: 3e b4 fd 00      jmp 0x0fdb4

0fdb4: 18 1a 04         ld.b r10, [r1 + 0x4]         (r10 = imm0 & 0xff)
0fdb7: 98 1b 02         ld.w r11, [r1 + 0x8]         (r11 = imm1; unused by 0x10173)
0fdba: 7e 73 01 01      call 0x10173
0fdbe: 3e ee fe 00      jmp 0x0feee                  (advance to next command)
```

`0x10173` has only one caller in the entire image (`0x0fdba`), and `0x1410a7e4` appears only once (`0x101da`).

### 3.2 Branch Test and Hold Path (`imm0 & 0xff != 0`, `0x10173..0x101d6`)

```text
10173: 33 a0 00 64      bra.== r10, 0x0 -> 0x101d7   (0 -> release branch)
10177: 7e 34 01 00      call 0x00134                 (-> 0x00a08: enter_critical)
1017b: dc 20 16 00 14   mov.u32 r12, 0x14001620      (BAR0 0x001620)
10180: 8f 98 15 00      mov.u24 r15, 0x001598
10184: bf c9            ld.w r9, [r12]
10186: 18 fe 38         ld.b r14, [r15 + 0x38]
10189: 18 fd 14         ld.b r13, [r15 + 0x14]
1018c: 0f 01            mov.s8 r15, 0x1
1018e: bc fd d4         shl r13, r15, r13            (1 << [0x1598+0x14])
10191: bb fe 04         shl r15, r15, r14            (1 << [0x1598+0x38])
10194: b9 dd 00         not r13, r13
10197: b9 ff 00         not r15, r15
1019a: 4e 5d fd         mov.s16 r14, -0x2a3          (0xffff_fd5d = ~0x02a2)
1019d: fd 9e 04         and r9, r14
101a0: fd 9f 04         and r9, r15
101a3: fd 9d 04         and r9, r13
101a6: a0 c9            st.w [r12], r9
101a8: bf c9            ld.w r9, [r12]
101aa: 0e fe            mov.s8 r14, -0x2             (0xffff_fffe = ~0x1)
101ac: df f0 26 00 14   mov.u32 r15, 0x140026f0      (BAR0 0x0026f0)
101b1: fd 9e 04         and r9, r14
101b4: a0 c9            st.w [r12], r9
101b6: bf f9            ld.w r9, [r15]
101b8: fd 9e 04         and r9, r14
101bb: a0 f9            st.w [r15], r9
101bd: bf ff            ld.w r15, [r15]              (readback flush)
101bf: 49 e0 07         mov.s16 r9, 0x07e0           (BAR0 0x10a7e0)
101c2: 0f 04            mov.s8 r15, 0x4
101c4: f7 9f 00         iowrs I[r9], r15             (set output bit 2)
101c7: 4f c4 07         mov.s16 r15, 0x07c4          (BAR0 0x10a7c4)
101ca: cf f9 00         iord r9, I[r15]
101cd: f0 94 04         and r9, 0x4
101d0: f4 0b fa         bra.== -> 0x101ca            (spin while bit 2 == 0; NO timeout)
101d3: 3e 28 02 01      jmp 0x10228
```

### 3.3 Release Path (`imm0 & 0xff == 0`, `0x101d7..0x1022a`)

```text
101d7: 0f 04            mov.s8 r15, 0x4
101d9: d9 e4 a7 10 14   mov.u32 r9, 0x1410a7e4       (BAR0 0x10a7e4)
101de: a0 9f            st.w [r9], r15               (clear output bit 2)
101e0: 4f c4 07         mov.s16 r15, 0x07c4          (BAR0 0x10a7c4)
101e3: cf f9 00         iord r9, I[r15]
101e6: f0 94 04         and r9, 0x4
101e9: f4 1b fa         bra.!= -> 0x101e3            (spin while bit 2 != 0; NO timeout)
101ec: dc f0 26 00 14   mov.u32 r12, 0x140026f0      (BAR0 0x0026f0)
101f1: bf c9            ld.w r9, [r12]
101f3: de 20 16 00 14   mov.u32 r14, 0x14001620      (BAR0 0x001620)
101f8: 8f 98 15 00      mov.u24 r15, 0x001598
101fc: 18 fd 14         ld.b r13, [r15 + 0x14]
101ff: f0 95 01         or r9, 0x1
10202: a0 c9            st.w [r12], r9
10204: bf e9            ld.w r9, [r14]
10206: 18 fc 38         ld.b r12, [r15 + 0x38]
10209: 0f 01            mov.s8 r15, 0x1
1020b: bc fd d4         shl r13, r15, r13            (1 << [0x1598+0x14])
1020e: fd 9f 05         or r9, r15                   (bit 0)
10211: a0 e9            st.w [r14], r9
10213: bf e9            ld.w r9, [r14]
10215: bb fc 04         shl r15, r15, r12            (1 << [0x1598+0x38])
10218: f1 95 a2 02      or r9, 0x02a2
1021c: fd 9f 05         or r9, r15
1021f: fd 9d 05         or r9, r13
10222: a0 e9            st.w [r14], r9
10224: 7e 2e 01 00      call 0x0012e                 (-> 0x00a1b: exit_critical)
10228: 3d a4            clr r10                      (return 0)
1022a: f8 00            ret
```

### 3.4 Critical Section Helpers (`0x00a08..0x00a33`)

```text
00a08: f4 32 10         bclr $flags, 0x10            (disable IRQ)
00a0b: f4 32 11         bclr $flags, 0x11            (disable IRQ)
00a0e: 8f e4 09 00      mov.u24 r15, 0x0009e4        (nesting counter)
00a12: bf f9            ld.w r9, [r15]
00a14: 90 99 01         add r9, r9, 0x1
00a17: a0 f9            st.w [r15], r9
00a19: f8 00            ret

00a1b: 89 e4 09 00      mov.u24 r9, 0x0009e4
00a1f: bf 9f            ld.w r15, [r9]
00a21: 92 ff 01         sub r15, r15, 0x1
00a24: a0 9f            st.w [r9], r15
00a26: bf 99            ld.w r9, [r9]
00a28: b3 94 00 0a      bra.!= r9, 0x0 -> 0x00a32
00a2c: f4 31 10         bset $flags, 0x10            (re-enable IRQ)
00a2f: f4 31 11         bset $flags, 0x11            (re-enable IRQ)
00a32: f8 00            ret
```

The exact reverse-order symmetry (`enter_critical` -> clear `0x001620` -> clear `0x0026f0` -> `0x10a7e0 = 4` -> wait `0x10a7c4 & 4 == 4` vs `0x10a7e4 = 4` -> wait `0x10a7c4 & 4 == 0` -> set `0x0026f0` -> set `0x001620` -> `exit_critical`) independently confirms the polarity even apart from the `0x0cc0f`/`0x0cc53`/`0x10d75` cross-checks and 580.196.07 host disassembly.

---

## 4. What Happens If a Script Ends, Times Out, or Faults While Paused

**The firmware never automatically un-pauses memory or exits the critical section.**

| Condition | Exact firmware path | Outcome while paused (`GATE(1, 0)` active) |
|---|---|---|
| `END` (`0x16`) reached without `GATE(0, 0)` | `0x0fd5b -> 0x0ff22..0x0ff3b` | Stores `code`, `stopped_at`, `status` and returns `0` to `0x0ff77`. Does **not** call `0x10173(0)` or `0x0012e`. `0x10a7c4` bit 2 stays `1`, `0x0026f0` bit 0 and the cleared `0x001620` bits stay `0`, `DMEM[0x09e4]` stays incremented, and Falcon IRQs remain disabled. |
| `POLL` (`0x15`) times out | `0x0fd46 -> 0x0fd4b..0x0fd57` | Sets `[0x0b3c+0x11] = 1` and `[0x0b3c+0x0c] |= 1`, then jumps to `0x0feee` and continues running. Does **not** abort or un-pause. |
| Script runs past buffer end (no `END`) | `0x0ff1c: b3 f0 01 06; 0x0ff20: f8 02` | Neither `0x0ff20` (halt) nor `0x0ff22` calls `0x10173(0)` or `0x0012e`. Memory stays paused (and `r15` is `0` at `0x0fef1`, so `0x0ff1c` falls through to `0x0ff20: f8 02` halt). |
| Unknown opcode | `0x0ff3d: 43 ff 00; 0x0ff40 -> 0x0ff20: f8 02` | Halts the PMU immediately. Memory stays paused and IRQs stay disabled. |
| `WRITE` to `DMEM[0x1404]` (`0x10a250`) | `0x01f23 -> 0x01f32: f8 02` | Halts the PMU immediately. Memory stays paused and IRQs stay disabled. |
| `0x10a7c4` bit 2 never acknowledges | `0x101ca..0x101d0` or `0x101e3..0x101e9` | Tight infinite spin loop with **no timeout** and IRQs disabled; PMU stops responding. |
| SEQ RPC handler return | `0x0ff73..0x0ff98` | Writes reply byte/timestamp/handler status and sends reply via `0x020d6`. Does **not** call `0x10173(0)` or `0x0012e`. |
| Unbalanced double `GATE(1, 0)` | `0x10173` has no guard flag | Runs hold path again and increments `DMEM[0x09e4]` a second time. |

Therefore host-side enforcement (`m40_memclk_script::encode` rejecting unbalanced `Hold`/`Release` or scripts ending while held) is necessary, and any future live script must also avoid faulting opcodes and forbidden registers (`0x10a250`).

---

## 5. Verified vs Unknown / Unproven

**Verified directly from `inputs/gm20x.fw` (PMU LS image `0x0114_3790`):**
- `op::GATE` (`0x20`) checks `imm0 & 0xff`: nonzero = hold (`0x10177`), zero = release (`0x101d7`); `imm1` is unused.
- `0x07e0` (`BAR0 0x10a7e0`) sets and `0x07e4` (`BAR0 0x10a7e4`) clears bit 2 (`0x04`) of `0x07c4` (`BAR0 0x10a7c4`), matching `0x0cc0f`, `0x0cc53`, and `0x10d75`.
- `0x00134 -> 0x00a08` disables IRQs and increments `DMEM[0x09e4]`; `0x0012e -> 0x00a1b` decrements `DMEM[0x09e4]` and re-enables IRQs when it reaches `0`.
- Neither `END`, `POLL` timeout, loop exhaustion, fault halts, nor the SEQ RPC handler un-pause memory or call `exit_critical`.
- `0x101c4` uses `iowrs I[0x7e0], 4` while `0x101de` uses `st.w [0x1410a7e4], 4` (observed directly; reason not investigated).
- No references to `0x07c0` / `0x10a7c0` exist in the unpacked PMU LS code or DMEM.

**Not proven from this firmware image alone:**
- Exact NVIDIA header register names for `BAR0 0x001620`, `BAR0 0x0026f0`, `BAR0 0x10a7e0`, `BAR0 0x10a7e4`, and `BAR0 0x10a7c4` (only their observed read/write/handshake effects are stated above).
- Runtime contents of `DMEM[0x1598 + 0x14]` and `DMEM[0x1598 + 0x38]` on the Tesla M40 (both are `0` in the static image).
- Runtime behavior on the actual M40 GPU (not tested; host-only static analysis).
- Whether `GATE(1, 0)` vs `GATE(0, 0)` alone explains why the 2026-12-06 CPU recording timed out on `0x110974..0x115974` (not proven; that recording ran from the CPU without the PMU).
