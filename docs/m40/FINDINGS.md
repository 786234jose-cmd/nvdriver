# Tesla M40: what was wrong and how it was fixed

Register meanings come from disassembling NVIDIA 580.196.07, the card's VBIOS tables, register snapshots under NVIDIA's
driver, and tests on the card. "Confirmed" below means it was seen on the card.

## Confirmed fixes

| Problem | Cause | Fix |
|---|---|---|
| Core clock halved in up to 85% of the writing time (about 40 tok/s) | GPIO 6 (`0x00d628`) was left low. NVIDIA drives it high at every performance level. With it low, the board alarm on GPIO 9 fired and the hardware divided the core clock by two | `gm200_gpio6=2` writes `0x00d638=0x2000`, then `0x00d628=0x3000`, then the latch `0x00d604=1`. Same build and clocks: 96.1 to 60.1 ms per step, alarm 0% |
| Memory would not train at 3004 MHz | The GDDR5 checksum setup (MR4, `0x10f33c`) from NVIDIA's load step was missing, so all 12 memory partitions failed training | Added before the switch; works even at boot voltage |
| Bandwidth stuck below NVIDIA's | A clock floor in the VBIOS performance table was read as the ceiling, so the crossbar, L2 and system PLLs stayed off | `gm200_p0_hub=1` (1002.9 / 979.8 / 1025.2 MHz) and `gm200_hub2=1` |
| Slow access across large memory ranges | Page tables lived in system RAM and used small pages | 64 KiB pages and page tables in video memory: 52 to 110 GB/s on a 16 GiB scattered read |
| Page tables spilled to system RAM | The reserved area silently fell back to an 8 MiB pool | 32 and 48 MiB pools; `legacy_internal_vram_mb=80` gives 0 bytes spilled |
| High idle power | No clock gating | `gm200_cg=4 gm200_elcg=1`: about 94 to 68 W idle at full clocks |
| Error handling wrote the wrong registers | Maxwell used Volta offsets, which also produced false Xid 13 / 48 messages | Maxwell-specific exception clearing |
| Two code paths moved the same memory window (`0x1700`) at once | Different locks | One lock per device |
| A hung GPU could freeze the host | The driver kept touching a card that no longer answered | Detects the hang or the lost card, then blocks all access and bus mastering |
| Clock gating registers were zeroed on unload | Old values were not saved | Saved at start and restored in reverse order |

**Order matters for GPIO 6.** The latch `0x00d604` applies every pending GPIO change. Writing it before setting
`0x00d638=0x2000` also drove GPIO 10 high, and the machine crashed.

## Open

1. **980 MHz L2 clock with 3505 MHz memory stalls.** The graphics engine stops on long prompts, sometimes with the card dropping off
   the bus. At 864 MHz the same test passed 60 of 60. NVIDIA's driver runs 980.53 MHz without trouble, so this is a difference in this
   driver, not a limit of the card. It still fails with NVIDIA's exact L2 clock setting (`0x137024=0x00012e13`), with matching
   `0x17e244`, `0x100c80` and debug buffer settings, with clock gating off, and with the crossbar and system clocks at their low speed.
2. **Adaptive clocking.** NVIDIA runs the core PLL at a 911.25 MHz base and lifts it to about 1113 MHz. An unpublished build now does this
   on the card: with `0x137010=0x40001321` the measured core clock rose from 931 to 1087 MHz. It did not fix the stall above
   ([log](results/l2-980-adaptive-clock-STALLED.log)), and it was slower than the fixed clock. The published `gm200_napll=1` is the older,
   incomplete version.
3. **Power sensor errors.** The PMU sometimes stops answering sensor reads shortly before a stall or freeze. It is not known
   whether that is a cause or a symptom.
4. **No board power limit is enforced by default.** `gm200_pwr_cap=1` exists but is not validated. Short peaks of 254-257 W were
   seen in the memory and math tests against a 250 W rating.
5. **Review fixes not yet run on the card.** An empty netlist region 6 is refused, a failed memory-window restore blocks that window
   until the next open repairs it, the engine reset is checked by readback, and copy-engine runlists 4 and 5 are preempted at
   shutdown. They pass the offline tests only. `bar1_bringup.rs` and `pmu_bringup.rs` still use the window without this check.
6. On removal, two PCI steps (`pci_disable_device` and the wait for pending transactions) still touch a GPU that was cut off after a hang.

## Safety notes

- Keep the voltage at the VBIOS value (`0x50`, 1.0996 V) and the hardware alarms on.
- Do not poll INA3221 register `0x0f`. Reading it clears the alarm latch.
- Do not read the card's I2C bus from Linux (`/dev/i2c-*`) while NVIDIA's driver is loaded. It took the card off the bus and
  froze the host here.
- A passing memory test does not prove an overclock. Compare the output text hashes too.

## Detailed notes

[Memory clock sequence](../m40-mclk-builder.md) · [core clock](../m40-core-clock.md) ·
[VBIOS cross-check](../m40-vbios-crosscheck.md) · PMU pause direction ([a](../m40-gate-polarity-a.md),
[b](../m40-gate-polarity-b.md)) · [stock register snapshot](../m40-stock-snapshot.md) ·
[code review](../m40-adversarial-review.md). These are dated working notes; where they differ, this page is newer.
