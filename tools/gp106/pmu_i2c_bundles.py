#!/usr/bin/env python3
"""GP106 (chip HAL 0x20) LS PMU I2C bundle selection in the original CPU harness.

The Pascal LS PMU board-power session needs the ACR HS/unload images, the PMU
LS image and boot loader, and the SEC2 boot loader. This runs the 580.178.04
binders for GP106 and asserts the getter slots return the same bundles the
`gp104-runtime.fw` container carries, and measures the PMU super-surface size
with `_nv052179rm` for chip word 0x20. No GPU access.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_gpu_memory_placement_binary as o  # noqa: E402


def canonical(address):
    return address - o.BASES['.rodata'] + 0x111d660


EXPECTED = {
    'acr_hs': ('FALCON', 0x1f0, '_nv016888rm', 0x1143150),
    'acr_unload_image': ('FALCON', 0x2d0, '_nv016852rm', 0x11413c0),
    'acr_unload_signatures': ('FALCON', 0x2e0, '_nv016843rm', 0x11410e8),
    'pmu_ls': ('PMUOBJ', 0x318, '_nv052098rm', 0x1143768),
    'pmu_boot_loader': ('PMUOBJ', 0x370, '_nv052066rm', 0x11432e0),
    'pmu_ls_signature': ('PMUOBJ', 0x378, '_nv052124rm', 0x114b120),
    'sec2_boot_loader': ('SEC2', 0x3a0, '_nv055663rm', 0x11401d8),
}


def main():
    o.TEMPLATE = o.build_template(0x20, 0x136000a1, 0x136a1000)
    o.reset(dict(registers={}, registry={}, sizes={}))
    o.call('_nv005947rm', o.FALCON, o.CHIP, o.RM)
    o.call('_nv006035rm', o.PMUOBJ, o.CHIP, o.RM)
    sec2 = o.allocate(0x2000)
    for binder in ('_nv006010rm', '_nv006011rm'):
        o.call(binder, sec2, o.CHIP, o.RM)

    sizes = o.allocate(16)
    assert o.status(o.call('_nv052179rm', o.GPU, sizes, sizes + 8)) == 0
    super_surface_bytes = o.q(sizes)
    super_surface_second = o.q(sizes + 8)
    assert super_surface_bytes == 0x207a00, hex(super_surface_bytes)
    assert super_surface_second == 0x207a00, hex(super_surface_second)

    objects = {'FALCON': o.FALCON, 'PMUOBJ': o.PMUOBJ, 'SEC2': sec2}
    result = {}
    for name, (label, slot, getter, bundle) in EXPECTED.items():
        base = objects[label]
        assert o.function_at(o.q(base + slot)) == getter, (name, hex(o.q(base + slot)))
        got = canonical(o.call(o.q(base + slot), base))
        assert got == bundle, (name, hex(got), hex(bundle))
        result[name] = {'object': label, 'slot': hex(slot), 'getter': getter,
                        'bundle': f'{bundle:#x}'}

    report = {
        'original_sha256': o.DIGEST,
        'evidence': 'E: original binders and getters under Unicorn',
        'chip_hal': '0x20',
        'boot0': '0x136000a1',
        'pmu_super_surface_bytes': f'0x{super_surface_bytes:x}',
        'bundles': result,
        'scope': 'LS PMU I2C data-selection path for GP106; no GPU access',
    }
    output = Path('target/gp106-reports/gp106-pmu-i2c-bundles.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print('GP106 PMU I2C bundles:', ', '.join(f'{k}={v["bundle"]}' for k, v in result.items()))


if __name__ == '__main__':
    main()
