#!/usr/bin/env bash
# Module-scoped offline checks; never load/unload a module or open a GPU node.
set -euo pipefail
cd "$(dirname "$0")/../.."

AREAS="memory legacy layout regions heap-inputs acr wpr sec2 hs-wpr upload launch run unmap control inputs tlb pf-cpu pte-policy bar2 mclk"

case "${1:-}" in
    all)
        # Every area in turn, for tools/validate_all.sh. Exit 2 (SKIP there) when the
        # oracle prerequisites are absent; any area that fails is exit 1.
        # The interpreter default is the top-level Makefile's.
        if [ -z "${REA_PYTHON:-}" ] && [ -x "$HOME/.local/opt/rea-python/bin/python" ]; then
            REA_PYTHON="$HOME/.local/opt/rea-python/bin/python"
        fi
        export REA_PYTHON="${REA_PYTHON:-python3}"
        if ! "$REA_PYTHON" -c 'import unicorn, elftools' >/dev/null 2>&1; then
            echo "SKIP: $REA_PYTHON cannot import Unicorn and pyelftools (set REA_PYTHON to run)" >&2
            exit 2
        fi
        if ! binary=$("$REA_PYTHON" -c 'import sys; sys.path.insert(0, "tools"); from _binary_path import resolve_580_binary; p = resolve_580_binary(); print(p); sys.exit(0 if p.is_file() else 1)'); then
            echo "SKIP: reference 580.178.04 object not found at ${binary:-<unresolved>} (set NV_RS_580_BINARY to run)" >&2
            exit 2
        fi
        missing=""
        for area in $AREAS; do
            echo "== gp106 $area"
            status=0
            bash tools/gp106/check.sh "$area" || status=$?
            if [ "$status" -eq 2 ]; then
                # Child exit 2 means an oracle prerequisite is absent (SKIP in validate_all).
                echo "SKIP: gp106 $area prerequisites missing" >&2
                # mclk alone runs another release's object (580.196.07): without it the areas of the
                # 580.178.04 object still pass, instead of hiding behind a SKIP of the whole step.
                [ "$area" = mclk ] || missing="$missing $area"
                continue
            fi
            if [ "$status" -ne 0 ]; then
                echo "FAIL: gp106 $area" >&2
                exit 1
            fi
        done
        if [ -n "$missing" ]; then
            echo "SKIP: gp106 prerequisites missing for:$missing" >&2
            exit 2
        fi
        ;;
    memory)
        cargo test -p nv-rs-core --lib mmu::vram::
        "${REA_PYTHON:-python3}" tools/check_vram_size_binary.py --check
        ;;
    legacy)
        cargo test -p nv-rs-core --lib gpu::legacy_hal::
        ;;
    layout)
        "${REA_PYTHON:-python3}" tools/gp106/memory_hal.py
        "${REA_PYTHON:-python3}" tools/gp106/memory_placement.py
        "${REA_PYTHON:-python3}" tools/check_gpu_acr_wpr_region_binary.py \
            --chip-hal 0x20 --output-dir target/gp106-memory \
            --report target/gp106-reports/gp106-acr-wpr-region-original.json
        for name in compare_original_gp106_regions_and_heaps \
            compare_original_gp106_hidden_range compare_original_gp106_dram_extra \
            six_gib_layout_separates_user_internal_and_reserved_allocations; do
            NV_RS_GP106_MEMORY_ORACLE=target/gp106-memory \
                cargo test -p nv-rs-core --lib "mmu::gp106::tests::${name}" -- --include-ignored
        done
        NV_RS_ACR_WPR_REGION_ORACLE=target/gp106-memory/original-acr-wpr-region.txt \
            cargo test -p nv-rs-core --lib gpu::acr_wpr_region:: -- --include-ignored
        cargo test -p nv-rs-core --lib mmu::placement::
        ;;
    regions)
        "${REA_PYTHON:-python3}" tools/gp106/regions.py
        "${REA_PYTHON:-python3}" tools/gp106/protected_layout.py
        for name in multi_region_selection console_regions protected_layout; do
            NV_RS_GP106_MEMORY_ORACLE=target/gp106-memory \
                cargo test -p nv-rs-core --lib "compare_original_gp106_${name}" -- --include-ignored
        done
        ;;
    heap-inputs)
        "${REA_PYTHON:-python3}" tools/gp106/heap_sizes.py
        for name in heap_size_producers fault_heap_producer attribute_producer; do
            NV_RS_GP106_MEMORY_ORACLE=target/gp106-memory \
                cargo test -p nv-rs-core --lib "compare_original_gp106_${name}" -- --include-ignored
        done
        ;;
    acr)
        "${REA_PYTHON:-python3}" tools/gp106/acr_firmware.py
        "${REA_PYTHON:-python3}" tools/gp106/pmu_i2c_bundles.py
        NV_RS_GP106_ACR_ORACLE=target/gp106-acr \
            cargo test -p nv-rs-core --lib gpu::gp106_acr:: -- --include-ignored --skip gp106_hs_wpr
        ;;
    wpr)
        "${REA_PYTHON:-python3}" tools/gp106/acr_firmware.py
        "${REA_PYTHON:-python3}" tools/gp106/wpr.py
        cargo test -p nv-rs-core --lib gpu::gp106_wpr:: -- --include-ignored
        ;;
    sec2)
        if [ ! -f target/gp106-acr/layout.bin ]; then
            "${REA_PYTHON:-python3}" tools/gp106/acr_firmware.py
        fi
        "${REA_PYTHON:-python3}" tools/gp106/sec2.py
        "${REA_PYTHON:-python3}" tools/gp106/pte_policy.py
        cargo test -p nv-rs-core --lib mmu::gp106_sec2:: -- --include-ignored
        ;;
    hs-wpr)
        if [ ! -f target/gp106-acr/layout.bin ] ||
           [ ! -f target/gp106-acr/image-0.bin ] ||
           [ ! -f target/gp106-acr/image-1.bin ]; then
            "${REA_PYTHON:-python3}" tools/gp106/acr_firmware.py
        fi
        "${REA_PYTHON:-python3}" tools/gp106/hs_wpr.py
        cargo test -p nv-rs-core --lib gp106_hs_wpr -- --include-ignored
        ;;
    upload)
        "${REA_PYTHON:-python3}" tools/gp106/pramin.py
        cargo test -p nv-rs-core --lib gpu::gp106_upload:: -- --include-ignored
        ;;
    tlb)
        "${REA_PYTHON:-python3}" tools/gp106/sec2_tlb.py
        cargo test -p nv-rs-core --lib gpu::gp106_sec2_tlb:: -- --include-ignored
        ;;
    inputs)
        "${REA_PYTHON:-python3}" tools/gp106/sec2_inputs.py
        cargo test -p nv-rs-core --lib gpu::gp106_sec2_inputs:: -- --include-ignored
        ;;
    pf-cpu)
        "${REA_PYTHON:-python3}" tools/gp106/pf_cpu.py
        cargo test -p nv-rs-core --lib gpu::pf_construct:: -- --include-ignored
        ;;
    unmap)
        "${REA_PYTHON:-python3}" tools/gp106/sec2_unmap.py
        cargo test -p nv-rs-core --lib mmu::gp106_sec2_remove:: -- --include-ignored
        ;;
    run)
        if [ ! -f target/gp106-acr/loader-code.bin ]; then
            "${REA_PYTHON:-python3}" tools/gp106/acr_firmware.py
        fi
        "${REA_PYTHON:-python3}" tools/gp106/sec2_run.py
        cargo test -p nv-rs-core --lib gpu::gp106_sec2_run:: -- --include-ignored --nocapture
        ;;
    control)
        "${REA_PYTHON:-python3}" tools/gp106/sec2_bind.py
        "${REA_PYTHON:-python3}" tools/gp106/sec2_reset.py
        "${REA_PYTHON:-python3}" tools/gp106/sec2_halt.py
        cargo test -p nv-rs-core --lib gpu::gp106_sec2_control:: -- --include-ignored
        ;;
    launch)
        if [ ! -f target/gp106-acr/loader-code.bin ]; then
            "${REA_PYTHON:-python3}" tools/gp106/acr_firmware.py
        fi
        "${REA_PYTHON:-python3}" tools/gp106/sec2_launch.py
        cargo test -p nv-rs-core --lib gpu::gp106_sec2_boot:: -- --include-ignored
        ;;
    bar2)
        "${REA_PYTHON:-python3}" tools/gp106/bar2_setup.py
        NV_RS_GP106_BAR2_ORACLE="${NV_RS_GP106_BAR2_ORACLE:-target/gp106-bar2/original-bar2-setup.txt}" \
            cargo test -p nv-rs-core --lib mmu::bar2_setup:: -- --include-ignored \
                --skip reproduce_physical_v100_transcript \
                --skip compare_original_bar2_setup --nocapture
        cargo test -p nv-rs-core --lib mmu::gp106_bar2_tables::
        ;;
    pte-policy)
        "${REA_PYTHON:-python3}" tools/gp106/pte_policy.py
        cargo test -p nv-rs-core --lib original_gp106_pte_policy -- --include-ignored
        ;;
    mclk)
        "${REA_PYTHON:-python3}" tools/gp106/mclk.py
        ;;
    *)
        echo "Usage: bash tools/gp106/check.sh {all|${AREAS// /|}}" >&2
        echo "Oracle checks require Unicorn, pyelftools and the extracted 580.178.04 object." >&2
        exit 2
        ;;
esac
