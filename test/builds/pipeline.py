"""
Automated multi-node MATCH verification pipeline.

Scores every MATCH cluster node in a build against a golden reference, twice: once fed
golden inputs (isolating the node's own error) and once fed whatever the graph actually
computes upstream (showing accumulated error). Direction-agnostic -- forward and backward
graphs use this same file unchanged.

Run it from inside a build directory, which is where it looks for `codegen/`, `models/`
and the Makefile:

    cd test/builds/last_build_imcls_fw && python pipeline.py
    python pipeline.py --mode isolated
    python pipeline.py --plots

There is no --build-dir flag; `main()` defaults to the directory holding this script, so
the supported way to target another build is to copy the script into it. From Python,
`main("/path/to/build")` also works.

Nothing is hardcoded per model: the model name is the first non-`*_golden_cpu` directory
under `codegen/`, and node specs (ids, L1 offsets, element counts, which producer feeds
each input) are parsed out of the generated `<model>_graph.c` / `<model>_graph.h`.

Phases
------
  #   --mode    operation                                      log
  --  --------  ---------------------------------------------  --------------
  1   both      reference tensors from the golden CPU model,   -
                emitted as C headers; no simulation
  2   isolated  golden inputs; per-node error in isolation     run_golden.log
  3   normal    real upstream inputs; accumulated error        run_actual.log
  3b  normal    per-node cycles; part of 3                     run_timing.log
  3c  normal    end-to-end graph cycles; part of 3             run_e2e.log

Each simulating phase sets the four generated-code switches explicitly, so a measurement
depends neither on the preceding phase nor on the debug= / profile= values written at
codegen:

  phase  DUMP_MAIN_TENSORS  USE_GOLDEN_INPUT_FOR_MAIN  GRAPH_DEBUG  GRAPH_PROFILE
  -----  -----------------  -------------------------  -----------  -------------
  2      1                  1                          1            0
  3      1                  0                          1            0
  3b     0                  0                          0            1
  3c     0                  0                          0            0

DUMP delimits each tensor with [MAIN_x_INPUT_y_START]; GRAPH_DEBUG adds the per-node
checksum line. Both are parsed from the logs and both execute inside the perf-counter
window, so 3b disables them, enables GRAPH_PROFILE and keeps -ffp-contract commented out
in the build's Makefile; it is the source of the per-node cycle counts (node_cycles.txt).

3b's windows miss the time between nodes, so 3c turns all four switches off and puts one
window around the graph, from after load_files to the profile summary; it is the source
of reports/e2e_cycles.txt. The per-node stats prints and the perf counters inside
offloaded nodes are fixed at codegen; run_models.py removes both.

On exit the build's Makefile and <model>_graph.c / .h are rewritten from snapshots taken
before phase 2, restoring the state codegen produced. --keep-patches retains the
configuration of the last phase that ran (3c in normal mode) instead.

Outputs per invocation
----------------------
A plain invocation simulates and writes data/ and the text reports; --plots simulates
nothing and renders heatmaps from data already on disk. All files are written in place.

  file                                                mode      run  --plots
  --------------------------------------------------  --------  ---  -------
  data/golden/ tensors                                both      ON   OFF
  codegen/<model>/include/golden_main_*_input*.h      both      ON   OFF
  reports/*/golden/ PNGs                              both      OFF  ON
  data/golden_match/ tensors + output_diff            isolated  ON   OFF
  run_golden.log                                      isolated  ON   OFF
  reports/absolute/golden_match_checksum_summary.txt  isolated  ON   OFF
  reports/*/golden_match_error_summary.txt            isolated  ON   OFF
  reports/*/golden_match/ PNGs                        isolated  OFF  ON
  data/actual/ tensors + input/output diffs           normal    ON   OFF
  run_actual.log, run_timing.log                      normal    ON   OFF
  reports/absolute/actual_checksum_summary.txt        normal    ON   OFF
  reports/*/actual_error_summary.txt                  normal    ON   OFF
  reports/node_cycles.txt                             normal    ON   OFF
  reports/*/actual/ PNGs                              normal    OFF  ON

Outputs
-------
data/
  golden/main_{X}_node_{Y}/         input0_golden, input1_golden, output_golden,
                                    param_{C}_golden           -- each as .bin, .npy, .txt
  golden_match/main_{X}_node_{Y}/   output_golden_match, output_diff
  actual/main_{X}_node_{Y}/         input0_actual, input1_actual, output_actual,
                                    input0_diff, input1_diff, output_diff

reports/
  absolute/
    golden/main_{X}_node_{Y}/       input0/ input1/ output/ param_{C}/
    golden_match/main_{X}_node_{Y}/ output/ output_difference/ param_{C}/
    actual/main_{X}_node_{Y}/       input0/ input1/ output/ output_difference/ param_{C}/
    golden_match_checksum_summary.txt   On-device checksum check, golden-input run
    actual_checksum_summary.txt         On-device checksum check, actual-input run
    golden_match_error_summary.txt      Max / mean / sum / RMS abs error per node
    actual_error_summary.txt
  relative/
    golden_match/main_{X}_node_{Y}/ output_difference/
    actual/main_{X}_node_{Y}/       input0/ input1/ output/ output_difference/
    golden_match_error_summary.txt      Same table in relative % terms
    actual_error_summary.txt
  node_cycles.txt                   Per-node cycles, from the dumps-off timing run (3b)

Relative heatmaps are produced whenever heatmaps are produced at all; there is no flag to
select them separately.

Also written, outside data/ and reports/:
  run_golden.log, run_actual.log, run_timing.log      full `make all run` output
  codegen/<model>/include/golden_main_*_input*.h      phase 1 headers

Caveat on the cycle counts
--------------------------
`reports/node_cycles.txt` comes only from phase 3b, which forces four things in the
generated code before building:

  DUMP_MAIN_TENSORS             0   tensor dumps off
  USE_GOLDEN_INPUT_FOR_MAIN     0   real upstream inputs
  __<model>_GRAPH_DEBUG__       0   graph node trace and mode banner off  (debug=False)
  __<model>_GRAPH_PROFILE__     1   timestamps and the Node/Cycle table   (profile=True)

The first three are host-side printfs that sit between the start and end timestamps around
each node call, so each one left on inflates that node's count; the fourth is what produces
the table at all. Phases 2 and 3 deliberately run with the dumps and the debug prints ON --
that is how output is attributed to a node -- which is why no cycle report is ever derived
from `run_golden.log` or `run_actual.log`.

-ffp-contract=on stays commented out in every phase. It breaks bit-comparison with the
golden CPU tensors, because fusing mul+add into fmadd changes the last bits -- and it is
also slower here: an A/B on the kws forward graph measured 8,549,434 cycles with it off
against 9,248,553 with it on (+8.18%), the MATCH cluster nodes taking the worst of it
(main_0 229,582 -> 309,405, main_2 210,252 -> 336,157). 3b sets it rather than assuming,
so a Makefile left with the flag on cannot quietly inflate the cycle report. Only the copy
in this build directory is touched -- never the shared
targets/pulp_config_lib/Makefile.pulp_open it came from -- and it is written back in a
finally, so a failed build cannot leave it changed.

One source of inflation this script cannot patch: the per-node "[HOST] Node ... cycles"
block that node.c compiles into each generated node fn, guarded only by `target.print_fn`.
It is fixed at codegen time, so it has to be switched off when the model is compiled --
`silent_nodes()` in test/test_odl.py clears print_fn for every target. Phase 3b greps the
generated sources and warns if a build still carries them.

A run interrupted mid-phase skips the restores and leaves the generated code at that
phase's values -- dumps possibly enabled. Re-running the pipeline fixes it, since every
phase sets all four switches itself.
"""

import os
import re
import sys
import json
import argparse
import subprocess
# pyrefly: ignore [missing-import]
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

def parse_nodes_spec_from_c_graph(graph_c_path, graph_h_path, model_name):
    with open(graph_c_path) as f:
        c_lines = f.readlines()

    with open(graph_h_path) as f:
        h_content = f.read()

    node_bytes = {}
    pattern_bytes = rf'__{model_name}_GRAPH_{model_name}_node_(\d+)_BYTES__\s+(\d+)'
    for m in re.finditer(pattern_bytes, h_content):
        node_bytes[int(m.group(1))] = int(m.group(2)) // 4

    # Authoritative element count per MATCH-node input, taken from the emitted dump loop
    # ("for (int i = 0; i < N; ++i)") and, as a fallback, from the golden memcpy length.
    # This is the size the device actually reads, so it is what a golden array must match.
    c_content = "".join(c_lines)
    main_input_elems = {}
    for m in re.finditer(r'printf\("\[MAIN_(\d+)_INPUT_(\d+)_START\]\\n"\);\s*\n\s*float\*\s*\w+\s*=\s*[^;]+;\s*\n\s*for\s*\(int i = 0; i < (\d+);', c_content):
        main_input_elems[(int(m.group(1)), int(m.group(2)))] = int(m.group(3))
    for m in re.finditer(r'memcpy\([^,]+,\s*golden_main_(\d+)_input(\d+),\s*(\d+)\)', c_content):
        main_input_elems.setdefault((int(m.group(1)), int(m.group(2))), int(m.group(3)) // 4)

    mem_producers = {}
    current_node_num = None
    nodes_spec = []

    for i, line in enumerate(c_lines):
        m_node = re.search(rf'Running (?:TVM|MATCH) node {model_name}_node_(\d+)', line)
        if m_node:
            current_node_num = int(m_node.group(1))

        m_out = re.search(r'match_float_checksum_check\(match_mem \+ (\d+)', line)
        if m_out and current_node_num is not None:
            offset = int(m_out.group(1))
            mem_producers[offset] = current_node_num

        m_ram = re.search(r'pulp_memcpy_from_ram\(match_mem \+ (\d+),\s*([a-zA-Z0-9_]+)_ext_pt', line)
        if m_ram:
            offset = int(m_ram.group(1))
            ext_var = m_ram.group(2)
            mem_producers[offset] = ('ext', ext_var)

        m_main = re.search(rf'tvmgen_{model_name}_match_main_(\d+)', line)
        if m_main and 'if(' in line:
            main_id = int(m_main.group(1))
            node_id = current_node_num

            args = []
            for j in range(1, 6):
                if ')' in c_lines[i+j] or 'return' in c_lines[i+j]:
                    break
                arg_str = c_lines[i+j].strip().lstrip(',')
                if 'match_mem' in arg_str:
                    off_val = int(re.search(r'match_mem \+ (\d+)', arg_str).group(1))
                    args.append(off_val)

            def input_len(inp_idx, producer):
                # Prefer what the generated C actually reads; node_bytes only covers producers
                # that are themselves graph nodes, never external inputs.
                if (main_id, inp_idx) in main_input_elems:
                    return main_input_elems[(main_id, inp_idx)]
                if isinstance(producer, tuple):
                    return 0
                return node_bytes.get(producer, 0)

            if len(args) == 2:
                in0_off, out_off = args[0], args[1]
                in0_node = mem_producers.get(in0_off, None)
                out_len = node_bytes.get(node_id, 0)
                nodes_spec.append({
                    'main_id': main_id, 'node_id': node_id,
                    'in0_node': in0_node, 'in0_off': in0_off, 'in0_len': input_len(0, in0_node),
                    'in1_node': None, 'in1_off': None, 'in1_len': None,
                    'out_off': out_off, 'out_len': out_len
                })
            elif len(args) == 3:
                in0_off, in1_off, out_off = args[0], args[1], args[2]
                in0_node = mem_producers.get(in0_off, None)
                in1_node = mem_producers.get(in1_off, None)
                out_len = node_bytes.get(node_id, 0)
                nodes_spec.append({
                    'main_id': main_id, 'node_id': node_id,
                    'in0_node': in0_node, 'in0_off': in0_off, 'in0_len': input_len(0, in0_node),
                    'in1_node': in1_node, 'in1_off': in1_off, 'in1_len': input_len(1, in1_node),
                    'out_off': out_off, 'out_len': out_len
                })

    return sorted(nodes_spec, key=lambda x: x['main_id'])

def load_golden_index(base_dir, model_name):
    """Load golden/golden_index.json emitted by the MATCH graph runtime.

    Maps every graph node to the reference dump of its output tensor. Required because a
    node's output tensor is named "<model>_node_<id>_out" only when the node is NOT a graph
    head; heads are renamed "<model>_out_<head_idx>", and the head index has nothing to do
    with the node id. Forward graphs expose many intermediate activations as heads, so the
    filename cannot be derived from the node id there.
    """
    idx_path = os.path.join(base_dir, f"models/{model_name}/golden/golden_index.json")
    if not os.path.exists(idx_path):
        print(f"[WARN] {os.path.relpath(idx_path, base_dir)} not found -- falling back to filename")
        print(f"[WARN] inference, which is only reliable when no MATCH-node input is a graph head.")
        print(f"[WARN] Rebuild the model to emit the index.")
        return None
    with open(idx_path) as f:
        index = json.load(f)
    n_nodes = len(index.get("by_node", {}))
    n_dumps = len(index.get("by_tensor", {}))
    print(f"[GOLDEN INDEX] Loaded {n_nodes} node entries / {n_dumps} reference dumps.")
    return index


def resolve_golden_dump(base_dir, model_name, producer, golden_index):
    """Resolve a producer (node id, or ('ext', var)) to (path, elems) of its reference dump.

    Returns (None, None) when no reference exists. Never guesses across naming families:
    a wrong-but-existing file is worse than no file, because it silently poisons the
    comparison instead of failing.
    """
    if producer is None:
        return None, None

    if isinstance(producer, tuple) and producer[0] == "ext":
        tensor_name = producer[1]
        if golden_index:
            entry = golden_index.get("by_tensor", {}).get(tensor_name)
            if entry and entry.get("file"):
                path = os.path.join(base_dir, f"models/{model_name}/{entry['dir']}/{entry['file']}")
                if os.path.exists(path):
                    return path, entry.get("elems")
        for sub in ("parameters", "golden"):
            path = os.path.join(base_dir, f"models/{model_name}/{sub}/{model_name}_{tensor_name}_data.hex")
            if os.path.exists(path):
                return path, None
        return None, None

    if golden_index:
        entry = golden_index.get("by_node", {}).get(f"{model_name}_node_{producer}")
        if entry is None:
            return None, None
        if not entry.get("file"):
            return None, None
        path = os.path.join(base_dir, f"models/{model_name}/{entry['dir']}/{entry['file']}")
        return (path, entry.get("elems")) if os.path.exists(path) else (None, None)

    # Legacy fallback for builds predating golden_index.json. Only the "<model>_node_<id>_out"
    # family is checked: matching "<model>_out_<id>" here would silently pick an unrelated
    # tensor that merely shares the integer.
    path = os.path.join(base_dir,
                        f"models/{model_name}/golden/{model_name}_{model_name}_node_{producer}_out_data.hex")
    return (path, None) if os.path.exists(path) else (None, None)


def write_golden_headers_for_batch(base_dir, nodes_spec, active_specs, model_name):
    """Emit golden headers with real arrays for active_specs and AVAILABLE=0 for all other nodes."""
    inc_dir = os.path.join(base_dir, f"codegen/{model_name}/include")
    active_mids = {s['main_id'] for s in active_specs}
    for spec in nodes_spec:
        mid, nid = spec['main_id'], spec['node_id']
        ndir = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}")
        inp_indices = [0] + ([1] if spec['in1_node'] is not None else [])
        for inp_idx in inp_indices:
            npy_path = os.path.join(ndir, f"input{inp_idx}_golden.npy")
            if mid in active_mids and os.path.exists(npy_path):
                write_golden_header(inc_dir, mid, inp_idx, np.load(npy_path))
            else:
                write_golden_header(inc_dir, mid, inp_idx, None)


def write_golden_header(inc_dir, mid, inp_idx, values):
    """Emit golden_main_<mid>_input<idx>.h.

    Always written, even when no reference data exists, so the generated graph.c keeps
    compiling: __GOLDEN_MAIN_<mid>_INPUT<idx>_AVAILABLE__ tells the C side whether to use it.
    """
    guard = f"__GOLDEN_MAIN_{mid}_INPUT{inp_idx}_H__"
    avail = f"__GOLDEN_MAIN_{mid}_INPUT{inp_idx}_AVAILABLE__"
    sym = f"golden_main_{mid}_input{inp_idx}"
    path = os.path.join(inc_dir, f"{sym}.h")
    with open(path, "w") as f:
        f.write(f"#ifndef {guard}\n#define {guard}\n\n")
        if values is None:
            f.write(f"// No reference dump available for this tensor -- runtime value is kept.\n")
            f.write(f"#define {avail} 0\n")
        else:
            f.write(f"#define {avail} 1\n\n")
            f.write(f"static const float {sym}[{values.size}] = {{\n")
            for val in values.flatten():
                f.write(f"    {val:.8e}f,\n")
            f.write("};\n")
        f.write(f"\n#endif\n")
    return path


def auto_shape(arr):
    n = arr.size
    shapes_to_try = []
    if n == 2304: shapes_to_try.append((16, 16, 3, 3))
    if n == 432: shapes_to_try.append((16, 1, 9, 3))
    if n % 16 == 0:
        spatial = n // 16
        side = int(np.sqrt(spatial))
        if side * side == spatial:
            shapes_to_try.append((16, 1, side, side))
        shapes_to_try.append((16, spatial))
    
    for s in shapes_to_try:
        try:
            return arr.reshape(s).shape
        except ValueError:
            pass
    return (n,)

def render_tensor_heatmaps(tensor, title_prefix, save_dir, filename_prefix, cmap='viridis', is_relative=False):
    os.makedirs(save_dir, exist_ok=True)
    shape = tensor.shape
    unit_label = "Relative Error (%)" if is_relative else "Tensor / Difference Value"

    if len(shape) == 4 and shape[2] <= 4 and shape[3] <= 4 and shape[0] == 16 and shape[1] == 16:
        # Kernel 4D output (16, 16, H, W)
        for c in range(16):
            fig, axes = plt.subplots(4, 4, figsize=(11, 11))
            fig.suptitle(f"{title_prefix} - Channel {c:02d}", fontsize=13, fontweight='bold')
            im_ref = None
            for in_c in range(16):
                ax = axes[in_c // 4, in_c % 4]
                k = tensor[c, in_c]
                vmax_val = k.max() if k.max() != k.min() else k.max() + 1e-4
                vmin_val = k.min()
                im = ax.imshow(k, cmap=cmap, aspect='equal', vmin=vmin_val, vmax=vmax_val)
                im_ref = im

                for i in range(k.shape[0]):
                    for j in range(k.shape[1]):
                        val = k[i, j]
                        if is_relative:
                            txt = f"{val:.2f}%" if val > 0.001 else "0%"
                        else:
                            txt = "0" if val == 0 else f"{val:.1e}"
                        norm_val = (val - vmin_val) / (vmax_val - vmin_val) if vmax_val > vmin_val else 0.0
                        text_color = "white" if norm_val > 0.55 else "black" if 'magma_r' in cmap else "black" if norm_val > 0.55 else "white"
                        ax.text(j, i, txt, ha="center", va="center", color=text_color, fontsize=7, fontweight='bold')
                
                ax.set_title(f"In Ch {in_c:02d}", fontsize=8, pad=3)
                ax.set_xticks(range(k.shape[1]))
                ax.set_yticks(range(k.shape[0]))

            fig.tight_layout()
            fig.subplots_adjust(top=0.91, right=0.88)
            cbar_ax = fig.add_axes([0.90, 0.12, 0.025, 0.75])
            cbar = fig.colorbar(im_ref, cax=cbar_ax)
            cbar.set_label(unit_label, fontsize=10, fontweight='bold')
            plt.savefig(os.path.join(save_dir, f"{filename_prefix}_ch_{c:02d}.png"), dpi=110, bbox_inches='tight')
            plt.close(fig)
    else:
        # Spatial 2D or feature map heatmaps
        data = tensor.squeeze()
        if len(data.shape) == 1:
            data = data.reshape((1, -1))

        if len(data.shape) == 2:
            num_ch = min(16, data.shape[0])
            for c in range(num_ch):
                ch_data = data[c]
                n = ch_data.size
                side = int(np.sqrt(n))
                if side * side == n:
                    grid = ch_data.reshape((side, side))
                elif n % 16 == 0 and n > 16:
                    grid = ch_data.reshape((16, n // 16))
                else:
                    grid = ch_data.reshape((1, n))

                fig, ax = plt.subplots(figsize=(7, 6))
                c_max = grid.max()
                c_min = grid.min()
                im = ax.imshow(grid, cmap=cmap, aspect='auto')
                if is_relative:
                    ax.set_title(f"{title_prefix} - Channel {c:02d}\nMax: {c_max:.3f}% | Min: {c_min:.3f}%", fontsize=11, fontweight='bold', pad=10)
                else:
                    ax.set_title(f"{title_prefix} - Channel {c:02d}\nMax: {c_max:.2e} | Min: {c_min:.2e}", fontsize=11, fontweight='bold', pad=10)
                ax.set_xlabel("Width / Dimension Index", fontsize=9)
                ax.set_ylabel("Height / Sub-Channel", fontsize=9)
                ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
                ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.set_label(unit_label, fontsize=9, fontweight='bold')
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"{filename_prefix}_ch_{c:02d}.png"), dpi=110, bbox_inches='tight')
                plt.close(fig)

        elif len(data.shape) == 3:
            num_ch = min(16, data.shape[0])
            for c in range(num_ch):
                fig, ax = plt.subplots(figsize=(7, 6))
                c_max = data[c].max()
                c_min = data[c].min()
                im = ax.imshow(data[c], cmap=cmap, aspect='equal')
                if is_relative:
                    ax.set_title(f"{title_prefix} - Channel {c:02d}\nMax: {c_max:.3f}% | Min: {c_min:.3f}%", fontsize=11, fontweight='bold', pad=10)
                else:
                    ax.set_title(f"{title_prefix} - Channel {c:02d}\nMax: {c_max:.2e} | Min: {c_min:.2e}", fontsize=11, fontweight='bold', pad=10)
                ax.set_xlabel("Spatial Width", fontsize=9)
                ax.set_ylabel("Spatial Height", fontsize=9)
                ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
                ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.set_label(unit_label, fontsize=9, fontweight='bold')
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"{filename_prefix}_ch_{c:02d}.png"), dpi=110, bbox_inches='tight')
                plt.close(fig)

def compute_relative_percent_error(actual, golden, eps=1e-7):
    """Computes relative percentage error: |actual - golden| / (|golden| + eps) * 100%"""
    actual_64 = actual.astype(np.float64)
    golden_64 = golden.astype(np.float64)
    abs_diff = np.abs(actual_64 - golden_64)
    denom = np.abs(golden_64) + eps
    return (abs_diff / denom) * 100.0

def generate_golden_tensors_and_headers(base_dir, nodes_spec, model_name, render_plots=True):
    inc_dir = os.path.join(base_dir, f"codegen/{model_name}/include")

    os.makedirs(inc_dir, exist_ok=True)

    print("==========================================================================")
    print(" GENERATING GOLDEN HEADERS & TENSORS FOR ALL DETECTED CLUSTER NODES     ")
    print("==========================================================================")

    golden_index = load_golden_index(base_dir, model_name)
    missing_inputs = []
    missing_outputs = []

    for spec in nodes_spec:
        mid = spec['main_id']
        nid = spec['node_id']

        node_data_dir = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}")
        node_plot_dir = os.path.join(base_dir, f"reports/absolute/golden/main_{mid}_node_{nid}")
        os.makedirs(node_data_dir, exist_ok=True)
        if render_plots:
            os.makedirs(node_plot_dir, exist_ok=True)

        def load_input(inp_idx, producer, expected_elems):
            """Resolve, validate and persist one golden input; returns the array or None."""
            path, idx_elems = resolve_golden_dump(base_dir, model_name, producer, golden_index)
            if path is None:
                missing_inputs.append((mid, nid, inp_idx, producer))
                print(f"[MISSING] main_{mid} (Node {nid}) input{inp_idx}: no reference dump for "
                      f"producer {producer} -- node will keep its runtime input.")
                write_golden_header(inc_dir, mid, inp_idx, None)
                return None

            raw = np.fromfile(path, dtype=np.float32)

            # The graph.c memcpy length is fixed at codegen time; a shorter array would be read
            # out of bounds on device, so refuse the tensor rather than emit a short header.
            for label, want in (("graph.c", expected_elems), ("golden_index", idx_elems)):
                if want and raw.size != want:
                    missing_inputs.append((mid, nid, inp_idx, producer))
                    print(f"[MISMATCH] main_{mid} (Node {nid}) input{inp_idx}: {os.path.basename(path)} "
                          f"has {raw.size} elems but {label} expects {want} -- refusing to use it.")
                    write_golden_header(inc_dir, mid, inp_idx, None)
                    return None

            arr = raw.reshape(auto_shape(raw))
            arr.tofile(os.path.join(node_data_dir, f"input{inp_idx}_golden.bin"))
            np.save(os.path.join(node_data_dir, f"input{inp_idx}_golden.npy"), arr)
            with open(os.path.join(node_data_dir, f"input{inp_idx}_golden.txt"), "w") as f:
                f.write("\n".join(str(v) for v in arr.flatten()))

            if render_plots:
                render_tensor_heatmaps(arr, f"main_{mid} (Node {nid}) Golden Input {inp_idx}",
                                       os.path.join(node_plot_dir, f"input{inp_idx}"),
                                       f"input{inp_idx}_golden", cmap='viridis')

            write_golden_header(inc_dir, mid, inp_idx, arr)
            return arr

        # 1./2. Golden inputs
        load_input(0, spec['in0_node'], spec.get('in0_len'))
        if spec['in1_node'] is not None:
            load_input(1, spec['in1_node'], spec.get('in1_len'))

        # 3. Golden Output (reference the HW result is compared against)
        out_path, out_elems = resolve_golden_dump(base_dir, model_name, nid, golden_index)
        if out_path is None:
            missing_outputs.append((mid, nid))
            print(f"[MISSING] main_{mid} (Node {nid}): no reference dump for the node output -- "
                  f"this node cannot be scored.")
        else:
            raw_out = np.fromfile(out_path, dtype=np.float32)
            if spec.get('out_len') and raw_out.size != spec['out_len']:
                print(f"[WARN] main_{mid} (Node {nid}) output: {os.path.basename(out_path)} has "
                      f"{raw_out.size} elems but graph.c expects {spec['out_len']}.")
            g_out = raw_out.reshape(auto_shape(raw_out))

            g_out.tofile(os.path.join(node_data_dir, f"output_golden.bin"))
            np.save(os.path.join(node_data_dir, f"output_golden.npy"), g_out)
            with open(os.path.join(node_data_dir, f"output_golden.txt"), "w") as f:
                f.write("\n".join(str(v) for v in g_out.flatten()))

            if render_plots:
                render_tensor_heatmaps(g_out, f"main_{mid} (Node {nid}) Golden Output", os.path.join(node_plot_dir, "output"), "output_golden", cmap='viridis')

        # 4. Load Static Parameters (weights/biases)
        param_dir = os.path.join(base_dir, f"models/{model_name}/parameters")
        if os.path.exists(param_dir):
            for f_name in os.listdir(param_dir):
                m_param = re.match(rf"{model_name}_main_{mid}_const_(\d+)_data\.hex", f_name)
                if m_param:
                    cid = int(m_param.group(1))
                    param_path = os.path.join(param_dir, f_name)
                    raw_param = np.fromfile(param_path, dtype=np.float32)
                    g_param = raw_param.reshape(auto_shape(raw_param))

                    param_data_dir = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}")
                    g_param.tofile(os.path.join(param_data_dir, f"param_{cid}_golden.bin"))
                    np.save(os.path.join(param_data_dir, f"param_{cid}_golden.npy"), g_param)
                    with open(os.path.join(param_data_dir, f"param_{cid}_golden.txt"), "w") as f_out:
                        f_out.write("\n".join(str(v) for v in g_param.flatten()))

                    if render_plots:
                        render_tensor_heatmaps(g_param, f"main_{mid} (Node {nid}) Golden Param {cid}",
                                              os.path.join(base_dir, f"reports/absolute/golden/main_{mid}_node_{nid}/param_{cid}"), f"param_{cid}_golden", cmap='viridis')

    ok_nodes = len(nodes_spec) - len(missing_outputs)
    print(f"[SUCCESS] Golden data & headers generated for {ok_nodes}/{len(nodes_spec)} cluster nodes.")
    if missing_inputs or missing_outputs:
        print("--------------------------------------------------------------------------")
        print(" INCOMPLETE GOLDEN COVERAGE")
        print("--------------------------------------------------------------------------")
        for mid, nid, inp_idx, producer in missing_inputs:
            print(f"  main_{mid} (Node {nid}) input{inp_idx}  <- producer {producer}")
        for mid, nid in missing_outputs:
            print(f"  main_{mid} (Node {nid}) output         <- not scored")
        print(" These tensors have no reference dump in models/<model>/golden/.")
        print(" Affected nodes run on their real runtime inputs instead of golden ones, so their")
        print(" error also reflects upstream error. Everything else is unaffected.")
        print("--------------------------------------------------------------------------")
    return {"missing_inputs": missing_inputs, "missing_outputs": missing_outputs}

def parse_checksum_errors_from_log(log_content):
    """Parse the per-node checksum delta printed by match_float_checksum_check().

    Note this is NOT a relative error despite the wording of the printf: the function returns
    sum(output) - checksum, a signed whole-tensor sum difference. Errors of opposite sign
    cancel, so a near-zero value here does not imply a correct tensor. Use the element-wise
    tables in reports/absolute/ for accuracy.
    """
    pattern = r'\[.*? GRAPH\] (MATCH|TVM) node (\w+) done, relative error between output and checksum by ([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)'
    results = []
    for node_type, node_name, error_str in re.findall(pattern, log_content):
        try:
            delta = float(error_str)
        except ValueError:
            delta = float('nan')
        results.append({'type': node_type, 'name': node_name, 'delta': delta})
    return results


def parse_node_cycles_from_log(log_content):
    """Parse the per-node cycle counts printed by the on-device profiler.

    The device emits a "Node\tCycle" header followed by one "[name]\t<cycles>" line per
    executed node, then a blank line before the "Profiling Mem Transfers Performance"
    block. Names repeat because a fused function is invoked once per graph node, so the
    result is an execution trace in run order, not a set.
    """
    results = []
    lines = log_content.splitlines()
    in_block = False
    for line in lines:
        if re.match(r"^\s*Node\s+Cycle\s*$", line):
            in_block = True
            continue
        if not in_block:
            continue
        m = re.match(r"^\[([^\]]+)\]\s+(\d+)\s*$", line)
        if m:
            results.append({'name': m.group(1), 'cycles': int(m.group(2))})
        else:
            # A blank line or the mem-transfer header closes the block. Keep scanning in
            # case the run printed more than one profiling section.
            in_block = False
    return results


def write_node_cycles_report(base_dir, log_content, filename="node_cycles.txt", subfolder=None, echo=True):
    """Write the per-node execution-cycle table parsed out of a run log."""
    results = parse_node_cycles_from_log(log_content)

    report_dir = os.path.join(base_dir, "reports", subfolder) if subfolder else os.path.join(base_dir, "reports")
    os.makedirs(report_dir, exist_ok=True)
    out_path = os.path.join(report_dir, filename)

    if not results:
        msg = ("NODE EXECUTION CYCLES REPORT\n\n"
               "No profiling data found in the run log. The device prints the 'Node\\tCycle'\n"
               "block only when the profiler is enabled in the build; check that the run\n"
               "actually reached the end of the graph.\n")
        with open(out_path, "w") as f:
            f.write(msg)
        if echo:
            print(f"\n[WARN] no node cycle data in log; wrote placeholder "
                  f"{os.path.relpath(out_path, base_dir)}")
        return results

    total = sum(item['cycles'] for item in results)
    name_w = max([len(item['name']) for item in results] + [len("Node")])

    lines = []
    lines.append("=" * (name_w + 34))
    lines.append("NODE EXECUTION CYCLES REPORT".center(name_w + 34))
    lines.append("=" * (name_w + 34))
    lines.append("")
    lines.append("Cycles measured on-device, in graph execution order. A fused function is")
    lines.append("listed once per invocation, so names repeat.")
    lines.append("")
    lines.append(f"{'Node':<{name_w}s}  {'Cycle':>12s}  {'% Total':>8s}")
    lines.append("-" * (name_w + 24))
    for item in results:
        pct = (100.0 * item['cycles'] / total) if total else 0.0
        lines.append(f"{item['name']:<{name_w}s}  {item['cycles']:>12d}  {pct:>7.2f}%")
    lines.append("-" * (name_w + 24))
    lines.append(f"{'TOTAL':<{name_w}s}  {total:>12d}  {100.0 if total else 0.0:>7.2f}%")
    lines.append("")
    lines.append(f"{len(results)} invocations over {len(set(i['name'] for i in results))} distinct nodes.")

    # Aggregate view: a 250-row trace is hard to read without knowing where the time went.
    agg = {}
    for item in results:
        entry = agg.setdefault(item['name'], {'calls': 0, 'cycles': 0})
        entry['calls'] += 1
        entry['cycles'] += item['cycles']
    lines.append("")
    lines.append("=" * (name_w + 34))
    lines.append("AGGREGATED BY NODE (descending total cycles)".center(name_w + 34))
    lines.append("=" * (name_w + 34))
    lines.append("")
    lines.append(f"{'Node':<{name_w}s}  {'Calls':>6s}  {'Total':>12s}  {'Mean':>12s}  {'% Total':>8s}")
    lines.append("-" * (name_w + 46))
    for name, entry in sorted(agg.items(), key=lambda kv: kv[1]['cycles'], reverse=True):
        pct = (100.0 * entry['cycles'] / total) if total else 0.0
        mean = entry['cycles'] / entry['calls']
        lines.append(f"{name:<{name_w}s}  {entry['calls']:>6d}  {entry['cycles']:>12d}  {mean:>12.1f}  {pct:>7.2f}%")
    lines.append("-" * (name_w + 46))

    report = "\n".join(lines)

    with open(out_path, "w") as f:
        f.write(report)
    if echo:
        print(f"\n[SAVED] {os.path.relpath(out_path, base_dir)} "
              f"({len(results)} invocations, {total} total cycles)")
    return results


def set_graph_debug_defines(graph_h_path, model_name, enable: bool):
    """Force __<model>_GRAPH_DEBUG__ / __<model>_FALLBACK_GRAPH_DEBUG__ to 1 or 0.

    These are what MatchModel(debug=...) renders into <model>_graph.h. They gate the
    "[<model> GRAPH] Running ... node" line and the golden-input mode banner, both of
    which the dump phases need to attribute output to nodes -- and both of which sit in
    the host code around each node call, so the timing phase must have them off.
    """
    if not os.path.exists(graph_h_path):
        return False
    val = "1" if enable else "0"
    with open(graph_h_path) as f:
        h_code = f.read()
    h_code = re.sub(rf"#define\s+__({model_name}_GRAPH_DEBUG__)\s+[01]", rf"#define __\1 {val}", h_code)
    h_code = re.sub(rf"#define\s+__({model_name}_FALLBACK_GRAPH_DEBUG__)\s+[01]", rf"#define __\1 {val}", h_code)
    with open(graph_h_path, "w") as f:
        f.write(h_code)
    state = "Enabled" if enable else "Disabled"
    print(f"[CONFIG] {state} graph debug prints in {os.path.basename(graph_h_path)}")
    return True


def set_graph_profile_defines(graph_h_path, model_name, enable: bool):
    """Force __<model>_GRAPH_PROFILE__ / __<model>_FALLBACK_GRAPH_PROFILE__ to 1 or 0.

    These are MatchModel(profile=..., profile_fallback=...). Without them graph.c takes no
    timestamps and emits no "Node\tCycle" table, so write_node_cycles_report() has nothing
    to parse -- the timing phase forces them on rather than trusting how the build was
    compiled.
    """
    if not os.path.exists(graph_h_path):
        return False
    val = "1" if enable else "0"
    with open(graph_h_path) as f:
        h_code = f.read()
    h_code = re.sub(rf"#define\s+__({model_name}_GRAPH_PROFILE__)\s+[01]", rf"#define __\1 {val}", h_code)
    h_code = re.sub(rf"#define\s+__({model_name}_FALLBACK_GRAPH_PROFILE__)\s+[01]", rf"#define __\1 {val}", h_code)
    with open(graph_h_path, "w") as f:
        f.write(h_code)
    state = "Enabled" if enable else "Disabled"
    print(f"[CONFIG] {state} graph profiling in {os.path.basename(graph_h_path)}")
    return True


# The build directory's own Makefile, copied there from
# targets/pulp_config_lib/Makefile.pulp_open at codegen time. Patching this copy keeps the
# change local to the build being measured: the shared target config is never touched, and
# two builds can be driven at once without stepping on each other.
BUILD_MAKEFILE = "Makefile"

# In pulp-riscv-gcc (GCC 7.1), `-ffp-contract=on` is unsupported and falls back to `off`
# (no FMA contraction), while commenting it out uses GCC's default `-ffp-contract=fast`
# (fuses mul+add into fmadd.s). Phases 2 & 3 keep `-ffp-contract=on` active for bit-exact
# golden comparison; Phases 3b & 3c comment it out for fast FMA timing (matching GAP9/Popen).
# Both Phase 2 and Phase 3b run `make clean all run` so object files are rebuilt whenever the
# flag changes (Phase 3 reuses Phase 2's objects; Phase 3c reuses Phase 3b's objects).
FP_CONTRACT_OFF = "# APP_CFLAGS += -ffp-contract=on"
FP_CONTRACT_ON = "APP_CFLAGS += -ffp-contract=on"


def set_fp_contract_in_makefile(makefile_path, enable: bool):
    """Comment or uncomment the -ffp-contract line. Returns the original text, or None.

    The caller keeps that text and writes it back once the run is done -- restoring bytes
    rather than reverse-patching, so an interrupted phase cannot leave the flag flipped.
    """
    if not os.path.exists(makefile_path):
        print(f"[WARNING] {makefile_path} not found; leaving -ffp-contract as it is")
        return None
    with open(makefile_path) as f:
        original = f.read()
    if enable:
        patched = re.sub(rf"^\s*#\s*{re.escape(FP_CONTRACT_ON)}\s*$", FP_CONTRACT_ON,
                         original, flags=re.M)
    else:
        patched = re.sub(rf"^\s*{re.escape(FP_CONTRACT_ON)}\s*$", FP_CONTRACT_OFF,
                         original, flags=re.M)
    state = "ENABLED" if enable else "DISABLED"
    if patched == original:
        print(f"[CONFIG] -ffp-contract already {state} in {os.path.basename(makefile_path)}")
        return None
    with open(makefile_path, "w") as f:
        f.write(patched)
    print(f"[CONFIG] Set -ffp-contract {state} in {os.path.basename(makefile_path)}")
    return original


def set_e2e_timer_in_c_code(graph_c_path, model_name):
    """Phase 3c: one perf-counter window around the whole graph, nothing nested inside it.

    Starts right after match_<model>_graph_load_files() (constant file loading excluded) and
    stops right before the profile summary, printing "[E2E] graph cycles: N". Only valid when
    GRAPH_PROFILE / FALLBACK_GRAPH_PROFILE are 0: the per-node windows reset the same counter.
    Returns the original text (for restore_file) or None if the anchors are missing.
    """
    with open(graph_c_path) as f:
        original = f.read()
    start_anchor = f"match_{model_name}_graph_load_files(match_mem, match_ext_mem);"
    stop_anchor = f"    #if __{model_name}_FALLBACK_GRAPH_PROFILE__\n    match_{model_name}_graph_profile_summary();"
    if start_anchor not in original or stop_anchor not in original:
        print("[WARNING] E2E anchors not found in graph.c; phase 3c skipped")
        return None
    patched = original.replace(start_anchor, start_anchor + "\n    start_match_perf_counter(); // [E2E]", 1)
    patched = patched.replace(stop_anchor, '    printf("[E2E] graph cycles: %d\\n", (int)stop_match_perf_counter()); // [E2E]\n'
                              + stop_anchor, 1)
    with open(graph_c_path, "w") as f:
        f.write(patched)
    print(f"[CONFIG] Inserted end-to-end perf window in {os.path.basename(graph_c_path)}")
    return original


def restore_file(path, original):
    """Write back the exact bytes a patch helper returned."""
    if original is None:
        return
    with open(path, "w") as f:
        f.write(original)
    print(f"[RESTORE] {os.path.basename(path)}")


def configure_phase(graph_c_path, graph_h_path, model_name, phase,
                    dumps, golden, debug, profile):
    """Set all four generated-code switches for one phase, explicitly, and report them.

    Every phase sets every switch, so what a run measures never depends on what the
    previous phase left behind or on the values MatchModel wrote at codegen.
    """
    print(f"[CONFIG] phase {phase}: DUMP_MAIN_TENSORS={int(dumps)} "
          f"USE_GOLDEN_INPUT_FOR_MAIN={int(golden)} GRAPH_DEBUG={int(debug)} "
          f"GRAPH_PROFILE={int(profile)}")
    set_dump_main_tensors_in_c_code(graph_c_path, enable_dump=dumps)
    set_golden_input_mode_in_c_code(graph_c_path, enable_golden=golden)
    set_graph_debug_defines(graph_h_path, model_name, enable=debug)
    set_graph_profile_defines(graph_h_path, model_name, enable=profile)


def warn_on_node_timing_prints(base_dir, model_name):
    """Warn if the generated node code still carries the per-node "[HOST] Node ..." printfs.

    node.c emits that seven-line stats block inside each generated node fn, guarded only by
    `target.print_fn != ""` -- nothing in graph.h can switch it off, because it is baked in
    at codegen time. It lands inside the perf-counter window, so a build compiled with
    print_fn set reports inflated per-node cycles no matter what this script patches. The
    fix is on the compile side, in test/test_odl.py:

        def silent_nodes(target_cls):
            def build():
                target = target_cls()
                target.print_fn = ""
                return target
            return build

        TEST_TARGET = {"pulp_open": silent_nodes(PulpOpen), ...}
    """
    src_dir = os.path.join(base_dir, "codegen", model_name, "src")
    if not os.path.isdir(src_dir):
        return 0
    hits = []
    for f_name in sorted(os.listdir(src_dir)):
        if not f_name.endswith(".c"):
            continue
        with open(os.path.join(src_dir, f_name), errors="replace") as f:
            if "[HOST] Node " in f.read():
                hits.append(f_name)
    if hits:
        print(f"[WARNING] Per-node timing printfs are compiled into {len(hits)} generated "
              f"source file(s): {', '.join(hits[:4])}{' ...' if len(hits) > 4 else ''}")
        print("          They run inside the perf-counter window, so reports/node_cycles.txt")
        print("          will be inflated. Rebuild with silent_nodes() in test/test_odl.py")
        print("          (target.print_fn = \"\") -- this script cannot patch them out.")
    return len(hits)


def write_checksum_summary(base_dir, log_content, filename="checksum_summary.txt", subfolder="absolute"):
    """Write the per-node checksum-delta table parsed out of a run log."""
    results = parse_checksum_errors_from_log(log_content)

    lines = []
    lines.append("===================================================================================================")
    lines.append("                    HARDWARE CHECKSUM VERIFICATION SUMMARY REPORT                                  ")
    lines.append("===================================================================================================")
    lines.append("")
    lines.append("Checksum Delta = sum(HW output) - sum(golden output), signed, over the whole tensor.")
    lines.append("Element errors of opposite sign cancel, so a small delta does NOT prove the tensor is")
    rel_ref = f"reports/{subfolder}/golden_match_error_summary.txt" if subfolder else "reports/absolute/golden_match_error_summary.txt"
    lines.append(f"correct. See {rel_ref} for element-wise errors.")
    lines.append("")
    lines.append(f"{'Node Name':<30s} | {'Node Type':<10s} | {'Checksum Delta':<25s}")
    lines.append("-" * 75)
    for item in results:
        lines.append(f"{item['name']:<30s} | {item['type']:<10s} | {item['delta']:<25.6e}")
    lines.append("-" * 75)
    lines.append(f"{len(results)} of {len(results)} nodes listed.")
    report = "\n".join(lines)

    report_dir = os.path.join(base_dir, "reports", subfolder) if subfolder else os.path.join(base_dir, "reports")
    os.makedirs(report_dir, exist_ok=True)
    out_path = os.path.join(report_dir, filename)
    with open(out_path, "w") as f:
        f.write(report)
    print("\n" + report)
    print(f"\n[SAVED] {os.path.relpath(out_path, base_dir)}")
    return results


def extract_and_save(content, start_tag, end_tag, bin_path, npy_path, txt_path):
    pattern = rf"{re.escape(start_tag)}\s*(.*?)\s*{re.escape(end_tag)}"
    match = re.search(pattern, content, re.DOTALL)
    if match:
        # The device dumps raw IEEE-754 bits ("0x3f800000"). Decimal lines are still
        # accepted so logs produced before that change keep parsing, but note that a
        # printf("%f") dump is quantised to 6 decimals (~5e-7 absolute) and is not a
        # usable reference for tensors whose values are below ~1.0.
        tokens = [v.strip() for v in match.group(1).strip().splitlines() if v.strip()]
        if tokens and tokens[0].lower().startswith("0x"):
            # tolerate the space padding some minimal printf implementations emit for "%08x"
            words = np.array([int(v.replace(" ", ""), 16) for v in tokens], dtype=np.uint32)
            arr = words.view(np.float32)
        else:
            arr = np.array([float(v) for v in tokens], dtype=np.float32)
        shaped_arr = arr.reshape(auto_shape(arr))
        shaped_arr.tofile(bin_path)
        np.save(npy_path, shaped_arr)
        with open(txt_path, "w") as f:
            f.write("\n".join(str(v) for v in arr.tolist()))
        print(f"[EXTRACTED] Saved {shaped_arr.shape} -> {os.path.basename(bin_path)}")
        return shaped_arr
    else:
        print(f"[WARNING] Could not find marker {start_tag} ... {end_tag} in log content.")
        return None

def set_dump_main_tensors_in_c_code(graph_c_path, enable_dump: bool):
    if not os.path.exists(graph_c_path):
        print(f"[ERROR] Source file not found: {graph_c_path}")
        return
    with open(graph_c_path, "r") as f:
        code = f.read()
    val_str = "1" if enable_dump else "0"
    new_code = re.sub(r"#define\s+DUMP_MAIN_TENSORS\s+[01]",
                      f"#define DUMP_MAIN_TENSORS {val_str}", code)
    with open(graph_c_path, "w") as f:
        f.write(new_code)
    mode_name = "ENABLED (1)" if enable_dump else "DISABLED (0)"
    filename = os.path.basename(graph_c_path)
    print(f"[CONFIG] Set DUMP_MAIN_TENSORS in {filename} to {mode_name}")

def set_golden_input_mode_in_c_code(graph_c_path, enable_golden: bool):
    if not os.path.exists(graph_c_path):
        print(f"[ERROR] Source file not found: {graph_c_path}")
        return
    with open(graph_c_path, "r") as f:
        code = f.read()

    val_str = "1" if enable_golden else "0"
    new_code = re.sub(r"#define\s+USE_GOLDEN_INPUT_FOR_MAIN\s+[01]",
                      f"#define USE_GOLDEN_INPUT_FOR_MAIN {val_str}", code)
    with open(graph_c_path, "w") as f:
        f.write(new_code)
    mode_name = "GOLDEN INPUT MODE (1)" if enable_golden else "ACTUAL CALCULATED MODE (0)"
    filename = os.path.basename(graph_c_path)
    print(f"[CONFIG] Set {filename} to {mode_name}")

def _full_help_epilog():
    """The docstring from "Phases" onward, so `--help` and the module doc cannot drift.

    argparse re-wraps `help=` strings but prints `epilog` verbatim under
    RawDescriptionHelpFormatter, which is what keeps the ON/OFF table aligned.
    """
    doc = __doc__ or ""
    start = doc.find("Phases\n------")
    stop = doc.find("Outputs\n-------")
    body = doc[start:stop].rstrip() if start != -1 and stop != -1 else ""
    invocations = """

Invocations
-----------
Run from inside the build directory; forward and backward graphs use the same pipeline.

  python pipeline.py                        both comparisons + their text reports
  python pipeline.py --plots                the heatmaps for that run
  python pipeline.py --mode isolated        per-node error in isolation
  python pipeline.py --mode normal          accumulated-error run + cycles
  python pipeline.py --plots --mode normal  just that run's heatmaps"""
    return body + invocations

def missing_expected_artifacts(base_dir, nodes_spec, run_isolated, run_normal):
    """List the data dirs and report files a completed run of these modes should have left.

    Used by --plots, which renders from an existing run instead of producing one: a heatmap
    drawn from a half-written data/ is indistinguishable from one drawn from a good run, so
    the precondition is checked up front rather than discovered as absent files per node.
    Returns the missing paths, relative to base_dir, in report order.
    """
    missing = []

    def need_dir(rel):
        full = os.path.join(base_dir, rel)
        if not os.path.isdir(full) or not os.listdir(full):
            missing.append(rel)

    def need_file(rel):
        if not os.path.isfile(os.path.join(base_dir, rel)):
            missing.append(rel)

    for subset, enabled in (("golden", True),
                            ("golden_match", run_isolated),
                            ("actual", run_normal)):
        if not enabled:
            continue
        for spec in nodes_spec:
            need_dir(f"data/{subset}/main_{spec['main_id']}_node_{spec['node_id']}")

    if run_isolated:
        need_file("reports/absolute/golden_match_checksum_summary.txt")
        need_file("reports/absolute/golden_match_error_summary.txt")
        need_file("reports/relative/golden_match_error_summary.txt")
    if run_normal:
        need_file("reports/absolute/actual_checksum_summary.txt")
        need_file("reports/absolute/actual_error_summary.txt")
        need_file("reports/relative/actual_error_summary.txt")
        need_file("reports/node_cycles.txt")

    return missing

def main(base_dir=None):
    """Run the verification pipeline.

    base_dir is the build directory to verify; it defaults to this script's own directory,
    which is correct when the script has been copied into the build (what the run_all_*.sh
    scripts do). pipeline_fw.py passes its own location so it works either way.
    """
    parser = argparse.ArgumentParser(
        description="MATCH Automated Multi-Node Verification & Heatmap Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_full_help_epilog(),
    )
    parser.add_argument(
        "--mode", dest="mode", nargs="+", metavar="M",
        choices=["isolated", "normal"],
        default=["isolated", "normal"],
        help="Comparison runs: isolated, normal (default: both). The reference phase "
             "is not selectable; both comparisons are made against its data."
    )
    parser.add_argument(
        "--keep-patches", dest="keep_patches", action="store_true",
        help="Retain the patched graph.c / graph.h #defines and Makefile flag on exit "
             "instead of restoring them, so the final phase's configuration can be "
             "rebuilt or inspected by hand."
    )
    parser.add_argument(
        "--plots", dest="plots", action="store_true",
        help="Render heatmaps from a completed run instead of simulating. The "
             "required data/ directories and text reports for the selected modes are "
             "checked first; missing artefacts are listed and the script exits 2."
    )

    args = parser.parse_args()

    # The two jobs are disjoint: a run simulates and writes data/ plus the text reports,
    # --plots only renders the heatmaps for a run that already happened.
    gen_plots = args.plots
    simulate = not args.plots

    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(base_dir)
    print(f"[BUILD DIR] {base_dir}")
    codegen_dir = os.path.join(base_dir, "codegen")
    if not os.path.exists(codegen_dir):
        print(f"[ERROR] codegen directory not found in {base_dir}")
        return
    model_dirs = [d for d in os.listdir(codegen_dir) if os.path.isdir(os.path.join(codegen_dir, d)) and not d.endswith("_golden_cpu")]
    if not model_dirs:
        print(f"[ERROR] No model directory found in {codegen_dir}")
        return
    model_name = model_dirs[0]

    graph_c_path = os.path.join(base_dir, f"codegen/{model_name}/src/{model_name}_graph.c")
    graph_h_path = os.path.join(base_dir, f"codegen/{model_name}/include/{model_name}_graph.h")

    # Snapshot the two generated files before any phase patches them, so the exact bytes
    # codegen produced can be written back at the end -- phases set the switches to what
    # they need, and the restore puts MatchModel's own debug/profile values back.
    generated_originals = {}
    for path in (graph_c_path, graph_h_path):
        if os.path.exists(path):
            with open(path) as f:
                generated_originals[path] = f.read()

    nodes_spec = parse_nodes_spec_from_c_graph(graph_c_path, graph_h_path, model_name)
    print(f"[INSPECTED] Discovered {len(nodes_spec)} MATCH cluster nodes dynamically from C source code.")

    selected_modes = {m.strip().lower() for m in args.mode}
    run_isolated = "isolated" in selected_modes
    run_normal = "normal" in selected_modes

    # Phase 1 is not selectable. Phase 2 compiles against its headers and phase 3 diffs
    # against its tensors, so it has to run first either way; regenerating it unconditionally
    # also stops artefacts left over from another model being reused against today's data.
    inc_dir = os.path.join(base_dir, f"codegen/{model_name}/include")

    # --plots renders from a run it did not perform, so every tensor and report that run
    # should have produced has to be there already. Reported in full, once: a per-node
    # discovery would otherwise emit one line per missing file across hundreds of nodes.
    if not simulate:
        missing = missing_expected_artifacts(base_dir, nodes_spec, run_isolated, run_normal)
        if missing:
            print(f"[ERROR] --plots needs a completed run for --mode "
                  f"{' '.join(sorted(selected_modes))}, but {len(missing)} expected "
                  f"artifact(s) are missing:")
            for rel in missing[:20]:
                print(f"[ERROR]   {rel}")
            if len(missing) > 20:
                print(f"[ERROR]   ... and {len(missing) - 20} more")
            print("[ERROR] Run without --plots first to produce them.")
            sys.exit(2)
        print("[REUSE] Expected data and reports are all present; rendering heatmaps only.")

    # Nothing is wiped. Both directories are written in place, so a node's files are
    # overwritten as it is reprocessed and anything not reprocessed survives untouched.
    if not gen_plots:
        print("[NOTE] --plots not given; no heatmaps will be rendered.")

    should_render = gen_plots

    if simulate:
        print("==========================================================================")
        print(" PHASE 1: GENERATING GOLDEN DATA & C HEADERS FOR ALL CLUSTER NODES        ")
        print("==========================================================================")
        generate_golden_tensors_and_headers(base_dir, nodes_spec, model_name, render_plots=should_render)

    if run_isolated and simulate:
        # PHASE 2: GOLDEN INPUT SIMULATION
        print("\n==========================================================================")
        print(" PHASE 2: EXECUTING IN GOLDEN INPUT MODE (USE_GOLDEN_INPUT_FOR_MAIN = 1)")
        print("==========================================================================")
        # Dumps and the checksum prints on (they are how output is attributed to a node),
        # profiling off: no cycle report is derived from this run.
        configure_phase(graph_c_path, graph_h_path, model_name, "2",
                        dumps=True, golden=True, debug=True, profile=False)
        golden_log_path = os.path.join(base_dir, "run_golden.log")
        # Try all cluster nodes in one pass; if L2 overflows at link or runtime, halve the
        # failing batch and retry (recompiling only graph.c) until every node runs cleanly.
        pending = [list(nodes_spec)]
        batch_logs = []
        first_build = True
        headers_rewritten = False
        batch_num = 0
        while pending:
            batch_specs = pending.pop(0)
            if headers_rewritten or len(batch_specs) < len(nodes_spec):
                write_golden_headers_for_batch(base_dir, nodes_spec, batch_specs, model_name)
                os.utime(graph_c_path, None)  # force make to recompile graph.c after header update
                headers_rewritten = True
            make_cmd = "make clean all run" if first_build else "make all run"
            first_build = False
            res = subprocess.run(make_cmd, shell=True, cwd=base_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
            batch_failed = (
                res.returncode != 0
                or "allocation failed" in res.stdout.lower()
                or not all(f"[NODE_{s['node_id']}_OUTPUT_START]" in res.stdout for s in batch_specs)
            )
            if batch_failed and len(batch_specs) > 1:
                mid_split = len(batch_specs) // 2
                print(f"[PHASE 2] Batch of {len(batch_specs)} nodes failed (rc={res.returncode}, L2 link/heap overflow); "
                      f"splitting into {mid_split} + {len(batch_specs) - mid_split} and retrying.")
                pending = [batch_specs[:mid_split], batch_specs[mid_split:]] + pending
                continue
            batch_num += 1
            batch_logs.append(res.stdout)
            if headers_rewritten:
                mids_str = ",".join(str(s['main_id']) for s in batch_specs)
                print(f"[PHASE 2] Batch {batch_num} done ({len(batch_specs)} nodes: main_{{{mids_str}}}, rc={res.returncode})")
            if res.returncode != 0:
                print(f"[ERROR] '{make_cmd}' exited {res.returncode}. See {os.path.relpath(golden_log_path, base_dir)}")
                for line in res.stdout.splitlines():
                    if "error:" in line.lower() or "size_check" in line:
                        print(f"        {line.strip()}")

            for spec in batch_specs:
                mid = spec['main_id']
                nid = spec['node_id']
                gm_out_dir = os.path.join(base_dir, f"data/golden_match/main_{mid}_node_{nid}")
                os.makedirs(gm_out_dir, exist_ok=True)
                gm_out = extract_and_save(res.stdout, f"[NODE_{nid}_OUTPUT_START]", f"[NODE_{nid}_OUTPUT_END]",
                                          os.path.join(gm_out_dir, f"output_golden_match.bin"),
                                          os.path.join(gm_out_dir, f"output_golden_match.npy"),
                                          os.path.join(gm_out_dir, f"output_golden_match.txt"))
                g_out_path = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}/output_golden.npy")
                if gm_out is not None and not os.path.exists(g_out_path):
                    print(f"[SKIP] main_{mid} (Node {nid}): no golden output reference, cannot score.")
                elif gm_out is not None:
                    g_out = np.load(g_out_path)
                    if g_out.shape != gm_out.shape and g_out.size == gm_out.size:
                        g_out = g_out.reshape(gm_out.shape)
                    gm_diff = np.abs(gm_out - g_out)
                    gm_diff.tofile(os.path.join(gm_out_dir, f"output_diff.bin"))
                    np.save(os.path.join(gm_out_dir, f"output_diff.npy"), gm_diff)
                    with open(os.path.join(gm_out_dir, f"output_diff.txt"), "w") as f:
                        f.write("\n".join(str(v) for v in gm_diff.flatten()))
                    if should_render:
                        render_tensor_heatmaps(gm_diff, f"main_{mid} (Node {nid}) Output Difference (|Golden Match HW - Golden|)",
                                              os.path.join(base_dir, f"reports/absolute/golden_match/main_{mid}_node_{nid}/output_difference"), "output_diff", cmap='magma_r')
                        p_diff = compute_relative_percent_error(gm_out, g_out)
                        render_tensor_heatmaps(p_diff, f"main_{mid} (Node {nid}) Output Relative Error (%)",
                                              os.path.join(base_dir, f"reports/relative/golden_match/main_{mid}_node_{nid}/output_difference"), "output_rel_diff", cmap='magma_r', is_relative=True)
                        render_tensor_heatmaps(gm_out, f"main_{mid} (Node {nid}) Golden Match Output",
                                              os.path.join(base_dir, f"reports/absolute/golden_match/main_{mid}_node_{nid}/output"), "output_golden_match", cmap='viridis')
                    
                        # Plot static parameters (weights/biases)
                        param_gold_dir = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}")
                        if os.path.exists(param_gold_dir):
                            for f_name in os.listdir(param_gold_dir):
                                m_p = re.match(r"param_(\d+)_golden\.npy", f_name)
                                if m_p:
                                    cid = int(m_p.group(1))
                                    g_param = np.load(os.path.join(param_gold_dir, f_name))
                                    render_tensor_heatmaps(g_param, f"main_{mid} (Node {nid}) Golden Match Param {cid}",
                                                          os.path.join(base_dir, f"reports/absolute/golden_match/main_{mid}_node_{nid}/param_{cid}"), f"param_{cid}_golden_match", cmap='viridis')

        with open(golden_log_path, "w") as f:
            f.write(batch_logs[0] if batch_logs else "")
        write_checksum_summary(base_dir, batch_logs[0] if batch_logs else "", filename="golden_match_checksum_summary.txt", subfolder="absolute")
    if run_normal and simulate:
        # PHASE 3: ACTUAL CALCULATED SIMULATION
        print("\n==========================================================================")
        print(" PHASE 3: EXECUTING IN ACTUAL CALCULATED MODE (USE_GOLDEN_INPUT_FOR_MAIN = 0)")
        print("==========================================================================")
        # Same as phase 2 but with the real upstream inputs.
        configure_phase(graph_c_path, graph_h_path, model_name, "3",
                        dumps=True, golden=False, debug=True, profile=False)
        actual_log_path = os.path.join(base_dir, "run_actual.log")
        res_act = subprocess.run("make all run", shell=True, cwd=base_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
        with open(actual_log_path, "w") as f:
            f.write(res_act.stdout)
        if res_act.returncode != 0:
            print(f"[ERROR] 'make all run' exited {res_act.returncode}. See {os.path.relpath(actual_log_path, base_dir)}")
        write_checksum_summary(base_dir, res_act.stdout, filename="actual_checksum_summary.txt", subfolder="absolute")

        for spec in nodes_spec:
            mid = spec['main_id']
            nid = spec['node_id']
            act_dir = os.path.join(base_dir, f"data/actual/main_{mid}_node_{nid}")
            os.makedirs(act_dir, exist_ok=True)

            act_in0 = extract_and_save(res_act.stdout, f"[MAIN_{mid}_INPUT_0_START]", f"[MAIN_{mid}_INPUT_0_END]",
                                       os.path.join(act_dir, f"input0_actual.bin"),
                                       os.path.join(act_dir, f"input0_actual.npy"),
                                       os.path.join(act_dir, f"input0_actual.txt"))
            if act_in0 is not None:
                g_in0_path = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}/input0_golden.npy")
                if os.path.exists(g_in0_path):
                    g_in0 = np.load(g_in0_path)
                    if g_in0.shape != act_in0.shape:
                        if g_in0.size == act_in0.size:
                            g_in0 = g_in0.reshape(act_in0.shape)
                        else:
                            print(f"[WARN] Skipping input0 diff for main_{mid} (Node {nid}) due to shape mismatch: act {act_in0.shape} vs golden {g_in0.shape}")
                            g_in0 = None
                    if g_in0 is not None:
                        in0_diff = np.abs(act_in0 - g_in0)
                        in0_diff.tofile(os.path.join(act_dir, f"input0_diff.bin"))
                        np.save(os.path.join(act_dir, f"input0_diff.npy"), in0_diff)
                        with open(os.path.join(act_dir, f"input0_diff.txt"), "w") as f:
                            f.write("\n".join(str(v) for v in in0_diff.flatten()))
                        if should_render:
                            render_tensor_heatmaps(act_in0, f"main_{mid} (Node {nid}) Actual Input 0",
                                                  os.path.join(base_dir, f"reports/absolute/actual/main_{mid}_node_{nid}/input0"), "input0_actual", cmap='viridis')
                            p_in0_diff = compute_relative_percent_error(act_in0, g_in0)
                            render_tensor_heatmaps(p_in0_diff, f"main_{mid} (Node {nid}) Input 0 Relative Error (%)",
                                                  os.path.join(base_dir, f"reports/relative/actual/main_{mid}_node_{nid}/input0"), "input0_rel_diff", cmap='magma_r', is_relative=True)

            if spec['in1_node'] is not None:
                act_in1 = extract_and_save(res_act.stdout, f"[MAIN_{mid}_INPUT_1_START]", f"[MAIN_{mid}_INPUT_1_END]",
                                           os.path.join(act_dir, f"input1_actual.bin"),
                                           os.path.join(act_dir, f"input1_actual.npy"),
                                           os.path.join(act_dir, f"input1_actual.txt"))
                if act_in1 is not None:
                    g_in1_path = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}/input1_golden.npy")
                    if os.path.exists(g_in1_path):
                        g_in1 = np.load(g_in1_path)
                        if g_in1.shape != act_in1.shape:
                            if g_in1.size == act_in1.size:
                                g_in1 = g_in1.reshape(act_in1.shape)
                            else:
                                print(f"[WARN] Skipping input1 diff for main_{mid} (Node {nid}) due to shape mismatch: act {act_in1.shape} vs golden {g_in1.shape}")
                                g_in1 = None
                        if g_in1 is not None:
                            in1_diff = np.abs(act_in1 - g_in1)
                            in1_diff.tofile(os.path.join(act_dir, f"input1_diff.bin"))
                            np.save(os.path.join(act_dir, f"input1_diff.npy"), in1_diff)
                            with open(os.path.join(act_dir, f"input1_diff.txt"), "w") as f:
                                f.write("\n".join(str(v) for v in in1_diff.flatten()))
                            if should_render:
                                render_tensor_heatmaps(act_in1, f"main_{mid} (Node {nid}) Actual Input 1",
                                                      os.path.join(base_dir, f"reports/absolute/actual/main_{mid}_node_{nid}/input1"), "input1_actual", cmap='viridis')
                                p_in1_diff = compute_relative_percent_error(act_in1, g_in1)
                                render_tensor_heatmaps(p_in1_diff, f"main_{mid} (Node {nid}) Input 1 Relative Error (%)",
                                                      os.path.join(base_dir, f"reports/relative/actual/main_{mid}_node_{nid}/input1"), "input1_rel_diff", cmap='magma_r', is_relative=True)

            act_out = extract_and_save(res_act.stdout, f"[NODE_{nid}_OUTPUT_START]", f"[NODE_{nid}_OUTPUT_END]",
                                       os.path.join(act_dir, f"output_actual.bin"),
                                       os.path.join(act_dir, f"output_actual.npy"),
                                       os.path.join(act_dir, f"output_actual.txt"))
            g_out_path = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}/output_golden.npy")
            if act_out is not None and not os.path.exists(g_out_path):
                print(f"[SKIP] main_{mid} (Node {nid}): no golden output reference, cannot score.")
            elif act_out is not None:
                g_out = np.load(g_out_path)
                if g_out.shape != act_out.shape and g_out.size == act_out.size:
                    g_out = g_out.reshape(act_out.shape)
                out_diff = np.abs(act_out - g_out)
                out_diff.tofile(os.path.join(act_dir, f"output_diff.bin"))
                np.save(os.path.join(act_dir, f"output_diff.npy"), out_diff)
                with open(os.path.join(act_dir, f"output_diff.txt"), "w") as f:
                    f.write("\n".join(str(v) for v in out_diff.flatten()))
                if should_render:
                    render_tensor_heatmaps(out_diff, f"main_{mid} (Node {nid}) Output Difference (|Actual HW - Golden|)",
                                          os.path.join(base_dir, f"reports/absolute/actual/main_{mid}_node_{nid}/output_difference"), "output_diff", cmap='magma_r')
                    p_out_diff = compute_relative_percent_error(act_out, g_out)
                    render_tensor_heatmaps(p_out_diff, f"main_{mid} (Node {nid}) Output Relative Error (%)",
                                          os.path.join(base_dir, f"reports/relative/actual/main_{mid}_node_{nid}/output_difference"), "output_rel_diff", cmap='magma_r', is_relative=True)
                    render_tensor_heatmaps(act_out, f"main_{mid} (Node {nid}) Actual Output",
                                          os.path.join(base_dir, f"reports/absolute/actual/main_{mid}_node_{nid}/output"), "output_actual", cmap='viridis')
            
            # Plot actual static parameters (weights/biases) to reports/absolute/actual
            if should_render:
                param_gold_dir = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}")
                if os.path.exists(param_gold_dir):
                    for f_name in os.listdir(param_gold_dir):
                        m_p = re.match(r"param_(\d+)_golden\.npy", f_name)
                        if m_p:
                            cid = int(m_p.group(1))
                            g_param = np.load(os.path.join(param_gold_dir, f_name))
                            render_tensor_heatmaps(g_param, f"main_{mid} (Node {nid}) Actual Param {cid}",
                                                  os.path.join(base_dir, f"reports/absolute/actual/main_{mid}_node_{nid}/param_{cid}"), f"param_{cid}_actual", cmap='viridis')

    # PHASE 3b: TIMING RUN -- the only source of cycle counts.
    # Phases 2 and 3 run with DUMP_MAIN_TENSORS = 1, which puts thousands of printfs inside
    # every node's perf-counter window (~800 GVSoC cycles each) and inflates each node by one
    # to two orders of magnitude. Cycles therefore come from one dedicated run with the dumps
    # off and real inputs -- the same configuration a plain `make run` uses.
    if run_normal and simulate:
        print("\n==========================================================================")
        print(" PHASE 3b: TIMING RUN (dumps 0, golden 0, debug 0, profile 1)")
        print("==========================================================================")
        # Everything that prints is off: each printf in phases 2 and 3 sits inside a node's
        # perf-counter window. Profiling on is what produces the table parsed into
        # reports/node_cycles.txt.
        configure_phase(graph_c_path, graph_h_path, model_name, "3b",
                        dumps=False, golden=False, debug=False, profile=True)
        warn_on_node_timing_prints(base_dir, model_name)
        makefile_path = os.path.join(base_dir, BUILD_MAKEFILE)
        makefile_original = set_fp_contract_in_makefile(makefile_path, enable=False)
        timing_log_path = os.path.join(base_dir, "run_timing.log")
        try:
            res_tim = subprocess.run("make clean all run", shell=True, cwd=base_dir, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, errors='replace')
        finally:
            # Leave the build directory as it was found -- put the flag back even if the
            # build or the simulation fails.
            if args.keep_patches:
                print(f"[PATCH] --keep-patches: leaving -ffp-contract commented out as "
                      f"phase 3b set it in {os.path.basename(makefile_path)}")
            else:
                restore_file(makefile_path, makefile_original)
        with open(timing_log_path, "w") as f:
            f.write(res_tim.stdout)
        if res_tim.returncode != 0:
            print(f"[ERROR] 'make clean all run' exited {res_tim.returncode}. "
                  f"See {os.path.relpath(timing_log_path, base_dir)}")
        write_node_cycles_report(base_dir, res_tim.stdout, filename="node_cycles.txt")

    # PHASE 3c: END-TO-END TIMING RUN -- everything off (no dumps, no checksums, no per-node
    # perf windows), a single perf window around the graph. Source of reports/e2e_cycles.txt.
    if run_normal and simulate:
        print("\n==========================================================================")
        print(" PHASE 3c: END-TO-END TIMING RUN (dumps 0, golden 0, debug 0, profile 0)")
        print("==========================================================================")
        configure_phase(graph_c_path, graph_h_path, model_name, "3c",
                        dumps=False, golden=False, debug=False, profile=False)
        makefile_path = os.path.join(base_dir, BUILD_MAKEFILE)
        makefile_original = set_fp_contract_in_makefile(makefile_path, enable=False)
        graph_c_original = set_e2e_timer_in_c_code(graph_c_path, model_name)
        e2e_log_path = os.path.join(base_dir, "run_e2e.log")
        try:
            res_e2e = subprocess.run("make all run", shell=True, cwd=base_dir, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, errors='replace')
        finally:
            restore_file(makefile_path, makefile_original)
            restore_file(graph_c_path, graph_c_original)
        with open(e2e_log_path, "w") as f:
            f.write(res_e2e.stdout)
        if res_e2e.returncode != 0:
            print(f"[ERROR] 'make all run' exited {res_e2e.returncode}. See {os.path.relpath(e2e_log_path, base_dir)}")
        m_e2e = re.findall(r"\[E2E\] graph cycles: (-?\d+)", res_e2e.stdout)
        os.makedirs(os.path.join(base_dir, "reports"), exist_ok=True)
        with open(os.path.join(base_dir, "reports", "e2e_cycles.txt"), "w") as f:
            f.write(f"{m_e2e[-1] if m_e2e else 'NOT FOUND'}\n")
        print(f"[E2E] end-to-end graph cycles: {m_e2e[-1] if m_e2e else 'NOT FOUND'}")

    # Not a phase of its own: this is what a run writes once its phases have filled data/.
    if simulate:
        print("\n==========================================================================")
        print(" GENERATING PER-NODE & MASTER ERROR SUMMARY REPORTS                       ")
        print("==========================================================================")

    if not simulate and gen_plots:
        print("[PLOTS ONLY] Rendering heatmaps for all saved tensors...")
        for spec in nodes_spec:
            mid = spec['main_id']
            nid = spec['node_id']

            # Golden plots
            g_in0_f = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}/input0_golden.npy")
            if os.path.exists(g_in0_f):
                render_tensor_heatmaps(np.load(g_in0_f), f"main_{mid} (Node {nid}) Golden Input 0",
                                      os.path.join(base_dir, f"reports/absolute/golden/main_{mid}_node_{nid}/input0"), "input0_golden", cmap='viridis')

            g_in1_f = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}/input1_golden.npy")
            if os.path.exists(g_in1_f):
                render_tensor_heatmaps(np.load(g_in1_f), f"main_{mid} (Node {nid}) Golden Input 1",
                                      os.path.join(base_dir, f"reports/absolute/golden/main_{mid}_node_{nid}/input1"), "input1_golden", cmap='viridis')

            g_out_f = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}/output_golden.npy")
            if os.path.exists(g_out_f):
                render_tensor_heatmaps(np.load(g_out_f), f"main_{mid} (Node {nid}) Golden Output",
                                      os.path.join(base_dir, f"reports/absolute/golden/main_{mid}_node_{nid}/output"), "output_golden", cmap='viridis')

            # Render golden static parameters (weights/biases)
            param_gold_dir = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}")
            if os.path.exists(param_gold_dir):
                for f_name in os.listdir(param_gold_dir):
                    m_p = re.match(r"param_(\d+)_golden\.npy", f_name)
                    if m_p:
                        cid = int(m_p.group(1))
                        g_param = np.load(os.path.join(param_gold_dir, f_name))
                        render_tensor_heatmaps(g_param, f"main_{mid} (Node {nid}) Golden Param {cid}",
                                              os.path.join(base_dir, f"reports/absolute/golden/main_{mid}_node_{nid}/param_{cid}"), f"param_{cid}_golden", cmap='viridis')

            # Golden Match Difference Plots
            gm_out_f = os.path.join(base_dir, f"data/golden_match/main_{mid}_node_{nid}/output_golden_match.npy")
            gm_diff_f = os.path.join(base_dir, f"data/golden_match/main_{mid}_node_{nid}/output_diff.npy")
            if os.path.exists(gm_diff_f):
                render_tensor_heatmaps(np.load(gm_diff_f), f"main_{mid} (Node {nid}) Output Difference (|Golden Match HW - Golden|)",
                                      os.path.join(base_dir, f"reports/absolute/golden_match/main_{mid}_node_{nid}/output_difference"), "output_diff", cmap='magma_r')
                if os.path.exists(gm_out_f) and os.path.exists(g_out_f):
                    p_diff = compute_relative_percent_error(np.load(gm_out_f), np.load(g_out_f))
                    render_tensor_heatmaps(p_diff, f"main_{mid} (Node {nid}) Output Relative Error (%)",
                                          os.path.join(base_dir, f"reports/relative/golden_match/main_{mid}_node_{nid}/output_difference"), "output_rel_diff", cmap='magma_r', is_relative=True)
                
                # Render absolute output
                if os.path.exists(gm_out_f):
                    render_tensor_heatmaps(np.load(gm_out_f), f"main_{mid} (Node {nid}) Golden Match Output",
                                          os.path.join(base_dir, f"reports/absolute/golden_match/main_{mid}_node_{nid}/output"), "output_golden_match", cmap='viridis')

                # Render golden_match static parameters (weights/biases)
                if os.path.exists(param_gold_dir):
                    for f_name in os.listdir(param_gold_dir):
                        m_p = re.match(r"param_(\d+)_golden\.npy", f_name)
                        if m_p:
                            cid = int(m_p.group(1))
                            g_param = np.load(os.path.join(param_gold_dir, f_name))
                            render_tensor_heatmaps(g_param, f"main_{mid} (Node {nid}) Golden Match Param {cid}",
                                                  os.path.join(base_dir, f"reports/absolute/golden_match/main_{mid}_node_{nid}/param_{cid}"), f"param_{cid}_golden_match", cmap='viridis')
                            # Also save it to reports/absolute/actual
                            render_tensor_heatmaps(g_param, f"main_{mid} (Node {nid}) Actual Param {cid}",
                                                  os.path.join(base_dir, f"reports/absolute/actual/main_{mid}_node_{nid}/param_{cid}"), f"param_{cid}_actual", cmap='viridis')

            # Render actual absolute and relative outputs and inputs from saved data
            act_in0_f = os.path.join(base_dir, f"data/actual/main_{mid}_node_{nid}/input0_actual.npy")
            if os.path.exists(act_in0_f):
                act_in0_val = np.load(act_in0_f)
                render_tensor_heatmaps(act_in0_val, f"main_{mid} (Node {nid}) Actual Input 0",
                                      os.path.join(base_dir, f"reports/absolute/actual/main_{mid}_node_{nid}/input0"), "input0_actual", cmap='viridis')
                if os.path.exists(g_in0_f):
                    p_in0_diff = compute_relative_percent_error(act_in0_val, np.load(g_in0_f))
                    render_tensor_heatmaps(p_in0_diff, f"main_{mid} (Node {nid}) Input 0 Relative Error (%)",
                                          os.path.join(base_dir, f"reports/relative/actual/main_{mid}_node_{nid}/input0"), "input0_rel_diff", cmap='magma_r', is_relative=True)

            act_in1_f = os.path.join(base_dir, f"data/actual/main_{mid}_node_{nid}/input1_actual.npy")
            if os.path.exists(act_in1_f):
                act_in1_val = np.load(act_in1_f)
                render_tensor_heatmaps(act_in1_val, f"main_{mid} (Node {nid}) Actual Input 1",
                                      os.path.join(base_dir, f"reports/absolute/actual/main_{mid}_node_{nid}/input1"), "input1_actual", cmap='viridis')
                g_in1_f = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}/input1_golden.npy")
                if os.path.exists(g_in1_f):
                    p_in1_diff = compute_relative_percent_error(act_in1_val, np.load(g_in1_f))
                    render_tensor_heatmaps(p_in1_diff, f"main_{mid} (Node {nid}) Input 1 Relative Error (%)",
                                          os.path.join(base_dir, f"reports/relative/actual/main_{mid}_node_{nid}/input1"), "input1_rel_diff", cmap='magma_r', is_relative=True)

            act_out_f = os.path.join(base_dir, f"data/actual/main_{mid}_node_{nid}/output_actual.npy")
            if os.path.exists(act_out_f):
                act_out_val = np.load(act_out_f)
                render_tensor_heatmaps(act_out_val, f"main_{mid} (Node {nid}) Actual Output",
                                      os.path.join(base_dir, f"reports/absolute/actual/main_{mid}_node_{nid}/output"), "output_actual", cmap='viridis')
                if os.path.exists(g_out_f):
                    p_out_diff = compute_relative_percent_error(act_out_val, np.load(g_out_f))
                    render_tensor_heatmaps(p_out_diff, f"main_{mid} (Node {nid}) Output Relative Error (%)",
                                          os.path.join(base_dir, f"reports/relative/actual/main_{mid}_node_{nid}/output"), "output_rel_diff", cmap='magma_r', is_relative=True)

    # The error tables describe the data a run just produced, so only a run writes them:
    # --plots renders heatmaps and nothing else. (Historically "phase 4"; it is not a
    # phase of --mode and has no flag of its own.)
    if simulate:
        header_fmt = f"{'Cluster Node':<15} | {'Node ID':<10} | {'Max Abs Error':<16} | {'Mean Abs Error':<16} | {'Total Sum Error':<16} | {'RMS Error':<16}"
        header_rel_fmt = f"{'Cluster Node':<15} | {'Node ID':<10} | {'Max Rel Error %':<16} | {'Mean Rel Error %':<16} | {'Total Sum Rel %':<16} | {'RMS Rel %':<16}"

        # 1. GOLDEN MATCH MASTER REPORT
        gm_summary = []
        gm_summary.append("===================================================================================================")
        gm_summary.append("             GOLDEN MATCH HW EXECUTION ERROR SUMMARY REPORT (|Golden Match HW - Golden|)           ")
        gm_summary.append("===================================================================================================\n")
        gm_summary.append(header_fmt)
        gm_summary.append("-" * 105)

        gm_rel_summary = []
        gm_rel_summary.append("===================================================================================================")
        gm_rel_summary.append("          GOLDEN MATCH HW EXECUTION RELATIVE ERROR SUMMARY REPORT (Relative % Error)               ")
        gm_rel_summary.append("===================================================================================================\n")
        gm_rel_summary.append(header_rel_fmt)
        gm_rel_summary.append("-" * 105)

        for spec in nodes_spec:
            mid = spec['main_id']
            nid = spec['node_id']

            g_out_f = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}/output_golden.npy")
            gm_out_f = os.path.join(base_dir, f"data/golden_match/main_{mid}_node_{nid}/output_golden_match.npy")

            if os.path.exists(g_out_f) and os.path.exists(gm_out_f):
                g_o = np.load(g_out_f)
                gm_o = np.load(gm_out_f)
                diff = np.abs(gm_o.astype(np.float64) - g_o.astype(np.float64))

                c_max = diff.max()
                c_mean = diff.mean()
                c_sum = diff.sum()
                c_rms = np.sqrt(np.mean(diff**2))

                gm_summary.append(f"main_{mid:<10d} | Node {nid:<5d} | {c_max:<16.6e} | {c_mean:<16.6e} | {c_sum:<16.6e} | {c_rms:<16.6e}")

                rel_diff = compute_relative_percent_error(gm_o, g_o)
                cr_max = rel_diff.max()
                cr_mean = rel_diff.mean()
                cr_sum = rel_diff.sum()
                cr_rms = np.sqrt(np.mean(rel_diff.astype(np.float64)**2))

                gm_rel_summary.append(f"main_{mid:<10d} | Node {nid:<5d} | {cr_max:<16.6e} | {cr_mean:<16.6e} | {cr_sum:<16.6e} | {cr_rms:<16.6e}")

        gm_summary.append("-" * 105)
        gm_rel_summary.append("-" * 105)
        gm_report_text = "\n".join(gm_summary)
        gm_rel_report_text = "\n".join(gm_rel_summary)

        # 2. ACTUAL CALCULATED MASTER REPORT
        act_summary = []
        act_summary.append("===================================================================================================")
        act_summary.append("            ACTUAL CALCULATED HW EXECUTION ERROR SUMMARY REPORT (|Actual HW - Golden|)            ")
        act_summary.append("===================================================================================================\n")
        act_summary.append(header_fmt)
        act_summary.append("-" * 105)

        act_rel_summary = []
        act_rel_summary.append("===================================================================================================")
        act_rel_summary.append("         ACTUAL CALCULATED HW EXECUTION RELATIVE ERROR SUMMARY REPORT (Relative % Error)           ")
        act_rel_summary.append("===================================================================================================\n")
        act_rel_summary.append(header_rel_fmt)
        act_rel_summary.append("-" * 105)

        for spec in nodes_spec:
            mid = spec['main_id']
            nid = spec['node_id']

            g_out_f = os.path.join(base_dir, f"data/golden/main_{mid}_node_{nid}/output_golden.npy")
            a_out_f = os.path.join(base_dir, f"data/actual/main_{mid}_node_{nid}/output_actual.npy")

            if os.path.exists(g_out_f) and os.path.exists(a_out_f):
                g_o = np.load(g_out_f)
                a_o = np.load(a_out_f)
                diff = np.abs(a_o - g_o)

                c_max = diff.max()
                c_mean = diff.mean()
                c_sum = diff.sum()
                c_rms = np.sqrt(np.mean(diff**2))

                act_summary.append(f"main_{mid:<10d} | Node {nid:<5d} | {c_max:<16.6e} | {c_mean:<16.6e} | {c_sum:<16.6e} | {c_rms:<16.6e}")

                rel_diff = compute_relative_percent_error(a_o, g_o)
                cr_max = rel_diff.max()
                cr_mean = rel_diff.mean()
                cr_sum = rel_diff.sum()
                cr_rms = np.sqrt(np.mean(rel_diff**2))

                act_rel_summary.append(f"main_{mid:<10d} | Node {nid:<5d} | {cr_max:<16.6e} | {cr_mean:<16.6e} | {cr_sum:<16.6e} | {cr_rms:<16.6e}")

        act_summary.append("-" * 105)
        act_rel_summary.append("-" * 105)
        act_report_text = "\n".join(act_summary)
        act_rel_report_text = "\n".join(act_rel_summary)

        if run_isolated:
            print(gm_report_text)
            print("\n" + gm_rel_report_text)
            os.makedirs(os.path.join(base_dir, "reports/absolute"), exist_ok=True)
            os.makedirs(os.path.join(base_dir, "reports/relative"), exist_ok=True)
            with open(os.path.join(base_dir, "reports/absolute/golden_match_error_summary.txt"), "w") as f:
                f.write(gm_report_text)
            with open(os.path.join(base_dir, "reports/relative/golden_match_error_summary.txt"), "w") as f:
                f.write(gm_rel_report_text)

        if run_normal:
            print("\n" + act_report_text)
            print("\n" + act_rel_report_text)
            os.makedirs(os.path.join(base_dir, "reports/absolute"), exist_ok=True)
            os.makedirs(os.path.join(base_dir, "reports/relative"), exist_ok=True)
            with open(os.path.join(base_dir, "reports/absolute/actual_error_summary.txt"), "w") as f:
                f.write(act_report_text)
            with open(os.path.join(base_dir, "reports/relative/actual_error_summary.txt"), "w") as f:
                f.write(act_rel_report_text)

    if simulate:
        if args.keep_patches:
            print("[PATCH] --keep-patches: leaving the generated code as the last phase set "
                  "it (DUMP_MAIN_TENSORS=0 USE_GOLDEN_INPUT_FOR_MAIN=0 GRAPH_DEBUG=0 "
                  "GRAPH_PROFILE=1)")
        else:
            for path, original in generated_originals.items():
                restore_file(path, original)

    sys.stdout.flush()
    print("\n==========================================================================")
    print(" [SUCCESS] DUAL-EXECUTION AUTOMATED PIPELINE COMPLETED SUCCESSFULLY!        ")
    print("==========================================================================")
    sys.stdout.flush()

if __name__ == "__main__":
    main()
