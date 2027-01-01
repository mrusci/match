#!/usr/bin/env python3
"""Compile and verify (relay graph, weights) pairs: codegen, then verification + timing.

Takes one or more (relay graph, weights) path pairs -- no hardcoded model names, directions,
or directory lookups. For each pair, it compiles the graph with test_odl.py, moves
builds/last_build to a dedicated directory, and runs pipeline.py inside it to verify
correctness and measure cycles.

Why this script patches sources
-------------------------------
Two of the knobs that matter for clean measurements cannot be flipped after codegen:

  * `target.print_fn` decides, at template-render time, whether node.c emits the seven-line
    "[HOST] Node ... total/compute/load/store cycles" block inside each generated node fn.
    Those lines sit inside the graph-level perf-counter window, so a build compiled with
    print_fn set reports inflated per-node cycles. There is no #define to turn them off
    afterwards -- the only lever is the target object, before test_odl.py renders anything.

  * Everything else (DUMP_MAIN_TENSORS, USE_GOLDEN_INPUT_FOR_MAIN, __*_GRAPH_DEBUG__,
    __*_GRAPH_PROFILE__) is a #define in the generated C, which pipeline.py rewrites
    per phase inside the build directory. Those are not this script's business.

So this script clears print_fn in test/test_odl.py for the duration of the run and restores
the file verbatim on exit -- including on error or Ctrl-C. The restore is a write-back of
the bytes read at startup, not a reverse patch, so an interrupted run cannot leave a
half-edited file behind. Nothing it touches is left modified when it returns.

Invocations
-----------
The arguments are a list of {model, weights} pairs, each a relay graph and its params file:

  python run_models.py {model.relay,weights.txt}
  python run_models.py {fw.relay,w.txt} {bw.relay,w.txt} {loop.relay,w.txt}

The braces are optional -- a bare comma-separated pair, or two plain arguments, work too.

Steps, per pair
---------------
  1  codegen.  test_odl.py --target pulp_open --executor graph writes the C for the graph
     into builds/last_build. This script has test_odl.py patched at that moment, so the
     target is built with print_fn cleared and the generated nodes carry no timing printfs.
     
  2  name the build.  builds/last_build -> builds/last_build_<label>_<exec_mode>, so the
     next pair does not overwrite it. An existing directory of that name is replaced.

  3  stage the pipeline.  Copy pipeline.py into that directory and `make clean`, because it
     runs from inside the build and rebuilds between its own phases.

  4  verify + time.  In that directory:

       python pipeline.py --mode isolated normal

How the label is named
---------------------
The build directory is builds/last_build_<label>_<exec_mode>, and the label is derived from
the graph's path alone -- its parent directory, then its file name with the three known
spellings shortened:

  model_graph_fw.relay  -> fw          .../odl/kws/model_graph_fw.relay -> kws_fw
  model_graph_bw.relay  -> bw          .../odl/vww/model_graph_bw.relay -> vww_bw
  training_loop.relay   -> combined    .../odl/imcls/training_loop.relay -> imcls_combined
  anything else         -> file stem   .../runs/exp3/graph_v2.relay -> exp3_graph_v2

Characters outside [A-Za-z0-9_.-] become underscores. Two pairs whose graphs have the same
parent and file name therefore map to the same directory, and the second overwrites the
first -- give them distinct parent directories or file names to keep both.

See pipeline.py --help for what that writes and for the caveat on the cycle counts.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

MATCH_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILDS_DIR = os.path.join(MATCH_DIR, "test", "builds")
TEST_ODL = os.path.join(MATCH_DIR, "test", "test_odl.py")

DEFAULT_EXEC_MODE = "cluster"

# Injected after the TEST_TARGET dict in test_odl.py. Wrapping the dict values keeps every
# `TEST_TARGET[target_name]()` call site working untouched, and setting print_fn after
# construction is required because MatchTarget.__init__ assigns it as an instance attribute
# (a class attribute would be shadowed).
SILENCE_PATCH = '''
# --- injected by run_models.py; the original file is restored when the run ends ---
def _run_models_silent_nodes(_target_cls):
    def _build():
        _target = _target_cls()
        _target.print_fn = ""
        # no per-node compute/load/store perf counters inside offloaded nodes
        for _em in _target.exec_modules:
            _em.timer_start_fn = ""
            _em.timer_stop_fn = ""
        return _target
    return _build


TEST_TARGET = {_k: _run_models_silent_nodes(_v) for _k, _v in TEST_TARGET.items()}
# --- end run_models.py injection ---
'''


class PatchedFiles:
    """Patch files for the duration of a run, restoring the original bytes on exit."""

    def __init__(self, keep=False):
        self.keep = keep
        self.originals = {}

    def patch(self, path, transform, what):
        """Apply transform(text) -> text to path, remembering the original content."""
        with open(path) as f:
            original = f.read()
        patched = transform(original)
        if patched == original:
            print(f"[PATCH] {os.path.relpath(path, MATCH_DIR)}: {what} already in place")
            return False
        self.originals.setdefault(path, original)
        with open(path, "w") as f:
            f.write(patched)
        print(f"[PATCH] {os.path.relpath(path, MATCH_DIR)}: {what}")
        return True

    def restore(self):
        if self.keep:
            if self.originals:
                print(f"[PATCH] --keep-patches: leaving {len(self.originals)} file(s) patched")
            return
        for path, original in self.originals.items():
            with open(path, "w") as f:
                f.write(original)
            print(f"[RESTORE] {os.path.relpath(path, MATCH_DIR)}")
        self.originals.clear()


def silence_node_prints(code):
    """Wrap TEST_TARGET's classes so every target is built with print_fn cleared."""
    match_dict = re.search(r"^TEST_TARGET\s*=\s*\{.*?^\}\s*$", code, re.S | re.M)
    if not match_dict:
        raise RuntimeError(f"could not find the TEST_TARGET dict in {TEST_ODL}")
    end = match_dict.end()
    return code[:end] + "\n" + SILENCE_PATCH + code[end:]


def build_label(relay_model):
    """Name the build directory after the graph: .../odl/kws/model_graph_fw.relay -> kws_fw."""
    stem = os.path.splitext(os.path.basename(relay_model))[0]
    parent = os.path.basename(os.path.dirname(os.path.abspath(relay_model))) or "model"
    short = {"model_graph_fw": "fw", "model_graph_bw": "bw",
             "training_loop": "combined", f"training_loop_{parent}": "combined"}.get(stem, stem)
    return re.sub(r"[^A-Za-z0-9_.-]", "_", f"{parent}_{short}")


def run(cmd, cwd, env=None, what=""):
    """Run a command, raising on a non-zero exit (the shell script's `set -e`)."""
    print(f"\n$ {' '.join(cmd)}" + (f"   [{what}]" if what else ""))
    result = subprocess.run(cmd, cwd=cwd, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:2])} exited {result.returncode}")


def export_results(build_dir, name, export_dir, report_dir):
    """Save what the final report needs from a finished build, as files; nothing is appended to a report here.

    export_dir (remat/models/<name>/): the final relay as training_loop_<name>_compiled.relay, the per-node
    cycles as training_loop_cost.txt and the per-node memory MATCH allocated as node_sizes.json.
    report_dir: actual.txt, written by pipeline.py (the step's cycles with the L3 transfers excluded, total L2)."""
    cycles_dir = os.path.join(build_dir, "cycles")
    memory_dir = os.path.join(build_dir, "memory")
    relays = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(build_dir, "models"))
              for f in fs if f.endswith(".relay") and dp.endswith("relay")
              and open(os.path.join(dp, f)).readline().startswith("// MATCH final relay")]
    if len(relays) != 1:
        raise RuntimeError(f"expected one final relay under {build_dir}/models, found {relays}")
    if not os.path.isfile(os.path.join(build_dir, "actual.txt")):
        raise RuntimeError(f"{build_dir}/actual.txt was not written by pipeline.py (it needs the step's cycles "
                           "with the L3 transfers excluded)")
    os.makedirs(export_dir, exist_ok=True)
    shutil.copy2(relays[0], os.path.join(export_dir, f"training_loop_{name}_compiled.relay"))
    shutil.copy2(os.path.join(cycles_dir, "node_cycles.txt"), os.path.join(export_dir, "training_loop_cost.txt"))
    shutil.copy2(os.path.join(memory_dir, "node_sizes.json"), os.path.join(export_dir, "node_sizes.json"))
    os.makedirs(report_dir, exist_ok=True)
    shutil.copy2(os.path.join(build_dir, "actual.txt"), os.path.join(report_dir, "actual.txt"))
    print(f"[EXPORT] {name}: {export_dir}, {report_dir}")


def process(relay_model, relay_params, exec_mode, label, export=None, fma=True):
    print("=" * 74)
    print(f" PROCESSING: {label} - MODE: {exec_mode}")
    print(f"   model  {relay_model}")
    print(f"   params {relay_params}")
    print("=" * 74)

    # 1. Compile: test_odl.py is patched at this point, so the generated nodes are silent.
    env = dict(os.environ, MATCH_EXEC_MODE=exec_mode)
    run([sys.executable, "test/test_odl.py", "--target", "pulp_open",
         "--relay_model", relay_model,
         "--relay_params_filename", relay_params,
         "--executor", "graph"], cwd=MATCH_DIR, env=env, what="codegen")

    # 2./3. Move last_build aside under a name that records what it is.
    target_build_dir = os.path.join(BUILDS_DIR, f"last_build_{label}_{exec_mode}")
    last_build = os.path.join(BUILDS_DIR, "last_build")
    if os.path.isdir(target_build_dir):
        shutil.rmtree(target_build_dir)
    if not os.path.isdir(last_build):
        raise RuntimeError(f"{last_build} was not produced by test_odl.py")
    shutil.move(last_build, target_build_dir)

    # 4. The pipeline runs from inside the build directory.
    shutil.copy2(os.path.join(BUILDS_DIR, "pipeline.py"), target_build_dir)

    # 5. Verify. pipeline.py handles its own per-phase #define patching, and the
    #    Makefile flag for its timing run.
    run(["make", "clean"], cwd=target_build_dir)
    run([sys.executable, "pipeline.py", "--mode", "isolated", "normal",
         "--fma" if fma else "--no-fma"],
        cwd=target_build_dir, what="verify + measure")
    print(f"\n[DONE] {os.path.relpath(target_build_dir, MATCH_DIR)}")
    if export:
        export_results(target_build_dir, *export)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog=__doc__[__doc__.find("Invocations"):],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", nargs="+", metavar="{MODEL,WEIGHTS}",
                        help="one or more {relay graph, weights} pairs; braces and the "
                             "comma are optional, so two plain arguments work too")
    parser.add_argument("--exec-mode", default=DEFAULT_EXEC_MODE, metavar="MODE",
                        help=f"MATCH_EXEC_MODE for codegen (default: {DEFAULT_EXEC_MODE})")
    parser.add_argument("--export", nargs=3, metavar=("NAME", "MODELS_DIR", "REPORT_DIR"),
                        help="after the (single) pair is built, save what the final report needs: the final "
                             "relay, node_cycles.txt and node_sizes.json into MODELS_DIR, and actual.txt "
                             "(L2 peak, cycles without L3) into REPORT_DIR")
    parser.add_argument("--fma", action=argparse.BooleanOptionalAction, default=True,
                        help="enable FMA contraction (fmadd.s) during Phase 3b/3c timing runs "
                             "(default: --fma; pass --no-fma to keep -ffp-contract=on active)")
    parser.add_argument("--keep-patches", action="store_true",
                        help="do not restore the patched sources on exit (for debugging)")
    args = parser.parse_args(argv)

    # Accept {graph,weights}, graph,weights and two plain arguments alike: drop the
    # braces, split on commas, then take what is left two at a time.
    flat = []
    for arg in args.pairs:
        for part in arg.strip("{}").split(","):
            part = part.strip().strip("{}").strip()
            if part:
                flat.append(part)
    if len(flat) % 2:
        parser.error(f"expected {{model, weights}} pairs, got {len(flat)} path(s): "
                     f"{', '.join(flat)}")

    jobs = []
    for relay_model, relay_params in zip(flat[0::2], flat[1::2]):
        relay_model = os.path.abspath(relay_model)
        relay_params = os.path.abspath(relay_params)
        if not os.path.isfile(relay_model):
            parser.error(f"relay graph not found: {relay_model}")
        if not os.path.isfile(relay_params):
            parser.error(f"weights file not found: {relay_params}")
        jobs.append((relay_model, relay_params, build_label(relay_model)))
    if args.export and len(jobs) != 1:
        parser.error("--export takes exactly one {model, weights} pair")
    return jobs, args.exec_mode, args.keep_patches, args.export, args.fma


def main(argv=None):
    jobs, exec_mode, keep, export, fma = parse_args(argv)
    patches = PatchedFiles(keep=keep)
    try:
        patches.patch(TEST_ODL, silence_node_prints, "cleared target.print_fn (silent nodes)")
        for relay_model, relay_params, label in jobs:
            process(relay_model, relay_params, exec_mode, label, export, fma=fma)
    finally:
        # Runs on success, on failure and on Ctrl-C, so the tree is never left patched.
        patches.restore()
        shutil.rmtree(os.path.join(BUILDS_DIR, "last_build"), ignore_errors=True)

    print("=" * 74)
    print(f" ALL {len(jobs)} PAIR(S) COMPLETED SUCCESSFULLY!")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
