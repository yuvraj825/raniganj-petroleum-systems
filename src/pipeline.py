#!/usr/bin/env python3
"""
================================================================================
pipeline.py — Master Orchestrator
Integrated Basement-to-Basin Petroleum Systems Characterisation
of the Raniganj Gondwana Basin using Field Data, Remote Sensing, and ML
================================================================================

Author      : Kumar Yuvraj (23GG5PE02), IIT Kharagpur
Purulia Data: Kumar Yuvraj — Block E Mapping 2024
Maithon Data: Kumar Yuvraj + Group 6 (Aditya Ghandge, Tanishq Gharat,
              Neel Kotkar, Sunil Bishnoi, Kavyan Shah, Dhruv Prajapat)
Instructors : Prof. Santanu Kumar Bhowmik, Prof. Dewashish Upadhyay

Modules:
  01_structural_analysis.py  — Basement structure & heat production proxy
  02_remote_sensing_rf.py    — Sentinel-2 ML lithological map + SHAP
  03_paleocurrent.py         — Paleocurrent, NTG, sweep efficiency, OGIP
  04_stratigraphic_logs.py   — Techlog-style pseudo-well logs
  05_petroleum_systems.py    — Events chart, cross-section, risk matrix

Usage:
  python src/pipeline.py
  python src/pipeline.py --out outputs/ --modules all
  python src/pipeline.py --modules 1 3 5
================================================================================
"""

import argparse, sys, os, time, json, importlib
sys.path.insert(0, os.path.dirname(__file__))
import warnings
warnings.filterwarnings("ignore")

BANNER = """
╔══════════════════════════════════════════════════════════════════════════════╗
║  Integrated Basement-to-Basin Petroleum Systems Characterisation            ║
║  Raniganj Gondwana Basin | IIT Kharagpur Field Campaigns 2024               ║
║                                                                              ║
║  Author : Kumar Yuvraj (23GG5PE02) | IIT Kharagpur                         ║
║  Purulia Fieldwork : Kumar Yuvraj, Block E Independent Mapping 2024         ║
║  Maithon Fieldwork : Kumar Yuvraj + Group 6, Guided Traverse 2024           ║
║  Instructors: Prof. Santanu Kumar Bhowmik · Prof. Dewashish Upadhyay        ║
║                                                                              ║
║  M1 — Basement Structural Analysis (CGC, Purulia)                           ║
║  M2 — Remote Sensing Lithological Mapping (Sentinel-2 + RF + SHAP)         ║
║  M3 — Paleocurrent, NTG & Sweep Efficiency (Maithon)                       ║
║  M4 — Stratigraphic Correlation & Pseudo-Well Logs (Techlog-style)         ║
║  M5 — Petroleum Systems Events Chart, Cross-Section & Risk Matrix          ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

MODULE_REGISTRY = {
    "1": ("01_structural_analysis", "Basement Structural Analysis"),
    "2": ("02_remote_sensing_rf",   "Remote Sensing ML Mapping"),
    "3": ("03_paleocurrent",        "Paleocurrent & Reservoir Orientation"),
    "4": ("04_stratigraphic_logs",  "Stratigraphic Logs & Correlation"),
    "5": ("05_petroleum_systems",   "Petroleum Systems Analysis"),
}


def run_module(mod_key, out_dir, shared):
    mod_file, mod_name = MODULE_REGISTRY[mod_key]
    t0 = time.time()
    print(f"\n{'─'*70}")
    print(f"  Module {mod_key}: {mod_name}")
    print(f"{'─'*70}")
    try:
        mod = importlib.import_module(mod_file)
        if   mod_key == "1":
            r = mod.run(out_dir)
            if r: shared["struct_df"], shared["mean_strike"], shared["mean_dip"] = r
        elif mod_key == "2":
            r = mod.run(out_dir)
            if r:
                shared["pred_map"], shared["conf_map"], \
                shared["feat_stack"], shared["feat_names"], shared["bbox"] = r
        elif mod_key == "3":
            r = mod.run(out_dir)
            if r: shared["paleo_stats"], shared["sweep"] = r
        elif mod_key == "4":
            r = mod.run(out_dir)
            if r: shared["ntg_ram"], shared["ntg_shun"], shared["ntg_dub"] = r
        elif mod_key == "5":
            mod.run(out_dir,
                    pred_map=shared.get("pred_map"),
                    bbox=shared.get("bbox"))
        elapsed = time.time() - t0
        print(f"  ✓  Module {mod_key} done in {elapsed:.1f}s")
        return {"status": "ok", "elapsed_s": round(elapsed, 1)}
    except Exception as e:
        import traceback
        print(f"  ✗  Module {mod_key} FAILED: {e}")
        traceback.print_exc()
        return {"status": "error", "error": str(e)}


def print_tree(out_dir):
    print(f"\n{'═'*70}")
    print("  OUTPUT FILES")
    print(f"{'═'*70}")
    total_kb = 0
    for root, dirs, files in os.walk(out_dir):
        dirs.sort()
        for f in sorted(files):
            fp  = os.path.join(root, f)
            rel = os.path.relpath(fp, out_dir)
            kb  = os.path.getsize(fp) / 1024
            total_kb += kb
            icon = ("🗺 " if f.endswith(".png") else
                    "📊" if f.endswith(".json") else
                    "📋" if f.endswith(".csv")  else "📄")
            print(f"  {icon}  {rel:55s}  {kb:7.1f} KB")
    print(f"\n  Total: {total_kb/1024:.1f} MB")


def main():
    print(BANNER)
    parser = argparse.ArgumentParser(
        description="Petroleum Systems Pipeline — Raniganj Basin | Kumar Yuvraj")
    parser.add_argument("--out",     default="outputs/")
    parser.add_argument("--modules", nargs="+", default=["all"])
    args = parser.parse_args()

    for d in ["plots","metrics","field_data"]:
        os.makedirs(os.path.join(args.out, d), exist_ok=True)

    to_run = (list(MODULE_REGISTRY.keys()) if args.modules == ["all"]
              else [m for m in args.modules if m in MODULE_REGISTRY])
    print(f"  Output  : {os.path.abspath(args.out)}")
    print(f"  Modules : {', '.join(to_run)}\n")

    t0, shared, results = time.time(), {}, {}
    for mk in to_run:
        results[mk] = run_module(mk, args.out, shared)

    summary = {
        "project": "Integrated Basement-to-Basin Petroleum Systems — Raniganj Basin",
        "author":  "Kumar Yuvraj (23GG5PE02), IIT Kharagpur",
        "field_data_credits": {
            "Purulia_BlockE": "Kumar Yuvraj — Block E Independent Geological Mapping 2024",
            "Maithon":        "Kumar Yuvraj + Group 6 (Aditya Ghandge, Tanishq Gharat, "
                              "Neel Kotkar, Sunil Bishnoi, Kavyan Shah, Dhruv Prajapat) 2024",
        },
        "instructors": "Prof. Santanu Kumar Bhowmik, Prof. Dewashish Upadhyay",
        "modules": results,
        "total_elapsed_s": round(time.time()-t0, 1),
        "status": ("SUCCESS" if all(v["status"]=="ok" for v in results.values())
                   else "PARTIAL"),
    }
    with open(os.path.join(args.out,"metrics","run_summary.json"),"w") as f:
        json.dump(summary, f, indent=2)

    print_tree(args.out)
    n_ok = sum(1 for v in results.values() if v["status"]=="ok")
    print(f"\n{'═'*70}")
    print(f"  PIPELINE COMPLETE  |  Modules OK: {n_ok}/{len(results)}"
          f"  |  {time.time()-t0:.1f}s")
    print(f"  Kumar Yuvraj (23GG5PE02) | IIT Kharagpur | 2024")
    print(f"{'═'*70}\n")


if __name__ == "__main__":
    main()
