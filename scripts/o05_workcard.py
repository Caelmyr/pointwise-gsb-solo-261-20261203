#!/usr/bin/env python3
"""Run the O05 cuvette-window rotation work card on the inert originals.

Example:

    python scripts/o05_workcard.py \
        --inputs-dir data/cuvette-orientation-inputs \
        --output o05-save-finding.json

The script reads every ``c*-fixed/rot31/rot68.zip`` original and the work-card
scale CSV, separates the instrument window term F from the rotating material
term M in both polar windows, applies the inner/outer acceptance gates and the
1.00 mg/s receiving gate, and writes the Save-finding document as JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beadradiance.cuvette_orientation import (  # noqa: E402
    evaluate_workcard, save_finding_document, write_finding_document,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='O05 pool-window rotation interpretation and liquid-receipt decision.')
    parser.add_argument('--inputs-dir', type=Path, default=ROOT / 'data' / 'cuvette-orientation-inputs',
                        help='Directory containing the six O05 ZIPs, 工卡.md and 接液秤原码.csv.')
    parser.add_argument('--scale-csv', type=Path, default=None,
                        help='Override the scale raw-code CSV path (defaults to the work-card CSV in the input dir).')
    parser.add_argument('--output', type=Path, default=ROOT / 'o05-save-finding.json',
                        help='Path for the Save-finding JSON document.')
    parser.add_argument('--select', default=None,
                        help='Force the shift ring/window, e.g. rot68, c14-rot31 or outer. Default: evidence-complete primary orientation choice.')
    parser.add_argument('--shift-batch', default=None, help='Batch whose one-ring shift decision is recorded (default: batch named by the scale code).')
    parser.add_argument('--persist-data-dir', type=Path, default=None,
                        help='Also store the finding in <data-dir>/o05-findings for the web workbench.')
    parser.add_argument('--max-azimuth-condition', type=float, default=30.0)
    args = parser.parse_args(argv)

    finding = evaluate_workcard(
        args.inputs_dir, select=args.select, shift_batch=args.shift_batch,
        options={'max_azimuth_condition': args.max_azimuth_condition},
        scale_csv=args.scale_csv)
    output = write_finding_document(args.output, finding)
    stored = None
    if args.persist_data_dir is not None:
        stored = save_finding_document(args.persist_data_dir, finding)

    decision = finding['shift_decision']
    print('=' * 72)
    print('O05 shift Save finding written:', output)
    if stored:
        print('Persisted to workbench store:', stored['id'], stored['path'])
    print('-' * 72)
    print('Selected ring :', decision.get('selected_ring'),
          '| encoder', decision.get('selected_encoder_rotation_deg'), 'deg')
    print('Window / use  :', decision.get('selected_window'), '/', decision.get('deliverable_use_zh'),
          decision.get('deliverable_use'))
    print('Station adopt :', decision.get('station_adoption'))
    opt = decision.get('selected_optical') or {}
    m = (opt.get('M') or {}).get('magnitude')
    f = (opt.get('F') or {}).get('magnitude')
    print(f"F |F|={f:.6f}  M |M|={m:.6f}  axis={opt.get('material_axis_deg')} deg" if m is not None else 'Optical separation unavailable.')
    flow = decision.get('selected_flow_gate') or {}
    print('Flow gate     :', flow.get('status'), 'confirmed rate =', flow.get('confirmed_rate_mg_s'), 'mg/s')
    other = decision.get('other_window') or {}
    print('Other window  :', other.get('window'), '/', other.get('ring'), '->', other.get('optical_status'),
          '| flow', other.get('flow_gate_status'))
    print('-' * 72)
    for line in finding['conclusion_lines_zh']:
        print('•', line)
    print('=' * 72)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
