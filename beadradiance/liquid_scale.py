"""O05 same-station liquid-receiving scale raw-code ledger.

The work card (``工卡.md``, section ``接液秤实料原件``) supplies the original
scale codes as CSV with a UTF-8 BOM.  Every start/stop row carries its own
zero reading and its own 10 mg standard reading, so the calibrated mass of
one row is

    mass_mg = 10 * (mass_ADU - zero_ADU) / (reference_10mg_ADU - zero_ADU)

and the supplied rate for one receipt is the mass difference divided by the
elapsed time between that receipt's two real clock readings:

    rate_mg_s = (mass_stop - mass_start) / (clock_stop_s - clock_start_s).

A complete receipt at or above ``1.00 mg/s`` confirms the receiving rate for
the adopted pool/ring/window key.  A complete receipt below the threshold is
an insufficient actual measurement and is returned (``returned_slow``).  A
missing original reading or a missing/mismatched raw code leaves the
application pending supplement (``pending_*``).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any

from .native import InputError

STANDARD_WEIGHT_MG = 10.0
MIN_CONFIRMED_RATE_MG_S = 1.00

RECEIPT_CONFIRMED = 'confirmed'
RECEIPT_RETURNED_SLOW = 'returned_slow'
RECEIPT_PENDING_READING = 'pending_missing_reading'
RECEIPT_PENDING_MALFORMED = 'pending_malformed_code'

APPLICATION_CONFIRMED = 'confirmed'
APPLICATION_REJECTED_SLOW = 'rejected_slow'
APPLICATION_PENDING_CODE = 'pending_missing_raw_code'
APPLICATION_PENDING_READING = 'pending_incomplete_readings'
APPLICATION_PENDING_MISMATCH = 'pending_source_mismatch'

REQUIRED_COLUMNS = (
    'receipt', 'specimen', 'optical_source', 'port', 'sample',
    'recorded_s', 'zero_ADU', 'reference_10mg_ADU', 'mass_ADU',
)


class ScaleCodeError(InputError):
    """The scale raw code cannot be interpreted as the work-card ledger."""


@dataclass(frozen=True)
class ScaleReading:
    sample: str
    clock_s: float | None
    zero_adu: float | None
    reference_10mg_adu: float | None
    mass_adu: float | None
    mass_mg: float | None
    missing_fields: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            'sample': self.sample,
            'recorded_s': self.clock_s,
            'zero_ADU': self.zero_adu,
            'reference_10mg_ADU': self.reference_10mg_adu,
            'mass_ADU': self.mass_adu,
            'calibrated_mass_mg': self.mass_mg,
            'missing_fields': list(self.missing_fields),
        }


@dataclass
class ScaleReceipt:
    receipt: str
    specimen: str
    optical_source: str
    port: str
    readings: dict[str, ScaleReading] = field(default_factory=dict)
    rate_mg_s: float | None = None
    mass_start_mg: float | None = None
    mass_stop_mg: float | None = None
    elapsed_s: float | None = None
    status: str = RECEIPT_PENDING_MALFORMED
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            'receipt': self.receipt,
            'specimen': self.specimen,
            'optical_source': self.optical_source,
            'port': self.port,
            'status': self.status,
            'reasons': self.reasons,
            'mass_start_mg': self.mass_start_mg,
            'mass_stop_mg': self.mass_stop_mg,
            'elapsed_s': self.elapsed_s,
            'rate_mg_s': self.rate_mg_s,
            'threshold_mg_s': MIN_CONFIRMED_RATE_MG_S,
            'readings': {key: reading.to_dict() for key, reading in self.readings.items()},
        }


def _number(text: str) -> float | None:
    text = (text or '').strip()
    if text == '':
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ScaleCodeError(f'Scale raw code contains a non-numeric reading: {text!r}') from exc
    if not (value == value) or value in (float('inf'), float('-inf')):
        raise ScaleCodeError('Scale raw code contains a non-finite reading.')
    return value


def parse_scale_csv(source: str | bytes | Path) -> list[ScaleReceipt]:
    """Parse the work-card scale CSV (BOM tolerated) into receipt ledgers."""
    if isinstance(source, Path):
        text = source.read_text(encoding='utf-8-sig')
    elif isinstance(source, bytes):
        text = source.decode('utf-8-sig')
    else:
        text = source
    reader = csv.DictReader(StringIO(text))
    if reader.fieldnames is None or any(column not in reader.fieldnames for column in REQUIRED_COLUMNS):
        raise ScaleCodeError(
            'The scale raw code CSV must declare the work-card columns: ' + ', '.join(REQUIRED_COLUMNS))
    grouped: dict[str, list[dict[str, str]]] = {}
    order: list[str] = []
    for row in reader:
        receipt_id = (row.get('receipt') or '').strip()
        if not receipt_id:
            raise ScaleCodeError('Every scale row needs a receipt id.')
        if receipt_id not in grouped:
            grouped[receipt_id] = []
            order.append(receipt_id)
        grouped[receipt_id].append({column: (row.get(column) or '') for column in REQUIRED_COLUMNS})

    receipts: list[ScaleReceipt] = []
    for receipt_id in order:
        rows = grouped[receipt_id]
        first = rows[0]
        receipt = ScaleReceipt(
            receipt=receipt_id, specimen=first['specimen'].strip(),
            optical_source=first['optical_source'].strip(), port=first['port'].strip())
        samples = [row['sample'].strip() for row in rows]
        if sorted(samples) != ['start', 'stop'] or len(rows) != 2:
            receipt.status = RECEIPT_PENDING_MALFORMED
            receipt.reasons.append('Each receipt needs exactly one start and one stop raw row.')
            for row in rows:
                receipt.readings[row['sample'].strip() or f'row-{len(receipt.readings)}'] = _reading(row)
            receipts.append(receipt)
            continue
        for row in rows:
            sample = row['sample'].strip()
            receipt.readings[sample] = _reading(row)
        start = receipt.readings['start']
        stop = receipt.readings['stop']
        missing = tuple(sorted(set(start.missing_fields) | set(stop.missing_fields)))
        if missing:
            receipt.status = RECEIPT_PENDING_READING
            receipt.reasons.append('Missing original scale reading fields: ' + ', '.join(missing))
            receipt.mass_start_mg = start.mass_mg
            receipt.mass_stop_mg = stop.mass_mg
            if start.clock_s is not None and stop.clock_s is not None:
                receipt.elapsed_s = stop.clock_s - start.clock_s
            receipts.append(receipt)
            continue
        assert start.mass_mg is not None and stop.mass_mg is not None
        assert start.clock_s is not None and stop.clock_s is not None
        elapsed = stop.clock_s - start.clock_s
        if elapsed <= 0:
            receipt.status = RECEIPT_PENDING_MALFORMED
            receipt.reasons.append('The two real clocks do not order start before stop.')
            receipts.append(receipt)
            continue
        receipt.mass_start_mg = start.mass_mg
        receipt.mass_stop_mg = stop.mass_mg
        receipt.elapsed_s = elapsed
        receipt.rate_mg_s = (stop.mass_mg - start.mass_mg) / elapsed
        if receipt.rate_mg_s < 0:
            receipt.status = RECEIPT_PENDING_MALFORMED
            receipt.reasons.append('The calibrated received mass is negative.')
        elif receipt.rate_mg_s >= MIN_CONFIRMED_RATE_MG_S:
            receipt.status = RECEIPT_CONFIRMED
        else:
            receipt.status = RECEIPT_RETURNED_SLOW
            receipt.reasons.append(
                f'Actual rate {receipt.rate_mg_s:.4f} mg/s is below {MIN_CONFIRMED_RATE_MG_S:.2f} mg/s.')
        receipts.append(receipt)
    return receipts


def _reading(row: dict[str, str]) -> ScaleReading:
    raw = {key: row[key].strip() for key in ('recorded_s', 'zero_ADU', 'reference_10mg_ADU', 'mass_ADU')}
    missing = tuple(key for key, value in raw.items() if value == '')
    clock = _number(raw['recorded_s'])
    zero = _number(raw['zero_ADU'])
    reference = _number(raw['reference_10mg_ADU'])
    mass_adu = _number(raw['mass_ADU'])
    mass_mg: float | None = None
    if not missing and zero is not None and reference is not None and mass_adu is not None:
        denominator = reference - zero
        if denominator == 0:
            raise ScaleCodeError('A scale row has reference_10mg_ADU equal to zero_ADU.')
        mass_mg = STANDARD_WEIGHT_MG * (mass_adu - zero) / denominator
    return ScaleReading(row['sample'].strip(), clock, zero, reference, mass_adu, mass_mg, missing)


def application_ledger(receipts: list[ScaleReceipt], specimen: str, optical_source: str, port: str,
                       minimum_rate: float = MIN_CONFIRMED_RATE_MG_S) -> dict[str, Any]:
    """Bind receipts to the current adopted pool, ring/gear source and window port."""
    key = (specimen, optical_source, port)
    matched = [r for r in receipts if (r.specimen, r.optical_source, r.port) == key]
    foreign = [r.to_dict() for r in receipts
               if (r.specimen, r.optical_source, r.port) != key]
    if not matched:
        return {'specimen': specimen, 'optical_source': optical_source, 'port': port,
                'status': APPLICATION_PENDING_CODE,
                'confirmed_rate_mg_s': None, 'confirmed_receipts': [],
                'receipts': [], 'foreign_receipts': foreign,
                'reason': 'No scale raw code matches the current pool, ring/gear and optical window.'}
    confirmed = [r for r in matched if r.status == RECEIPT_CONFIRMED and r.rate_mg_s is not None
                 and r.rate_mg_s >= minimum_rate]
    slow = [r for r in matched if r.status == RECEIPT_RETURNED_SLOW]
    pending = [r for r in matched if r.status in (RECEIPT_PENDING_READING, RECEIPT_PENDING_MALFORMED)]
    if confirmed:
        status = APPLICATION_CONFIRMED
        reason = 'At least one complete same-station receipt measures the required receiving rate.'
    elif slow and not pending:
        status = APPLICATION_REJECTED_SLOW
        reason = 'Every complete matching receipt is below the required pumping rate; the run is returned.'
    elif slow:
        status = APPLICATION_REJECTED_SLOW
        reason = 'Complete matching receipts are too slow; other receipts still lack original readings.'
    else:
        status = APPLICATION_PENDING_READING
        reason = 'Matching raw code exists but every receipt lacks a complete original reading.'
    best = max((r.rate_mg_s for r in matched if r.rate_mg_s is not None), default=None)
    return {'specimen': specimen, 'optical_source': optical_source, 'port': port,
            'status': status, 'reason': reason,
            'threshold_mg_s': minimum_rate,
            'confirmed_rate_mg_s': max((r.rate_mg_s for r in confirmed), default=None),
            'best_complete_rate_mg_s': best,
            'confirmed_receipts': [r.receipt for r in confirmed],
            'slow_returned_receipts': [r.receipt for r in slow],
            'pending_receipts': [r.receipt for r in pending],
            'receipts': [r.to_dict() for r in matched],
            'foreign_receipts': foreign}
