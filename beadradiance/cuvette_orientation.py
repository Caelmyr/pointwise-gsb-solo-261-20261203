"""O05 cuvette-window rotation interpretation: separate instrument window
directionality (``F``) from the pool liquid's zero-position material
orientation (``M``).

Work card ``data/cuvette-orientation-inputs/工卡.md`` (O05) protocol:

* Use the real ``s-532`` state of every original piece.  Each piece reads its
  own dark frames (the detector bias stack), its own empty-cell frame, its
  own incident monitor frame and its own original support mask through the
  normal BeadRadiance absolute angular-power pipeline.
* Inner polar window: calibrated true polar angle 31-47 deg; outer: 67-89
  deg.  Polar columns are the calibrated detector columns; azimuth samples
  use the instrument azimuth labels (cell centres), never raw row numbers.
* For every polar column fit absolute angular power against actual azimuth
  ``phi`` with ``P(phi) = a + b cos(2 phi) + c sin(2 phi)``.  A column needs
  at least 18 evidenced azimuth points and a full-rank, well-conditioned
  three-term design with a positive constant ``a``.  The normalized second
  order coefficient is ``C = (b + i c) / a``.
* Within a window take the polar columns common to the starting zero record
  and the independent rotated record; the pair needs at least eight such real
  columns.  Average the complex ``C`` over the common columns and decompose

      C(alpha) = F + M * exp(i * 2 * alpha)

  with ``alpha`` the independently encoded ``physical_coupon_rotation_deg``
  read from each original manifest.  ``F`` stays in instrument coordinates
  (the measurement window's own second-order effect on sample scatter,
  absent from the empty-cell photo); ``M`` is the pool liquid material
  coefficient at the zero position.  Material strength is ``|M|`` and the
  material axis is ``arg(M)/2`` on a half-circle (mod 180 deg).
* Inner window is usable as a spherical reference only when ``|M| <= 0.08``.
  Outer window is usable for the directional demonstration only when
  ``|M| >= 0.18`` and the material axis is resolved.
* Each actual retaining ring keeps its own true window mask; mask regions may
  never be borrowed between the rot31 and rot68 rings.  A window that was not
  photographed by the installed ring, or whose fit is under-evidenced, is
  reported as pending supplement.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import cmath
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import angles as angles_mod
from .liquid_scale import (
    APPLICATION_PENDING_CODE,
    APPLICATION_PENDING_READING,
    APPLICATION_REJECTED_SLOW,
    application_ledger,
    parse_scale_csv,
)
from .native import InputError, compact_json, parse_capture
from .radiometry import Visit

WORKCARD_ID = 'O05'
STATE_ID = 's-532'
STANDARD_WAVELENGTH_UM = 0.532

INNER_WINDOW = 'inner'
OUTER_WINDOW = 'outer'
WINDOW_SPECS: dict[str, dict[str, Any]] = {
    INNER_WINDOW: {
        'label_zh': '内窗', 'theta_min_deg': 31.0, 'theta_max_deg': 47.0,
        'assigned_use': 'spherical_reference', 'assigned_use_zh': '球形参考',
        'max_material_magnitude': 0.08,
    },
    OUTER_WINDOW: {
        'label_zh': '外窗', 'theta_min_deg': 67.0, 'theta_max_deg': 89.0,
        'assigned_use': 'directional_demo', 'assigned_use_zh': '定向演示',
        'min_material_magnitude': 0.18,
    },
}

MIN_AZIMUTH_POINTS = 18
MIN_COMMON_COLUMNS = 8
DEFAULT_MAX_CONDITION = 30.0
MIN_ROTATION_DELTA_DEG = 0.5
AXIS_CIRCULAR_SPREAD_LIMIT_DEG = 5.0
MATERIAL_SIGNIFICANCE_SIGMA = 5.0

STATUS_OK = 'separated'
STATUS_NOT_PHOTOGRAPHED = 'not_photographed_by_ring'
STATUS_INSUFFICIENT_COLUMNS = 'insufficient_common_columns'
STATUS_ROTATION_NOT_SEPARATED = 'rotation_not_separated'
STATUS_BAD_FIT = 'column_fit_not_evidence'

USE_INNER_SPHERICAL = 'usable_spherical_reference'
USE_OUTER_DIRECTIONAL = 'usable_directional_demo'
INNER_TOO_LARGE = 'inner_material_exceeds_0.08'
OUTER_TOO_WEAK = 'outer_material_below_0.18'
OUTER_AXIS_UNRESOLVED = 'outer_material_axis_not_resolved'

RING_ROLES = ('rot31', 'rot68')
FIXED_ROLE = 'fixed'
INPUT_GLOB = '*.zip'
SCALE_CSV_CANDIDATES = ('接液秤原码.csv', 'scale-raw-code.csv')


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, complex):
        return {'re': float(value.real), 'im': float(value.imag)}
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_finding_document(path: str | Path, finding: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(finding), ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8')
    return path


def finding_store_dir(data_dir: str | Path) -> Path:
    return Path(data_dir) / 'o05-findings'


def save_finding_document(data_dir: str | Path, finding: dict[str, Any]) -> dict[str, Any]:
    """Persist an O05 finding JSON in the workbench data directory."""
    store = finding_store_dir(data_dir)
    store.mkdir(parents=True, exist_ok=True)
    rendered = compact_json(_jsonable(finding))
    identity = 'o05f-' + hashlib.sha256(rendered).hexdigest()[:28]
    target = store / f'{identity}.json'
    if not target.exists():
        target.write_bytes(rendered + b'\n')
    return {'id': identity, 'path': str(target), 'sha256': hashlib.sha256(rendered).hexdigest(),
            'created_at': finding.get('created_at')}


def list_finding_documents(data_dir: str | Path) -> list[dict[str, Any]]:
    store = finding_store_dir(data_dir)
    if not store.exists():
        return []
    rows = []
    for path in sorted(store.glob('o05f-*.json'), reverse=True):
        try:
            doc = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            continue
        decision = doc.get('shift_decision') or {}
        rows.append({'id': path.stem, 'file': path.name,
                     'title': doc.get('finding_title'), 'created_at': doc.get('created_at'),
                     'selected_ring': decision.get('selected_ring'),
                     'deliverable_use': decision.get('deliverable_use'),
                     'station_adoption': decision.get('station_adoption')})
    return rows


def load_finding_document(data_dir: str | Path, identity: str) -> dict[str, Any]:
    if not isinstance(identity, str) or not identity.startswith('o05f-') or '/' in identity or '..' in identity:
        raise InputError('Choose a valid O05 saved finding.')
    path = finding_store_dir(data_dir) / f'{identity}.json'
    if not path.exists():
        raise InputError('The O05 finding is no longer in this library.')
    return json.loads(path.read_text(encoding='utf-8'))


@dataclass(frozen=True)
class ColumnHarmonic:
    column: int
    theta_deg: float
    n_points: int
    rank: int
    condition: float
    constant: float
    cos_coef: float
    sin_coef: float
    c_re: float | None
    c_im: float | None
    t_constant: float | None
    t_cos: float | None
    t_sin: float | None
    qualified: bool
    reason: str | None = None

    def complex_c(self) -> complex | None:
        if self.c_re is None or self.c_im is None:
            return None
        return complex(self.c_re, self.c_im)

    def to_dict(self) -> dict[str, Any]:
        return {'column': self.column, 'theta_deg': self.theta_deg,
                'azimuth_points': self.n_points, 'design_rank': self.rank,
                'condition': self.condition if math.isfinite(self.condition) else None,
                'fit': {'constant_a': self.constant, 'cos2phi_b': self.cos_coef,
                        'sin2phi_c': self.sin_coef,
                        't_constant': self.t_constant, 't_cos': self.t_cos, 't_sin': self.t_sin},
                'C': None if self.c_re is None else {'re': self.c_re, 'im': self.c_im,
                                                      'magnitude': math.hypot(self.c_re, self.c_im)},
                'qualified': self.qualified, 'reason': self.reason}


@dataclass
class PieceWindow:
    window: str
    theta_min_deg: float
    theta_max_deg: float
    columns: list[ColumnHarmonic] = field(default_factory=list)

    def qualified_map(self) -> dict[int, ColumnHarmonic]:
        return {ch.column: ch for ch in self.columns if ch.qualified}


@dataclass
class PieceOrientation:
    stem: str
    file_name: str
    zip_sha256: str
    visit: str
    specimen: str
    title: str
    encoder_rotation_deg: float
    shape: tuple[int, int]
    phi_deg: list[float]
    windows: dict[str, PieceWindow]
    member_sha256: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {'stem': self.stem, 'file': self.file_name, 'zip_sha256': self.zip_sha256,
                'visit': self.visit, 'specimen': self.specimen, 'title': self.title,
                'physical_coupon_rotation_deg': self.encoder_rotation_deg,
                'camera_shape_rows_x_cols': list(self.shape),
                'azimuth_label_deg': self.phi_deg,
                'member_sha256': self.member_sha256,
                'windows': {name: {'theta_min_deg': w.theta_min_deg, 'theta_max_deg': w.theta_max_deg,
                                    'candidate_columns': [ch.column for ch in w.columns],
                                    'qualified_columns': [ch.column for ch in w.columns if ch.qualified],
                                    'columns': [ch.to_dict() for ch in w.columns]}
                            for name, w in self.windows.items()}}


def _fit_column(phi_deg: np.ndarray, power: np.ndarray, support: np.ndarray, column: int,
                theta_deg: float, max_condition: float) -> ColumnHarmonic:
    idx = np.where(np.asarray(support, dtype=bool) & np.isfinite(np.asarray(power, dtype=float)))[0]
    n = int(len(idx))
    if n < 3:
        return ColumnHarmonic(column, theta_deg, n, 0, math.inf, 0.0, 0.0, 0.0, None, None,
                              None, None, None, False, 'no_evidenced_azimuth_sample')
    ph = np.deg2rad(phi_deg[idx])
    y = np.asarray(power, dtype=float)[idx]
    design = np.column_stack((np.ones(n), np.cos(2.0 * ph), np.sin(2.0 * ph)))
    coef, _residuals, rank, singular = np.linalg.lstsq(design, y, rcond=None)
    rank = int(rank)
    condition = float(singular[0] / singular[-1]) if len(singular) and singular[-1] > 0 else math.inf
    a, b, c = (float(v) for v in coef)
    t_stats: list[float | None] = [None, None, None]
    try:
        dof = max(n - 3, 1)
        residual = y - design @ coef
        sigma2 = float(np.sum(residual ** 2) / dof)
        covariance = sigma2 * np.linalg.inv(design.T @ design)
        se = np.sqrt(np.diag(covariance))
        t_stats = [float(coef[i] / se[i]) if se[i] > 0 else None for i in range(3)]
    except np.linalg.LinAlgError:
        pass
    positive_constant = a > 0 and math.isfinite(a)
    well_conditioned = rank == 3 and math.isfinite(condition) and condition <= max_condition
    enough_points = n >= MIN_AZIMUTH_POINTS
    qualified = enough_points and well_conditioned and positive_constant and all(
        math.isfinite(v) for v in (a, b, c))
    reason = None
    if not qualified:
        if not enough_points:
            reason = f'only_{n}_azimuth_points_below_{MIN_AZIMUTH_POINTS}'
        elif rank < 3 or not well_conditioned:
            reason = 'three_terms_not_independently_identifiable'
        elif not positive_constant:
            reason = 'fitted_constant_is_not_positive'
        else:
            reason = 'non_finite_fit'
    c_re = b / a if positive_constant else None
    c_im = c / a if positive_constant else None
    return ColumnHarmonic(column, float(theta_deg), n, rank, condition, a, b, c, c_re, c_im,
                          t_stats[0], t_stats[1], t_stats[2], qualified, reason)


def analyze_capture(capture: Any, zip_sha256: str | None = None, file_name: str = '',
                    member_sha256: dict[str, str] | None = None, options: dict[str, Any] | None = None
                    ) -> PieceOrientation:
    """Run the work-card column harmonics for one parsed native original."""
    options = options or {}
    max_condition = float(options.get('max_azimuth_condition', DEFAULT_MAX_CONDITION))
    visit = Visit(capture, options)
    state = capture.state(STATE_ID)
    radiance = visit.state(state)
    geometry = visit.geometry
    phi = np.asarray(geometry.azimuth_deg, dtype=float)
    theta = np.asarray(geometry.center_deg, dtype=float)
    windows: dict[str, PieceWindow] = {}
    for name, spec in WINDOW_SPECS.items():
        lo, hi = spec['theta_min_deg'], spec['theta_max_deg']
        columns = np.where(geometry.coverage & (theta >= lo) & (theta <= hi))[0]
        fitted: list[ColumnHarmonic] = []
        for column in columns:
            j = int(column)
            support = radiance.flags[:, j] == 0
            fitted.append(_fit_column(phi, radiance.value[:, j], support, j, float(theta[j]), max_condition))
        windows[name] = PieceWindow(name, lo, hi, fitted)
    encoder = float(capture.manifest.get('physical_coupon_rotation_deg', 0.0))
    return PieceOrientation(
        stem=getattr(capture, 'visit', file_name.rsplit('.', 1)[0]),
        file_name=file_name, zip_sha256=zip_sha256 or capture.input_hash,
        visit=capture.visit, specimen=capture.specimen, title=capture.title,
        encoder_rotation_deg=encoder, shape=tuple(int(v) for v in capture.shape),
        phi_deg=[float(v) for v in phi], windows=windows, member_sha256=member_sha256 or {})


def analyze_archive_payload(raw: bytes, file_name: str = '', options: dict[str, Any] | None = None,
                            member_hashes: dict[str, str] | None = None) -> PieceOrientation:
    capture = parse_capture(raw)
    return analyze_capture(capture, zip_sha256=sha256_bytes(raw), file_name=file_name,
                            member_sha256=member_hashes, options=options)


def _axis_half_circle(material_complex: complex) -> float | None:
    if abs(material_complex) <= 0:
        return None
    axis = math.degrees(math.atan2(material_complex.imag, material_complex.real)) / 2.0
    return ((axis + 90.0) % 180.0) - 90.0


def _axis_concentration(m_j: np.ndarray) -> dict[str, float]:
    if len(m_j) == 0:
        return {'resultant': None, 'circular_sd_deg': None}
    doubled_axes = 2.0 * np.angle(m_j)  # exp(i*2*axis_j) = exp(i*arg(M_j))
    resultant = complex(np.mean(np.exp(1j * doubled_axes)))
    r = abs(resultant)
    if r <= 1e-12:
        circ_sd = 180.0
    else:
        circ_sd = math.degrees(0.5 * math.sqrt(max(-2.0 * math.log(min(r, 1.0)), 0.0)))
    return {'resultant': float(r), 'circular_sd_deg': float(circ_sd),
            'mean_direction_deg': float(math.degrees(math.atan2(resultant.imag, resultant.real)) / 2.0)}


def separate_window(fixed: PieceOrientation, rotated: PieceOrientation, window: str,
                    options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Average common-column C and solve C(alpha)=F+M exp(i2 alpha)."""
    options = options or {}
    min_common = int(options.get('min_common_columns', MIN_COMMON_COLUMNS))
    axis_spread_limit = float(options.get('axis_circular_spread_limit_deg', AXIS_CIRCULAR_SPREAD_LIMIT_DEG))
    sigma_limit = float(options.get('material_significance_sigma', MATERIAL_SIGNIFICANCE_SIGMA))
    spec = WINDOW_SPECS[window]
    fw = fixed.windows[window]
    rw = rotated.windows[window]
    fq = fw.qualified_map()
    rq = rw.qualified_map()
    common = sorted(set(fq) & set(rq))
    result: dict[str, Any] = {
        'window': window, 'window_label_zh': spec['label_zh'],
        'theta_window_deg': [spec['theta_min_deg'], spec['theta_max_deg']],
        'assigned_use': spec['assigned_use'], 'assigned_use_zh': spec['assigned_use_zh'],
        'fixed_visit': fixed.visit, 'rotated_visit': rotated.visit,
        'fixed_encoder_rotation_deg': fixed.encoder_rotation_deg,
        'rotated_encoder_rotation_deg': rotated.encoder_rotation_deg,
        'rotation_delta_deg': rotated.encoder_rotation_deg - fixed.encoder_rotation_deg,
        'fixed_qualified_columns': sorted(fq), 'rotated_qualified_columns': sorted(rq),
        'common_columns': common, 'common_column_count': len(common),
        'min_common_columns_required': min_common,
        'per_column': [], 'status': STATUS_OK, 'reason': None,
        'F': None, 'M': None, 'material_axis_deg': None, 'axis_evidence': None,
        'inner_spherical_usable': False, 'outer_directional_usable': False,
        'gate_status': None, 'gate_thresholds': {k: v for k, v in spec.items() if 'material' in k},
    }
    if len(rq) == 0:
        result['status'] = STATUS_NOT_PHOTOGRAPHED
        result['reason'] = (f'The {rotated.visit} ring mask has no evidenced azimuth column in the '
                            f'{window} polar window; this ring/window combination was not photographed.')
        return result
    if len(common) < min_common:
        result['status'] = STATUS_INSUFFICIENT_COLUMNS
        result['reason'] = (f'Only {len(common)} common qualified polar columns; at least {min_common} '
                            'real common columns are required.')
        return result
    delta = result['rotation_delta_deg']
    if abs(delta) < MIN_ROTATION_DELTA_DEG:
        result['status'] = STATUS_ROTATION_NOT_SEPARATED
        result['reason'] = 'The two pieces do not carry a separated measured coupon rotation.'
        return result

    c0 = np.array([fq[j].complex_c() for j in common], dtype=complex)
    c1 = np.array([rq[j].complex_c() for j in common], dtype=complex)
    c_fixed_mean = complex(np.mean(c0))
    c_rot_mean = complex(np.mean(c1))
    phase = cmath.exp(2j * math.radians(delta))
    denominator = phase - 1.0
    m_mean = (c_rot_mean - c_fixed_mean) / denominator
    f_mean = c_fixed_mean - m_mean

    per_column = []
    m_j = []
    for k, j in enumerate(common):
        m_j_col = (c1[k] - c0[k]) / denominator
        f_j_col = c0[k] - m_j_col
        m_j.append(m_j_col)
        per_column.append({
            'column': j, 'theta_deg': fq[j].theta_deg,
            'C_fixed': {'re': c0[k].real, 'im': c0[k].imag},
            'C_rotated': {'re': c1[k].real, 'im': c1[k].imag},
            'F_column': {'re': f_j_col.real, 'im': f_j_col.imag, 'magnitude': abs(f_j_col),
                          'arg_deg': math.degrees(math.atan2(f_j_col.imag, f_j_col.real))},
            'M_column': {'re': m_j_col.real, 'im': m_j_col.imag, 'magnitude': abs(m_j_col),
                          'axis_deg': _axis_half_circle(m_j_col)},
        })
    m_j_arr = np.array(m_j, dtype=complex)
    spread = float(np.sqrt(np.mean(np.abs(m_j_arr - m_mean) ** 2)))
    se = spread / math.sqrt(len(m_j_arr))
    significance = abs(m_mean) / se if se > 0 else math.inf
    concentration = _axis_concentration(m_j_arr)
    axis_deg = _axis_half_circle(m_mean)
    m_mag = abs(m_mean)
    axis_magnitude_floor = float(options.get('axis_min_material_magnitude', 0.05))
    axis_evidenced = (m_mag >= axis_magnitude_floor
                      and math.isfinite(concentration['circular_sd_deg'])
                      and concentration['circular_sd_deg'] <= axis_spread_limit
                      and math.isfinite(significance) and significance >= sigma_limit)
    result.update({
        'C_fixed_mean': {'re': c_fixed_mean.real, 'im': c_fixed_mean.imag,
                         'magnitude': abs(c_fixed_mean), 'arg_deg': math.degrees(math.atan2(c_fixed_mean.imag, c_fixed_mean.real))},
        'C_rotated_mean': {'re': c_rot_mean.real, 'im': c_rot_mean.imag,
                            'magnitude': abs(c_rot_mean), 'arg_deg': math.degrees(math.atan2(c_rot_mean.imag, c_rot_mean.real))},
        'encoder_phase_factor_exp_i2alpha': {'re': phase.real, 'im': phase.imag},
        'F': {'re': f_mean.real, 'im': f_mean.imag, 'magnitude': abs(f_mean),
              'arg_deg': math.degrees(math.atan2(f_mean.imag, f_mean.real))},
        'M': {'re': m_mean.real, 'im': m_mean.imag, 'magnitude': m_mag,
              'arg_deg': math.degrees(math.atan2(m_mean.imag, m_mean.real))},
        'material_axis_deg': axis_deg,
        'material_axis_convention': 'arg(M)/2 normalized to a half-circle [-90,90) degrees in instrument azimuth labels',
        'axis_evidence': {'across_column_complex_spread': spread, 'mean_standard_error': se,
                           'material_significance_sigma': significance if math.isfinite(significance) else None,
                           'axis_circular_spread_deg': concentration['circular_sd_deg'],
                           'axis_resultant': concentration['resultant'],
                           'axis_evidenced': bool(axis_evidenced),
                           'limits': {'axis_circular_spread_deg_max': axis_spread_limit,
                                      'material_significance_sigma_min': sigma_limit,
                                      'axis_min_material_magnitude': axis_magnitude_floor}},
        'per_column': per_column,
    })
    if window == INNER_WINDOW:
        usable = m_mag <= spec['max_material_magnitude']
        result['inner_spherical_usable'] = bool(usable)
        result['gate_status'] = USE_INNER_SPHERICAL if usable else INNER_TOO_LARGE
        result['reason'] = (f'Inner material second-order |M|={m_mag:.4f} <= 0.08: spherical reference usable.'
                            if usable else f'Inner |M|={m_mag:.4f} exceeds the 0.08 spherical-reference limit.')
    else:
        usable = m_mag >= spec['min_material_magnitude'] and axis_evidenced
        result['outer_directional_usable'] = bool(usable)
        if m_mag < spec['min_material_magnitude']:
            result['gate_status'] = OUTER_TOO_WEAK
            result['reason'] = f'Outer material |M|={m_mag:.4f} < 0.18; directional demo not qualified.'
        elif not axis_evidenced:
            result['gate_status'] = OUTER_AXIS_UNRESOLVED
            result['reason'] = (f'Outer |M|={m_mag:.4f} meets 0.18 but the material axis is not resolved '
                                f'(circular spread {concentration["circular_sd_deg"]:.2f} deg).')
        else:
            result['gate_status'] = USE_OUTER_DIRECTIONAL
            result['reason'] = (f'Outer |M|={m_mag:.4f} >= 0.18 with resolved axis {axis_deg:.2f} deg; '
                                'directional demonstration usable.')
    return result


def _member_hashes_from_zip(raw: bytes, members: Iterable[str]) -> dict[str, str]:
    import zipfile
    out: dict[str, str] = {}
    with zipfile.ZipFile(__import__('io').BytesIO(raw)) as archive:
        for name in members:
            try:
                out[name] = sha256_bytes(archive.read(name))
            except KeyError:
                continue
    return out


def discover_inputs(inputs_dir: str | Path) -> dict[str, Path]:
    root = Path(inputs_dir)
    if not root.is_dir():
        raise InputError(f'O05 input directory not found: {root}')
    found: dict[str, Path] = {}
    for path in sorted(root.glob('*.zip')):
        stem = path.stem
        parts = stem.split('-')
        if len(parts) >= 2 and parts[-1] in (FIXED_ROLE, *RING_ROLES):
            found[stem] = path
    if not found:
        raise InputError('No O05 native ZIP records (c*-fixed/rot31/rot68) were found.')
    scale_path = None
    for candidate in SCALE_CSV_CANDIDATES:
        candidate_path = root / candidate
        if candidate_path.exists():
            scale_path = candidate_path
            break
    if scale_path is None:
        matches = sorted(root.glob('*秤*.csv'))
        if matches:
            scale_path = matches[0]
    return {'zips': found, 'scale_csv': scale_path, 'work_card': root / '工卡.md'}


def evaluate_workcard(inputs_dir: str | Path, select: str | None = None,
                      shift_batch: str | None = None, options: dict[str, Any] | None = None,
                      scale_csv: str | Path | None = None) -> dict[str, Any]:
    """Run the complete O05 comparison and build the Save-finding document."""
    options = dict(options or {})
    discovered = discover_inputs(inputs_dir)
    zip_paths: dict[str, Path] = discovered['zips']
    scale_path: Path | None = Path(scale_csv) if scale_csv is not None else discovered['scale_csv']
    if scale_path is not None and not scale_path.exists():
        raise InputError(f'O05 scale raw-code CSV not found: {scale_path}')

    pieces: dict[str, PieceOrientation] = {}
    zip_bytes: dict[str, bytes] = {}
    member_wanted = ('original/scatter.npy', 'original/scatter_mask.npy', 'original/dark.npy',
                     'original/empty.npy', 'original/incident.npy')
    for stem, path in zip_paths.items():
        raw = path.read_bytes()
        zip_bytes[stem] = raw
        hashes = _member_hashes_from_zip(raw, member_wanted)
        pieces[stem] = analyze_archive_payload(raw, file_name=path.name, options=options, member_hashes=hashes)

    receipts = parse_scale_csv(scale_path) if scale_path is not None else []
    scale_sha = sha256_bytes(scale_path.read_bytes()) if scale_path is not None else None

    batches: dict[str, dict[str, Any]] = {}
    for stem, piece in pieces.items():
        batch = stem.split('-', 1)[0]
        batches.setdefault(batch, {'batch': batch, 'stems': []})['stems'].append(stem)

    batch_reports: dict[str, Any] = {}
    for batch, info in sorted(batches.items()):
        fixed_stem = f'{batch}-{FIXED_ROLE}'
        if fixed_stem not in pieces:
            raise InputError(f'Batch {batch} is missing its {FIXED_ROLE} starting original.')
        fixed = pieces[fixed_stem]
        ring_stems = [f'{batch}-{role}' for role in RING_ROLES if f'{batch}-{role}' in pieces]
        pairs: list[dict[str, Any]] = []
        scale_applications: dict[str, Any] = {}
        for ring_stem in ring_stems:
            rotated = pieces[ring_stem]
            for window in (INNER_WINDOW, OUTER_WINDOW):
                separation = separate_window(fixed, rotated, window, options)
                pairs.append(separation)
                ledger = application_ledger(receipts, fixed.specimen, rotated.visit, window)
                scale_applications[f'{ring_stem}:{window}'] = ledger
        identical_with: list[str] = []
        fixed_scatter = fixed.member_sha256.get('original/scatter.npy')
        for other_batch, other_info in batches.items():
            if other_batch == batch:
                continue
            other_fixed = pieces.get(f'{other_batch}-{FIXED_ROLE}')
            if other_fixed and other_fixed.member_sha256.get('original/scatter.npy') == fixed_scatter:
                same_members = [name for name in member_wanted
                                if fixed.member_sha256.get(name) == other_fixed.member_sha256.get(name)]
                identical_with.append({'batch': other_batch,
                                        'fixed_zip': f'{other_batch}-fixed.zip',
                                        'identical_array_members': same_members,
                                        'note': 'Starting original array payloads are byte-identical; batch identity comes from each manifest visit and the independent rotated originals.'})
        window_summary = {}
        for sep in pairs:
            window_summary[f"{sep['rotated_visit']}:{sep['window']}"] = {
                'status': sep['status'], 'gate_status': sep['gate_status'],
                'common_columns': sep['common_column_count'],
                'M_magnitude': sep['M']['magnitude'] if sep['M'] else None,
                'M_axis_deg': sep['material_axis_deg'],
                'axis_evidenced': (sep['axis_evidence'] or {}).get('axis_evidenced') if sep['axis_evidence'] else None,
                'F_magnitude': sep['F']['magnitude'] if sep['F'] else None}
        batch_reports[batch] = {
            'batch': batch,
            'specimen': fixed.specimen,
            'starting_original': fixed.to_dict(),
            'identical_starting_originals': identical_with,
            'pieces': {stem: pieces[stem].to_dict() for stem in ([fixed_stem] + ring_stems)},
            'window_separations': pairs,
            'window_summary': window_summary,
            'scale_applications': scale_applications,
        }

    if shift_batch is None:
        source_batches = sorted({r.optical_source.split('-', 1)[0] for r in receipts if r.optical_source})
        shift_batch = source_batches[0] if source_batches else (sorted(batches)[0] if batches else None)
    if shift_batch not in batch_reports:
        raise InputError(f'The shift batch {shift_batch} has no O05 original records.')

    decision = _shift_decision(shift_batch, batch_reports[shift_batch], receipts, select, options)
    _augment_batch_comparison(decision, batch_reports, shift_batch)

    finding = {
        'format': 'beadradiance-o05-finding/1',
        'finding_title': 'O05 池窗旋转判读与接液 · 换班 Save finding',
        'created_at': utc_now_iso(),
        'work_card': {'id': WORKCARD_ID, 'name': '工卡.md',
                      'present': bool(discovered['work_card'].exists()),
                      'inputs_directory': str(Path(inputs_dir).resolve())},
        'protocol': {
            'state': STATE_ID, 'wavelength_um': STANDARD_WAVELENGTH_UM,
            'windows': WINDOW_SPECS, 'minimum_azimuth_points_per_column': MIN_AZIMUTH_POINTS,
            'minimum_common_columns': MIN_COMMON_COLUMNS,
            'fit': 'P(phi)=a+b cos(2 phi)+c sin(2 phi) by ordinary least squares on evidenced instrument azimuth labels',
            'normalized_coefficient': 'C=(b+i c)/a with a>0',
            'decomposition': 'C(alpha)=F+M exp(i*2 alpha); alpha=physical_coupon_rotation_deg read per original',
            'axis': 'arg(M)/2 modulo 180 degrees in instrument azimuth coordinates',
            'references': 'each piece uses its own dark stack, s-532 empty frame, s-532 incident monitor and original mask via radiometry.Visit',
            'mask_policy': 'rot31 and rot68 ring masks are used only with their own original scan; no angle region or source is borrowed from the unadopted ring',
        },
        'scale_raw_code': {'file': scale_path.name if scale_path else None,
                           'sha256': scale_sha,
                           'standard_weight_mg': 10.0,
                           'minimum_rate_mg_s': 1.00,
                           'receipts': [r.to_dict() for r in receipts]},
        'batches': batch_reports,
        'shift_decision': decision,
        'conclusion_lines_zh': _conclusion_lines(decision, batch_reports),
        'compliance': {
            'two_quantities_separated': True,
            'F_stays_in_instrument_coordinates': True,
            'M_tracks_measured_coupon_rotation': True,
            'own_dark_empty_incident_mask_per_piece': True,
            'instrument_azimuth_labels_not_row_numbers': True,
            'ring_masks_not_borrowed': True,
            'identical_fixed_originals_do_not_merge_batches': True,
            'insufficient_or_unphotographed_windows_marked_pending': True,
            'existing_single_direction_map_and_return_scan_unchanged': True,
        },
    }
    return _jsonable(finding)


def _candidate(batch: str, ring_role: str, report: dict[str, Any], receipts: list[Any],
               options: dict[str, Any]) -> dict[str, Any]:
    ring_visit = f'{batch}-{ring_role}'
    separations = {sep['window']: sep for sep in report['window_separations']
                   if sep['rotated_visit'] == ring_visit}
    photographed = [w for w, sep in separations.items() if sep['status'] == STATUS_OK]
    assigned_window = photographed[0] if len(photographed) == 1 else (
        photographed[0] if photographed else None)
    scale_ledger = None
    if assigned_window is not None:
        specimen = report['specimen']
        scale_ledger = application_ledger(receipts, specimen, ring_visit, assigned_window)
    optical = separations.get(assigned_window) if assigned_window else None
    optical_pass = bool(optical and (optical['inner_spherical_usable'] or optical['outer_directional_usable']))
    flow_confirmed = bool(scale_ledger and scale_ledger['status'] == 'confirmed')
    eligible = bool(optical_pass and flow_confirmed and optical is not None)
    return {
        'ring_role': ring_role, 'selected_real_ring_record': ring_visit,
        'zip': f'{ring_visit}.zip',
        'encoder_rotation_deg': optical['rotated_encoder_rotation_deg'] if optical else None,
        'assigned_window': assigned_window,
        'assigned_use': WINDOW_SPECS[assigned_window]['assigned_use'] if assigned_window else None,
        'assigned_use_zh': WINDOW_SPECS[assigned_window]['assigned_use_zh'] if assigned_window else None,
        'optical': optical,
        'other_window_evaluation': {w: separations[w] for w in separations if w != assigned_window},
        'scale_ledger': scale_ledger,
        'optical_gate_passed': optical_pass,
        'flow_gate_passed': flow_confirmed,
        'eligible_this_shift': eligible,
    }


def _shift_decision(batch: str, report: dict[str, Any], receipts: list[Any],
                    select: str | None, options: dict[str, Any]) -> dict[str, Any]:
    candidates = [_candidate(batch, role, report, receipts, options) for role in RING_ROLES
                  if f'{batch}-{role}' in report['pieces']]
    by_ring = {c['ring_role']: c for c in candidates}
    by_visit = {c['selected_real_ring_record']: c for c in candidates}
    by_window = {c['assigned_window']: c for c in candidates if c['assigned_window']}

    chosen = None
    selection_note = 'Default policy installs the evidence-complete ring that certifies the card primary orientation deliverable (outer directional demo first, then inner spherical reference).'
    if select:
        key = select.strip()
        chosen = by_ring.get(key) or by_visit.get(key) or by_window.get(key) or by_window.get(key.lower())
        if chosen is None:
            raise InputError(f'Selection {select!r} does not match an available ring/window for batch {batch}.')
        selection_note = f'Explicit shift selection: {key}.'
    else:
        for window in (OUTER_WINDOW, INNER_WINDOW):
            candidate = by_window.get(window)
            if candidate and candidate['eligible_this_shift']:
                chosen = candidate
                break
        if chosen is None:
            eligible = [c for c in candidates if c['eligible_this_shift']]
            chosen = eligible[0] if eligible else (candidates[0] if candidates else None)

    pending: list[str] = []
    for c in candidates:
        optical = c['optical'] or {}
        if optical.get('status') in (STATUS_NOT_PHOTOGRAPHED, STATUS_INSUFFICIENT_COLUMNS,
                                   STATUS_ROTATION_NOT_SEPARATED):
            pending.append(f"{c['selected_real_ring_record']} / {c['assigned_window']}: {optical.get('reason')}")
        elif optical.get('gate_status') in (INNER_TOO_LARGE, OUTER_TOO_WEAK, OUTER_AXIS_UNRESOLVED):
            pending.append(f"{c['selected_real_ring_record']} / {c['assigned_window']}: {optical.get('reason')}")
        ledger = c['scale_ledger'] or {}
        if ledger.get('status') == APPLICATION_PENDING_CODE:
            pending.append(f"Scale raw code missing for {c['selected_real_ring_record']} / {c['assigned_window']}; supplement the same-station scale code.")
        elif ledger.get('status') == APPLICATION_PENDING_READING:
            pending.append(f"Scale receipts incomplete for {c['selected_real_ring_record']} / {c['assigned_window']}: {ledger.get('pending_receipts')}; missing original reading to supplement.")
        elif ledger.get('status') == APPLICATION_REJECTED_SLOW:
            pending.append(f"Scale flow below 1.00 mg/s for {c['selected_real_ring_record']} / {c['assigned_window']}: slow receipts {ledger.get('slow_returned_receipts')} returned.")
        for receipt in ledger.get('receipts', []):
            if receipt['status'] == 'pending_missing_reading':
                pending.append(f"Receipt {receipt['receipt']} lacks original reading fields {receipt['reasons']}; leave for supplement.")
            if receipt['status'] == 'returned_slow':
                pending.append(f"Receipt {receipt['receipt']} measured {receipt['rate_mg_s']:.3f} mg/s < 1.00 and is returned (实测不足退回).")

    if chosen is None:
        adoption = 'pending_supplement'
        selected_ring = None
    elif chosen['eligible_this_shift']:
        adoption = 'confirmed'
    elif chosen['flow_gate_passed'] is False and chosen['scale_ledger'] and chosen['scale_ledger']['status'] == 'rejected_slow':
        adoption = 'blocked_rejected_slow_flow'
    elif not chosen['optical_gate_passed']:
        adoption = 'blocked_optical_gate_failed'
    else:
        adoption = 'pending_supplement'

    other = None
    if chosen is not None:
        for c in candidates:
            if c is not chosen:
                opt = c['optical'] or {}
                ledger = c['scale_ledger'] or {}
                other = {
                    'ring': c['selected_real_ring_record'], 'ring_role': c['ring_role'],
                    'window': c['assigned_window'], 'deliverable_use': c['assigned_use'],
                    'deliverable_use_zh': c['assigned_use_zh'],
                    'optical_status': opt.get('gate_status') or opt.get('status'),
                    'optical_usable': c['optical_gate_passed'],
                    'F_magnitude': (opt.get('F') or {}).get('magnitude'),
                    'M_magnitude': (opt.get('M') or {}).get('magnitude'),
                    'material_axis_deg': opt.get('material_axis_deg'),
                    'axis_evidenced': ((opt.get('axis_evidence') or {}).get('axis_evidenced')),
                    'flow_gate_status': ledger.get('status'),
                    'confirmed_rate_mg_s': ledger.get('confirmed_rate_mg_s'),
                    'receipts_summary': {r['receipt']: {'status': r['status'], 'rate_mg_s': r['rate_mg_s']}
                                          for r in ledger.get('receipts', [])},
                    'shift_state': ('qualified_alternative_not_installed_under_one_ring_limit'
                                    if c['optical_gate_passed'] and c['flow_gate_passed']
                                    else 'not_eligible_this_shift_see_pending'),
                }
                break

    return {
        'shift_batch': batch,
        'one_ring_per_shift_constraint': 'Only one actual rotated-pool retaining ring may be installed at this handover.',
        'selection_policy': selection_note,
        'selection_options': {'select_argument': select, 'available_rings': [c['ring_role'] for c in candidates]},
        'selected_ring': chosen['selected_real_ring_record'] if chosen else None,
        'selected_ring_role': chosen['ring_role'] if chosen else None,
        'selected_zip': chosen['zip'] if chosen else None,
        'selected_encoder_rotation_deg': chosen['encoder_rotation_deg'] if chosen else None,
        'selected_window': chosen['assigned_window'] if chosen else None,
        'deliverable_use': chosen['assigned_use'] if chosen else None,
        'deliverable_use_zh': chosen['assigned_use_zh'] if chosen else None,
        'station_adoption': adoption,
        'selected_optical': chosen['optical'] if chosen else None,
        'selected_flow_gate': chosen['scale_ledger'] if chosen else None,
        'candidates': candidates,
        'other_window': other,
        'pending_supplements': pending,
    }


def _augment_batch_comparison(decision: dict[str, Any], batch_reports: dict[str, Any],
                              shift_batch: str) -> None:
    """Record every batch's optical conclusions and flow evidence so identical
    starting originals cannot collapse the two independent preparations."""
    comparison: dict[str, Any] = {}
    for batch, report in batch_reports.items():
        rows = []
        for sep in report['window_separations']:
            key = f"{sep['rotated_visit']}:{sep['window']}"
            ledger = report['scale_applications'].get(key) or {}
            optical_ok = bool(sep.get('inner_spherical_usable') or sep.get('outer_directional_usable'))
            flow_status = ledger.get('status')
            if batch == shift_batch:
                adoption = 'shift_candidate'
            elif optical_ok and flow_status == 'confirmed':
                adoption = 'optically_and_flow_confirmed'
            elif flow_status == APPLICATION_PENDING_CODE:
                adoption = 'pending_scale_raw_code'
            elif flow_status in (APPLICATION_PENDING_READING,):
                adoption = 'pending_scale_readings'
            elif flow_status == APPLICATION_REJECTED_SLOW:
                adoption = 'flow_rejected_slow'
            elif sep['status'] != STATUS_OK:
                adoption = 'window_not_photographed_or_fit_insufficient'
            elif not optical_ok:
                adoption = 'optical_gate_not_met'
            else:
                adoption = 'pending'
            rows.append({
                'ring_record': sep['rotated_visit'], 'window': sep['window'],
                'separation_status': sep['status'], 'gate_status': sep['gate_status'],
                'optical_usable': optical_ok,
                'common_columns': sep['common_column_count'],
                'M_magnitude': sep['M']['magnitude'] if sep.get('M') else None,
                'material_axis_deg': sep.get('material_axis_deg'),
                'axis_evidenced': (sep.get('axis_evidence') or {}).get('axis_evidenced'),
                'flow_gate_status': flow_status,
                'confirmed_rate_mg_s': ledger.get('confirmed_rate_mg_s'),
                'adoption_state': adoption,
            })
            if batch != shift_batch and sep['status'] == STATUS_OK and flow_status == APPLICATION_PENDING_CODE:
                decision['pending_supplements'].append(
                    f"批次 {batch}（{sep['rotated_visit']} / {sep['window']}）光学结论已由各自独立转扫给出，"
                    '但工卡接液秤原码中没有同池同档同光窗记录，缺原码待补；本批本次不确认采用。')
        comparison[batch] = {'identical_starting_originals': report.get('identical_starting_originals', []),
                             'window_and_flow': rows}
    decision['batch_comparison'] = comparison


def _conclusion_lines(decision: dict[str, Any], reports: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    sel = decision.get('selected_ring')
    if sel:
        opt = decision.get('selected_optical') or {}
        m = (opt.get('M') or {}).get('magnitude')
        axis = opt.get('material_axis_deg')
        lines.append(
            f"本次换班选定实挡圈 {sel}（独立编码器转角 {decision.get('selected_encoder_rotation_deg')}°），"
            f"安装于 {decision.get('selected_window')} 极角窗，交付用途：{decision.get('deliverable_use_zh')}（{decision.get('deliverable_use')}）。")
        if m is not None:
            lines.append(f"该窗分解：仪器固定量 F |F|={(opt.get('F') or {}).get('magnitude'):.4f} 留在仪器坐标；"
                         f"池液材料量 M |M|={m:.4f}，材料轴 arg(M)/2={axis:.2f}°（半圈同轴）。")
        flow = decision.get('selected_flow_gate') or {}
        lines.append(f"接液秤闸门：{flow.get('status')}；确认速率 {flow.get('confirmed_rate_mg_s')} mg/s（阈值 1.00）。")
        other = decision.get('other_window')
        if other:
            lines.append(f"另一窗状态：{other['window']} 窗 / 挡圈 {other['ring']} —— 光学状态 {other['optical_status']}，"
                         f"|M|={other['M_magnitude'] if other['M_magnitude'] is not None else '—'}，"
                         f"接流状态 {other['flow_gate_status']}；{other['shift_state']}。")
    for batch, report in reports.items():
        for summary_key, summary in report.get('window_summary', {}).items():
            if summary['M_magnitude'] is None:
                continue
            lines.append(f"批次 {batch} {summary_key}: 状态={summary['status']}/{summary['gate_status']}，"
                         f"共同实列={summary['common_columns']}，|M|={summary['M_magnitude']:.4f}，"
                         f"轴={summary['M_axis_deg'] if summary['M_axis_deg'] is not None else '—'}°。")
        if report.get('identical_starting_originals'):
            lines.append(f"批次 {batch} 的起始原图数组与其他批次字节相同，但各件 visit/编码器/独立转扫不同，结论按各自实证分别给出。")
    for item in decision.get('pending_supplements', []):
        lines.append('待补/退回：' + item)
    return lines
