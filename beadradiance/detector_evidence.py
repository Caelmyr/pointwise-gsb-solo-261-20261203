"""Read physically independent camera evidence for code validity, clock drift, and gain."""
from dataclasses import dataclass

import numpy as np

from .layers import Reason, mark
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class DarkTransfer:
    shift: np.ndarray
    scatter: np.ndarray
    held_code: np.ndarray
    count: np.ndarray
    flags: np.ndarray
    report: dict


def reject_artifacts(values, masks, floor, ceiling):
    return masks & (values >= floor) & (values < ceiling)


def pooled_prior(values, support, floor):
    count = support.sum(axis=0)
    baseline = np.divide((values*support).sum(axis=0), count,
                         out=np.zeros(values.shape[1:]), where=count>0)
    error = np.where(support, values-baseline, 0.)
    size = np.maximum(count-1,1)
    variance = np.square(error).sum(axis=0) / size
    return baseline, np.maximum(variance, floor), count


def discover_dark_drift(view):
    capture = view.capture
    options = view.options
    targets = capture.arrays['dark'].astype(float)
    if len(targets) < 3:
        raise InputError('Three ordered dark originals are required to leave a dark image outside the calibration.')
    chosen = int_value(options.get('dark_transfer_held_frame',len(targets)-1),
                       'Recorded dark observation held outside the estimate', 1, len(targets)-1)
    minimum = int_value(options.get('dark_transfer_minimum_training_frames',2),
                        'Independent prior dark records per detector site', 2, chosen) if chosen>1 else 2
    if chosen < minimum:
        raise InputError('Keep two earlier dark originals to establish detector transfer without hindsight.')
    bound = float_value(options.get('dark_transfer_allowable_significance',5.),
                         'Independent camera dark drift bound in sigma', .5, 40.)
    support = reject_artifacts(targets, capture.arrays['dark_mask'], 1., view.visit.detector.saturation)
    train = slice(None,chosen)
    tolerance = float_value(options.get('dark_transfer_read_error_floor_adu', 2.),
                            'Repeat-observation dark allowance ADU', .1, 80.)
    base, noise, count = pooled_prior(targets[train], support[train], tolerance ** 2)
    present = support[chosen]
    shift = targets[chosen] - base
    conditional = np.sqrt(noise * (1. + 1./np.maximum(count,1)))
    sd = np.divide(shift, conditional, out=np.zeros(shift.shape), where=present)
    flags = np.zeros(shift.shape,dtype=np.uint16)
    mark(flags,~present,Reason.PARTNER_MISSING)
    mark(flags,count<minimum,Reason.MISSING_DARK)
    extreme = (flags==0) & (np.abs(sd)>bound)
    records = capture.frame_records('dark')
    active = flags==0
    report = {'conditional_observation_model':'One independently held camera code against the mean and scatter of prior exposed-dark codes.',
              'held_camera_dark_source':records[chosen],
              'actually_earlier_dark_sources':records[:chosen],
              'active_camera_native_receipt_cells':int(active.sum()),
              'valid_dark_actual_unexpected_sites':int(extreme.sum()),
              'measured_median_dark_residue_adu':float(np.median(shift[active])) if active.any() else None,
              'conditional_prediction_sigma_floor_adu':tolerance,
              'physical_saturation_remains_an_exclusion':True}
    return DarkTransfer(shift,sd,targets[chosen],count,flags,report)


@dataclass(frozen=True)
class SupportAtlas:
    valid: np.ndarray
    floor: np.ndarray
    saturate: np.ndarray
    deficit: np.ndarray
    unsupported: np.ndarray
    solid: np.ndarray
    report: dict


def raw_state_support(visit,state,level):
    capture = visit.capture
    raw, kept = capture.frame(capture.index(state),'scatter')
    empty, empty_kept = capture.frame(state.empty_frame,'empty')
    incident, incident_kept = capture.frame(state.incident_frame,'incident')
    detector = visit.detector
    available = kept & empty_kept & incident_kept
    floor = available & (raw <= detector.floor)
    ceiling = available & ((raw>=detector.saturation)|(empty>=detector.saturation)|(incident>=detector.saturation))
    reference = available & (incident-detector.bias < level)
    qualified = visit.state(state).valid
    return available,floor,ceiling,reference,qualified


def atlas(view):
    options = view.options
    states = view.capture.states
    dose = float_value(options.get('support_atlas_reference_level_adu',235.),'Native reference floor ADU',1.,65000.)
    n = np.zeros(view.capture.shape,dtype=int)
    c,f,o,m,q = np.zeros_like(n),np.zeros_like(n),np.zeros_like(n),np.zeros_like(n),np.zeros_like(n)
    area = view.visit.geometry.steradians
    details = []
    for state in states:
        available, floor, clipped, weak, qualified = raw_state_support(view.visit,state,dose)
        n += available
        f += floor
        c += clipped
        o += weak
        m += ~available
        q += qualified
        details.append({'optical_state':state.public(),'clipped_original_sites':int(clipped.sum()),
                        'actual_missing_camera_triples':int(np.count_nonzero(~available)),
                        'original_floor_camera_sites':int(floor.sum()),
                        'weak_incident_reference_sites':int(weak.sum()),
                        'qualified_original_scattering_solid_angle_sr':float(area[qualified].sum())})
    return SupportAtlas(q,f,c,o,m,area*(q>0),{
        'original_state_support_receipts':details,
        'hull_physically_observable_in_any_state_sr':float(area[q>0].sum()),
        'hull_physically_observed_in_every_state_sr':float(area[q==len(states)].sum()),
        'actually_observed_intersection_cells':int((q==len(states)).sum()),
        'original_code_adus_and_signed_physical_scattering_have_distinct_support':True,
        'clipping_and_reference_counts_can_overlap':True})


@dataclass(frozen=True)
class MonitorDrift:
    start: np.ndarray
    returned: np.ndarray
    relative: np.ndarray
    transfer_residual: np.ndarray
    flags: np.ndarray
    report: dict


def _support(visit, index):
    plane, allowed = visit.capture.frame(index,'incident')
    calibration = visit.detector
    net = plane.astype(float) - calibration.bias
    use = allowed & (plane<calibration.saturation) & (net>0.) & (calibration.support_flags==0)
    variance = plane.astype(float) + calibration.read_variant
    return net,variance,use


def _linear_drift(first, target, var_first, var_target, keep, floor):
    near = first[keep]
    far = target[keep]
    if len(far) < 8:
        raise InputError('At least eight original incident monitor sites are needed for physical dose transfer.')
    ratio = np.median(far / near)
    noise = np.sqrt(var_target + ratio ** 2 * var_first + floor ** 2)
    model = np.zeros(first.shape)
    hold = keep.copy()
    for _ in range(3):
        weights = np.where(hold,1./noise**2,0.)
        calculated = np.sum(weights*first*target) / np.sum(weights*first*first)
        model = calculated*first
        hold = keep & (np.abs(target-model)<=4.5*noise)
        if hold.sum() < 8:
            raise InputError('A single physical monitor dose ratio cannot be tested at sufficient matching first and final sites.')
    return calculated, target-model, noise, hold


def light_drift(view):
    options = view.options
    frames = view.capture.arrays['incident']
    if len(frames) < 2:
        raise InputError('A measured monitor change needs two original incident-light photographs.')
    first_index = int_value(options.get('light_monitor_first_frame',0),
                            'First actual incident monitor',0,len(frames)-2)
    second_index = int_value(options.get('light_monitor_second_frame',len(frames)-1),
                             'Later actual incident monitor',first_index+1,len(frames)-1)
    absolute = float_value(options.get('light_monitor_unshared_allowance_adu',10.),
                           'Independent monitored shot-error allowance',.1,300.)
    first,var0,valid0 = _support(view.visit,first_index)
    second,var1,valid1 = _support(view.visit,second_index)
    shared = valid0 & valid1
    ratio,residual,sigma,coherent = _linear_drift(first,second,var0,var1,shared,absolute)
    local = np.divide(second,first,out=np.zeros(first.shape),where=shared)-ratio
    flags = np.where(shared,0,int(Reason.PARTNER_MISSING))
    records = view.capture.frame_records('incident')
    result = {'actual_earlier_monitor_receipt':records[first_index],
              'actual_later_monitor_receipt':records[second_index],
              'conditional_dose_drift_ratio':float(ratio),
              'mutually_witnessed_monitor_sites':int(shared.sum()),
              'native_illumination_transfer_coherent_sites':int(coherent.sum()),
              'actual_local_disagreement_sites':int((shared & ~coherent).sum()),
              'actual_measurement_typical_transfer_residual_adu':float(np.median(np.abs(residual[shared]))),
              'actual_prediction_noise_median_adu':float(np.median(sigma[shared]))}
    return MonitorDrift(first,second,local,residual,flags,result)
