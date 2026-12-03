"""Propagate real blank, assembly, and blocked sample uncertainty for coaxial receipts."""
from dataclasses import dataclass

import numpy as np

from . import pupil
from .layers import Reason, mark
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class IntegratedPower:
    power: float
    stochastic_variance: float
    calibration_gradient: np.ndarray
    row: dict


@dataclass(frozen=True)
class Receipt:
    baseline: np.ndarray
    target: np.ndarray
    difference: np.ndarray
    standard_error: np.ndarray
    threshold_support: np.ndarray
    flags: np.ndarray
    report: dict


def _noise_and_offsets(capture, options):
    if 'pupil-dark' not in capture.arrays:
        raise InputError('Independent near-angle camera dark exposures are required.')
    dark = capture.arrays['pupil-dark'].astype(float)
    existing = capture.arrays['pupil-dark_mask']
    ceiling = int_value(options.get('pupil_camera_ceiling_adu',65500),'Pupil detector clipping ADU',1,65535)
    observed = existing & (dark < ceiling)
    counts = observed.sum(axis=0)
    estimated = np.sum(np.where(observed,dark,0.),axis=0) / np.maximum(counts,1)
    error = np.where(observed,dark-estimated,0.)
    variability = np.sum(error**2,axis=0)/np.maximum(counts*(counts-1),1)
    return estimated,variability,counts>=2,ceiling


def _images(capture,options):
    dark, var, keep, top = _noise_and_offsets(capture, options)
    picks = pupil._metadata(capture,options)
    groups = {}
    for role, (index, record) in picks.items():
        value, present = capture.frame(index,'pupil')
        factor = 1./record.incident_adu
        rate = (value.astype(float)-dark)*factor
        shot = value.astype(float)*factor**2
        support = keep & present & (value<top)
        groups[role] = (rate, shot, support, factor, record.public())
    return groups,var


def original_power(image, expected):
    rate, shot, valid, factor, source = image
    support = expected & valid
    use = float(np.sum(rate[support]))
    stochastic = float(np.sum(shot[support]))
    gradient = -factor * support.astype(float)
    return IntegratedPower(use, stochastic, gradient, {'optical_source_frame':source,
                           'covered_cells':int(support.sum()),'pupil_cells':int(expected.sum()),
                           'raw_power_relative_to_own_incident':use})


def _uncertain_ratio(numerator, subtraction, divisor, variance, confidence):
    residual = numerator.power-subtraction.power
    power = divisor.power
    if power<=0.:
        raise InputError('Actual blank light through the selected original pupil must be positive.')
    nominal = residual/power
    sensitivity = ((numerator.calibration_gradient-subtraction.calibration_gradient)
                   -nominal*divisor.calibration_gradient)/power
    common = np.sum(np.square(sensitivity)*variance)
    noise = (numerator.stochastic_variance+subtraction.stochastic_variance+nominal**2*divisor.stochastic_variance)/power**2
    sd = float(np.sqrt(common+noise))
    support = [nominal-confidence*sd,nominal+confidence*sd]
    return nominal,sd,support,float(common)


def read(capture, options):
    images, variance = _images(capture, options)
    if not {'blank','assembled','ballistic'}<=images.keys():
        raise InputError('Dark-aware comparison needs separate native blank, ballistic, and assembly images.')
    field = pupil.read(capture,options)
    angle = capture.arrays['pupil-angle-deg']
    expected = np.broadcast_to(angle<=field.used_radius_deg,variance.shape)
    shared = expected.copy()
    for name in ('blank','assembled','ballistic'):
        shared &= images[name][2]
    if not shared.any():
        raise InputError('All three pupil camera records must witness actual common cells.')
    minimum = float_value(options.get('precision_minimum_original_cells', .999),
                          'Minimum mutually backed pupil cells', .1, 1.)
    ratio = float(shared.sum()/expected.sum())
    if ratio < minimum:
        raise InputError('Too few common original cells have blank, assembly and direct-source detector evidence.')
    confidence = float_value(options.get('precision_camera_sigma',3.),'Camera decision confidence sigma',.10,20.)
    ambient = float_value(options.get('pupil_maximum_ballistic_bias',.009),'Allowable original nonballistic excess', 1.e-5, .8)
    primary, secondary, target = (original_power(images[key],shared) for key in ('assembled','ballistic','blank'))
    mean,sd,reach,common = _uncertain_ratio(primary,secondary,target,variance,confidence)
    left,s_left,left_support,_ = _uncertain_ratio(secondary, IntegratedPower(0.,0.,np.zeros(shared.shape),{}),target,variance,confidence)
    assembled, shot_all, _, dose_all, _ = images['assembled']
    ballistic, shot_direct, _, dose_direct, _ = images['ballistic']
    blank, _, _, _, _ = images['blank']
    per_cell_sd = np.sqrt(shot_all+shot_direct+(dose_all-dose_direct)**2*variance)/target.power
    noise_level = (assembled-ballistic)/target.power
    decision = np.where(reach[1]<=ambient,1,np.where(reach[0]>ambient,3,2))
    gate = np.zeros(shared.shape,dtype=np.uint16)
    mark(gate,~expected,Reason.OUTSIDE_REGION)
    mark(gate,expected&~shared,Reason.PARTNER_MISSING)
    return Receipt(blank,assembled,noise_level,per_cell_sd,np.where(shared,decision,0),gate,
                   {'actual_detector_common_cells':int(shared.sum()),
                    'true_pupil_used_original_angular_radius_deg':field.used_radius_deg,
                    'original_common_optical_inputs':[one.row for one in (primary,secondary,target)],
                    'conditional_signed_nonballistic_excess':mean,
                    'independent_camera_conditional_ratio_sd':sd,
                    'conditional_ratio_interval':reach,
                    'shared_dark_contribution_to_excess_variance':common,
                    'ballistic_original_ratio':left,
                    'conditional_ballistic_ratio_sd':s_left,
                    'conditional_ballistic_interval':left_support,
                    'actual_conditional_contamination_threshold':ambient,
                    'decision_from_actual_supported_interval':['clear','unresolved','excess'][int(decision)-1]})


@dataclass(frozen=True)
class Repeatability:
    actual: np.ndarray
    reference: np.ndarray
    residual: np.ndarray
    sigma: np.ndarray
    flags: np.ndarray
    report: dict


def compare(first,second,options):
    if first.specimen!=second.specimen or first.input_hash==second.input_hash:
        raise InputError('Pupil stability needs a distinct independently returned original of the same specimen.')
    if first.arrays['pupil'].shape[1:]!=second.arrays.get('pupil',np.empty((0,))).shape[1:]:
        raise InputError('Only pupil camera fields with the same measured array dimensions can be compared directly.')
    if not np.allclose(first.arrays['pupil-angle-deg'],second.arrays['pupil-angle-deg'],atol=.001,rtol=0.):
        raise InputError('The two original near-angle camera calibrations differ; no exact per-cell repeat was claimed.')
    if first.pupil_geometry is not None or second.pupil_geometry is not None:
        raise InputError('Coaxial original cell comparison requires a documented common axis before independent pixel pairing.')
    previous, incoming = read(first,options), read(second,options)
    precision = np.hypot(previous.standard_error,incoming.standard_error)
    delta = incoming.difference-previous.difference
    combined = int(Reason.PARTNER_MISSING)
    common = (previous.flags==0)&(incoming.flags==0)
    flags = np.where(common,0,previous.flags|incoming.flags|combined)
    observed_diff = incoming.report['conditional_signed_nonballistic_excess']-previous.report['conditional_signed_nonballistic_excess']
    noise = float(np.hypot(incoming.report['independent_camera_conditional_ratio_sd'],previous.report['independent_camera_conditional_ratio_sd']))
    reserve = float_value(options.get('pupil_return_significance_sigma',3.),'Measured pupil followup significance',.1,20.)
    discriminant = {'delta_in_instrument_contamination':observed_diff,'distinct_dark_and_exposure_derived_variance':noise**2,
                    'confidence_interval':[observed_diff-reserve*noise,observed_diff+reserve*noise],
                    'actually_supported_shared_coaxial_original_cells':int(common.sum()),
                    'physically_changed_original_pixels':int(np.sum(common&(np.abs(delta)>reserve*precision))),
                    'initial_independent_ratio_receipt':previous.report,'separate_followup_ratio_receipt':incoming.report}
    return Repeatability(incoming.difference,previous.difference,delta,precision,flags,discriminant)
