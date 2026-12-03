"""Independent angular-calibration transfer and physically measured blank stability."""
from dataclasses import dataclass

import numpy as np

from . import angles, radiometry
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Transfer:
    actual_angle_delta: np.ndarray
    expected_uncertainty: np.ndarray
    old_original_angle: np.ndarray
    state: np.ndarray
    flags: np.ndarray
    detail: dict


def _coordinate_series(capture,destination,options):
    first=angles.read(capture,options)
    later=angles.read(destination,options)
    H,W=destination.shape
    initial=first.center_deg
    if W!=len(initial):
        raise InputError('The transferred angle calibration is only defined on the same original detector dimensions.')
    out=first.coverage&later.coverage
    flags=np.where(out,0,int(Reason.UNRESOLVED_GEOMETRY)).astype(np.uint16)
    return first,later,flags


def _marks_again(geom,actual):
    native=np.arange(len(geom.center_deg))
    return [{'current_actual_mark':one.public(),'former_predicted_angle_deg':float(np.interp(one.column,native,geom.center_deg)),
             'former_minus_actual_signed_angle_deg':float(np.interp(one.column,native,geom.center_deg)-one.angle_deg)}
            for one in actual.marks if one.held]


def compare(primary,earlier,options):
    current=primary.capture
    before=earlier.capture
    if current.input_hash==before.input_hash:
        raise InputError('Read a separately recorded original calibration reference.')
    original,actual,marks=_coordinate_series(before,current,options)
    tolerance=float_value(options.get('maximum_native_angle_transfer_error_deg',.16),'Allowed same-detector angular calibration movement',.00001,16.)
    uncertainty=np.hypot(original.theta_sd,actual.theta_sd)
    multi=float_value(options.get('native_angle_transfer_uncertainty_multiple',2.3),'Required difference confidence',.1,16.)
    abs_limit=uncertainty*multi
    shift=actual.center_deg-original.center_deg
    known=marks==0
    fail=known&(np.abs(shift)-abs_limit>tolerance)
    success=known&(np.abs(shift)+abs_limit<=tolerance)
    result=np.select((success,fail,known),(1,2,3),default=0)
    got=_marks_again(original,current)
    matched=_marks_again(actual,current)
    detail={'held_original_current_points_under_old_fit':got,'held_original_current_points_under_current_fit':matched,
            'current_original_witness_flipped':any(abs(row['former_minus_actual_signed_angle_deg'])>tolerance for row in got),
            'native_angle_transfer_tolerance_deg':tolerance,'independent_qualified_angular_columns':int(known.sum()),
            'physically_incompatible_angular_transfer_columns':int(fail.sum()),'verified_native_compatible_columns':int(success.sum()),
            'uncertain_native_angular_calibration_columns':int(np.count_nonzero(result==3)),
            'geometry_instances_separate_from_optical_signal':True}
    shape=current.shape
    raw=[shift,uncertainty,original.center_deg,result,marks]
    return Transfer(*(np.broadcast_to(r,shape) for r in raw),detail)


@dataclass(frozen=True)
class EmptyControl:
    independent_dark: np.ndarray
    actual_open_span: np.ndarray
    variation: np.ndarray
    drift: np.ndarray
    raw_supported_count: np.ndarray
    flags: np.ndarray
    evidence: dict


def empty_power(primary,options):
    capture=primary.capture
    state=primary.detector
    dark=state.bias
    empty=capture.arrays['empty'].astype(float)
    monitor=capture.arrays['incident'].astype(float)
    limit=float_value(options.get('independent_blank_minimum_incident_adu',200.),'Minimum independently measured incident light at a site',1.,65500.)
    draws=[]
    handled=[]
    report=[]
    for row in capture.states:
        q=empty[row.empty_frame]
        source=monitor[row.incident_frame]
        kept=(state.support_flags==0)&capture.arrays['empty_mask'][row.empty_frame]&capture.arrays['incident_mask'][row.incident_frame]
        kept &= (q<state.saturation)&(source<state.saturation)&(source-dark>limit)
        expected=(source-dark)*row.relative_exposure
        amount=np.divide(q-dark,expected,out=np.zeros(dark.shape),where=kept)
        draws.append(amount)
        handled.append(kept)
        report.append(row.public()|{'median_independent_empty_cell_return':float(np.median(amount[kept])) if kept.any() else None,
                         'actual_backed_original_cells':int(kept.sum())})
    if len(report)<2:
        raise InputError('Physically stable empty-cell analysis requires two independent wavelength or polarization originals.')
    values=np.stack(draws)
    keep=np.stack(handled)
    count=keep.sum(axis=0)
    n=float_value(options.get('empty_same_channel_allowed_span',.0015),'Independent sample empty-cell reference range tolerance',.000001,.6)
    center=np.sum(np.where(keep,values,0.),axis=0)/np.maximum(count,1)
    scale=np.sqrt(np.sum(np.where(keep,(values-center)**2,0.),axis=0)/np.maximum(count,1))
    minimum=np.min(np.where(keep,values,np.inf),axis=0)
    maximum=np.max(np.where(keep,values,-np.inf),axis=0)
    spread=np.where(count>=2,maximum,0.)-np.where(count>=2,minimum,0.)
    flags=state.support_flags.copy()
    mark(flags,count<2,Reason.PARTNER_MISSING)
    result=np.select(((flags==0)&(spread<=n),flags==0),(1,2),default=0)
    return EmptyControl(dark,center,scale,result,count,flags,{'empty_source_corrections':report,
                          'maximum_native_empty_fraction_span':n,'independently_qualified_empty_comparison_pixels':int(np.count_nonzero(flags==0)),
                          'physical_empty_original_radiance_drift_cells':int(np.count_nonzero(result==2)),
                          'empty_and_incident_frames_are_not_copies_of_scattering_results':True})
