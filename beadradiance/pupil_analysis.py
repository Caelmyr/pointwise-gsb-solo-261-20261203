"""Independent near-axis optical path contribution and exact aperture controls."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from . import pupil
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Contributors:
    scattered: np.ndarray
    stray: np.ndarray
    unexplained: np.ndarray
    certitude: np.ndarray
    flags: np.ndarray
    report: dict


def _independent_definitions(capture,options):
    lookup=pupil._metadata(capture,options)
    signals=pupil._originals(capture,lookup,options)
    if not {'sample-scatter','holder-glow'}<=signals.keys():
        raise InputError('Independent particle scatter and with-beam-blocked holder images are required.')
    return lookup,signals


def evidence(visit,options):
    capture=visit.capture
    result=pupil.read(capture,options)
    frames,source=_independent_definitions(capture,options)
    combined=source['assembled']
    one=source['ballistic']
    two=source['sample-scatter']
    three=source['holder-glow']
    present=combined[2]&one[2]&two[2]&three[2]
    actual=result.columns
    region=np.broadcast_to(actual,present.shape)
    bound=region&present
    difference=combined[0]-one[0]-two[0]-three[0]
    var=np.sqrt(combined[1]+one[1]+two[1]+three[1])
    guard=float_value(options.get('pupil_branch_uncertainty_multiple',3.5),'Independent optical branch fit significance',.01,18.)
    guessed=abs(difference)>guard*var
    flags=np.zeros(present.shape,dtype=np.uint16)
    mark(flags,~present,Reason.PARTNER_MISSING)
    mark(flags,~region,Reason.OUTSIDE_REGION)
    number=int(bound.sum())
    background=capture.frame(frames['holder-glow'][0],'pupil')[0]
    x,y=points(options.get('pupil_native_point',[capture.arrays['pupil'].shape[-1]//9,capture.arrays['pupil'].shape[-2]//2]),present.shape)
    doc=result.report|{'final_coupled_source_images':[frames[key][1].public() for key in ('assembled','ballistic','sample-scatter','holder-glow')],
        'joint_source_witnessed_pupil_sites':number,'physically_independently_witnessed_pupil_source_discrepancies':int(np.count_nonzero(bound&guessed)),
        'unexplained_original_power_after_all_independent_witnesses':float(np.sum(difference[bound])) if number else None,
        'unexplained_native_power_sigma':float(np.sqrt(np.sum(var[bound]**2))) if number else None,
        'unmodeled_pupil_signal_is_not_assigned_to_particles':True,
        'point_on_true_pupil':{'native_column_row':[x,y],'original_direct_holder_glow_adu':int(background[y,x]) if bound[y,x] else None,
          'witnessed_theta_deg':float(result.optical_angle_deg[x]),'unexplained_release_power':float(difference[y,x]) if bound[y,x] else None}}
    return Contributors(two[0],three[0],difference,var,flags,doc)


@dataclass(frozen=True)
class Beam:
    angular_observed: np.ndarray
    angular_model: np.ndarray
    cumulative: np.ndarray
    pulse_model: np.ndarray
    flags: np.ndarray
    report: dict


def _reference_geometry(capture,options):
    frame=pupil._metadata(capture,options)
    measured=pupil._originals(capture,frame,options)
    actual=capture.arrays['pupil-angle-deg']
    blank,uncertainty,keep=measured['blank']
    alongside=keep.all(axis=0)
    said=float_value(options.get('beam_reference_fit_maximum_deg',min(1.3,float(actual[-1]))),'Farthest physically native blank beam radius',float(actual[3]),float(actual[-1]))
    true=alongside&(actual<=said)
    if int(true.sum())<5:
        raise InputError('Physical blank beam calibration needs fully supported adjacent native annuli.')
    return actual,blank,uncertainty,keep,true,frame


def near_beam(visit,options):
    capture=visit.capture
    actual,blank,var,valid,ok,frames=_reference_geometry(capture,options)
    before=np.r_[0.,actual[:-1]]
    y=blank.sum(axis=0)
    error=np.sqrt(var.sum(axis=0))
    def profile(alpha,width):
        shifted=np.exp(-before**2/(2*width**2))-np.exp(-actual**2/(2*width**2))
        return alpha*shifted
    def residual(p):
        return ((profile(*p)-y)/np.maximum(error,.00006))[ok]
    r=least_squares(residual,(1.,.22),bounds=([.1,.005],[1.4,7.]))
    amplitude,width=r.x
    model=profile(amplitude,width)
    physical=np.cumsum(np.where(ok,y,0.))
    cumsum=np.cumsum(model)
    fraction=float_value(options.get('instrument_blank_required_power_fraction',.995),'Physical blank illumination requirement',.01,1.)
    cut=float(width*np.sqrt(-2.*np.log1p(-fraction/amplitude))) if 0<fraction<amplitude else None
    shape=blank.shape
    flags=np.where(valid&np.broadcast_to(ok,shape),0,int(Reason.PARTNER_MISSING)).astype(np.uint16)
    report={'actual_empty_beam_original_frame':frames['blank'][1].public(),'witnessed_scattering_angular_axis_deg':actual.tolist(),
         'independently_supported_pupil_blank_columns':int(ok.sum()),'conditional_gaussian_angular_sigma_deg':float(width),
         'fitted_relative_gaussian_normalization':float(amplitude),'model_relaxation_footprint_only':'Only independently recorded native blank annulus integrals were fit.',
         'predicted_physical_angle_at_required_power_deg':cut,'displayed_certified_required_fraction':fraction,
         'actual_blank_independent_whitened_fit_rms':float(np.sqrt(np.mean(r.fun**2))),'absolute_angular_support_remains_separate':True}
    return Beam(np.broadcast_to(y,shape),np.broadcast_to(model,shape),np.broadcast_to(physical,shape),np.broadcast_to(cumsum,shape),flags,report)


def incoming_return(first,second,options):
    a=first.capture
    b=second.capture
    if a.input_hash==b.input_hash or a.specimen!=b.specimen:
        raise InputError('Choose a separately recorded receiving bench for the same specimen.')
    a0=pupil.read(a,options)
    a1=pupil.read(b,options)
    w=a0.used_radius_deg
    v=a1.used_radius_deg
    if abs(w-v)>float_value(options.get('pupil_return_radius_allowance_deg',.02),'Actual original pupil remount tolerance',.0001,2.):
        raise InputError('The independent bench does not physically match the checked pupil radius.')
    if not np.array_equal(a0.optical_angle_deg,a1.optical_angle_deg) or a0.flags.shape!=a1.flags.shape:
        raise InputError('This direct primary comparison requires the same surveyed receiving detector angle and sector grid.')
    state0=a0.report
    state1=a1.report
    original=state0['independently_observed_assembled_excess_ratio']
    distinct=state1['independently_observed_assembled_excess_ratio']
    err=state1['independent_original_shot_sd_for_excess']
    limit=state1['ballistic_independence_threshold']
    if distinct is None or err is None:
        actual='missing'
    elif abs(distinct)-2.*err>limit:
        actual='reject'
    elif abs(distinct)+2.*err<=limit:
        actual='accept'
    else:
        actual='uncertain'
    data=a1.glare-a0.glare
    report={'actual_initial_pupil':state0,'independent_received_pupil':state1,
            'first_clean_condition':state0['ordinary_ballistic_bias_qualification'],'independent_stray_qualified_this_mount':actual,
            'absolute_same_mount_pupil_change':distinct-original if distinct is not None and original is not None else None,
            'same_geometry_does_not_authorize_the_return_without_blocked_witness':True}
    return a0,a1,data,a0.flags|a1.flags,report
