"""Actual wavelength-dependent scattering and solid-angle weighted moments."""
from dataclasses import dataclass

import numpy as np

from . import angular_budget, mie, physics_checks, pupil
from .layers import Reason, mark
from .native import InputError, float_value, points


@dataclass(frozen=True)
class Dispersive:
    ratio: np.ndarray
    scattering_index: np.ndarray
    uncertainty: np.ndarray
    first: np.ndarray
    second: np.ndarray
    flags: np.ndarray
    report: dict


def spectrum(visit,state,options):
    related=[row for row in visit.capture.states if row.polarization==state.polarization and abs(row.wavelength_um-state.wavelength_um)>1e-6]
    if not related:
        raise InputError('An independent wavelength of the same directly recorded polarization is required.')
    key=options.get('comparison_spectral_state',related[0].name)
    following=next((item for item in related if item.name==key),None)
    if following is None:
        raise InputError('Choose a wavelength with actual independent matched polarization evidence.')
    initial=visit.state(state)
    final=visit.state(following)
    a=initial.value/state.path_mm
    b=final.value/following.path_mm
    va=initial.variance/state.path_mm**2
    vb=final.variance/following.path_mm**2
    flags=initial.flags|final.flags
    significance=float_value(options.get('minimum_paired_spectral_snr',3.2),'Physically qualified intensity before taking spectral ratio',.1,20.)
    mark(flags,(a<=significance*np.sqrt(va))|(b<=significance*np.sqrt(vb)),Reason.LOW_OPEN_SIGNAL)
    valid=flags==0
    ratio=np.divide(b,a,out=np.ones(a.shape),where=valid)
    quantity=np.log(state.wavelength_um/following.wavelength_um)
    power_index=np.log(np.maximum(ratio,1e-30))/quantity
    sd_sq=np.divide(va,a**2,out=np.zeros(a.shape),where=valid)
    sd_sq+=np.divide(vb,b**2,out=np.zeros(b.shape),where=valid)
    sd=np.sqrt(sd_sq)/abs(quantity)
    x,y=points(options.get('point',[visit.capture.shape[1]//2,visit.capture.shape[0]//2]),a.shape)
    ready=valid[y,x]
    receipt={'first_independently_observed_state':state.public(),'second_independently_observed_state':following.public(),
             'physical_scattering_class_exponent_calculation':'log(V2/V1) divided by log(λ1/λ2), separate physical cell path and recorded reference for each.',
             'actually_paired_original_spectral_sites':int(valid.sum()),'physical_sample_value':initial.geometry.point(x,y)|{
                     'calibrated_first_coefficient_per_mm_sr':float(a[y,x]) if ready else None,
                     'calibrated_second_coefficient_per_mm_sr':float(b[y,x]) if ready else None,
                     'conditional_local_exponent':float(power_index[y,x]) if ready else None,
                     'exponent_standard_uncertainty':float(sd[y,x]) if ready else None}}
    return Dispersive(ratio,power_index,sd,a,b,flags,receipt)


@dataclass(frozen=True)
class ScatterMoments:
    measured_energy: np.ndarray
    first_moment: np.ndarray
    polarized_energy: np.ndarray
    validity: np.ndarray
    sum: float
    asymmetry: float|None
    bounds: tuple|None
    report: dict


def _bounded_asymmetry(power,moment,independent_total):
    if independent_total<power or independent_total<=0:
        return None
    remaining=independent_total-power
    return ((moment-remaining)/independent_total,(moment+remaining)/independent_total)


def angular_moments(visit,state,options):
    a=physics_checks.polarization(visit,state,options)
    field=.5*(a.first+a.second)
    weight,band=angular_budget._area(visit.capture,visit.geometry,options)
    exact=(a.flags==0)&(weight>0.)
    if not exact.any():
        raise InputError('There is no independent paired p/s optics in the requested native solid-angle span.')
    c=np.cos(np.deg2rad(visit.geometry.center_deg))[None,:]
    differential=field*weight
    first_moment=differential*c
    total=float(differential[exact].sum())
    moment=float(first_moment[exact].sum())
    ratio=moment/total if total>0. else None
    fringes=.5*(a.first-a.second)*weight
    backwards=exact&np.broadcast_to(visit.geometry.center_deg>=90.,visit.capture.shape)
    front=exact&np.broadcast_to(visit.geometry.center_deg<90.,visit.capture.shape)
    anterior=float(differential[front].sum())
    posterior=float(differential[backwards].sum())
    use_actual=options.get('moment_use_independent_ballistic',True)
    if type(use_actual) is not bool:
        raise InputError('Choose whether observed ballistic optical depth bounds unseen angle moments.')
    reference=None
    if use_actual and abs(state.wavelength_um-visit.capture.optics.emission_reference_wavelength_um)<1e-6:
        original=pupil.read(visit.capture,options).report
        direct=original['ballistic_only_to_empty_power_ratio']
        if direct is not None and 0.<direct<1.:
            reference=float(-np.log(direct))
    interval=_bounded_asymmetry(total,moment,reference) if reference is not None and total>0 else None
    flags=a.flags.copy()
    mark(flags,weight<=0.,Reason.OUTSIDE_REGION)
    receipt=a.report|{'original_measured_native_angular_window_deg':list(band),'independent_unpolarized_pair_cells':int(exact.sum()),
                'actually_read_solid_angle_sr':float(weight[exact].sum()),'observed_angular_extinction_coefficient':total,
                'observed_native_forward_part':anterior,'observed_native_back_part':posterior,
                'conditional_measured_folded_backscatter_ratio':posterior/total if total>0 else None,
                'measured_partial_angular_asymmetry':ratio,'original_total_ballistic_bound_for_unsampled_angles':reference,
                'possible_full_optical_asymmetry_within_physical_bound':list(interval) if interval is not None else None,
                'remaining_solid_angle_is_unknown_without_actual_records':True}
    return ScatterMoments(differential,first_moment,fringes,flags,total,ratio,interval,receipt)


def model_cumulative(visit,state,options):
    d=float_value(options.get('model_angular_benchmark_diameter_um',14.),'Physical diameter for cumulative optical reference',.025,28.)
    n=float_value(options.get('model_angular_benchmark_index',visit.capture.optics.reference_index),'Physical dielectric reference index',1.001,4.6)
    theta=np.linspace(0.,180.,15001)
    absolute,q=mie.total_angular(d,state.wavelength_um,n,visit.capture.optics.medium_index,theta)
    f=np.divide(absolute,q.scattering_um2,out=np.zeros(absolute.shape),where=q.scattering_um2>0)
    ix=np.searchsorted(f,.5)
    half=float(theta[min(ix,len(theta)-1)])
    full=mie.model(d,state.wavelength_um,n,visit.capture.optics.medium_index,theta).branch('unpolarized')
    numer=float(np.trapezoid(2*np.pi*np.sin(np.deg2rad(theta))*np.cos(np.deg2rad(theta))*full,np.deg2rad(theta)))
    ratio=numer/q.scattering_um2 if q.scattering_um2>0. else None
    field=visit.state(state)
    native=np.interp(visit.geometry.center_deg,theta,f)
    profile=np.broadcast_to(native,field.value.shape)
    report={'physical_mie_scattering_side_half_angle_deg':half,'conditional_modeled_full_asymmetry':ratio,
            'actual_native_used_state':state.public(),'reference_diameter_um':d,'reference_refractive_index':n,
            'whole_sphere_used_for_prediction_only':True,'actual_extinction_cross_section_um2':q.extinction_um2,
            'actual_model_cumulative_relative_quadrature_error':abs(absolute[-1]/max(q.scattering_um2,1e-20)-1.)}
    return profile,field.flags,report
