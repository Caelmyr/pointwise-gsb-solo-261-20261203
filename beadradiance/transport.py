"""Checks for the physical validity of a path-linear single-scattering model."""
from dataclasses import dataclass

import numpy as np

from . import angular_budget, inversion, physics_checks, pupil, radiometry
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Transit:
    linear_forecast: np.ndarray
    observed_per_section: np.ndarray
    residual: np.ndarray
    residual_sd: np.ndarray
    nonlinear: np.ndarray
    flags: np.ndarray
    report: dict


def _same_branch(source,state):
    matches=[one for one in source.states if one.polarization==state.polarization and abs(one.wavelength_um-state.wavelength_um)<1e-6]
    if len(matches)!=1:
        raise InputError('The other actual path needs the same original wavelength and polarization.')
    return matches[0]


def _direct(capture,options):
    observation=pupil.read(capture,options).report
    transmission=observation['ballistic_only_to_empty_power_ratio']
    if transmission is None or transmission<=0 or transmission>1.:
        return None,observation
    return float(-np.log(transmission)),observation


def check_path(first,state,other,options):
    if first.capture.input_hash==other.capture.input_hash or first.capture.specimen!=other.capture.specimen:
        raise InputError('A path-linearity check needs independent recordings of the same actual class of cuvette.')
    witness=_same_branch(other.capture,state)
    minpath=float_value(options.get('minimum_comparison_path_difference_mm',.20),'Minimum independent cell path difference',.0001,600.)
    if abs(witness.path_mm-state.path_mm)<minpath:
        raise InputError('Separate physical path lengths are needed to test path-linear optical intensity.')
    paired=physics_checks.followup(first,state,other,options)
    current=paired.first/state.path_mm
    later=paired.second/state.path_mm
    v=paired.uncertainty/state.path_mm
    minimum=float_value(options.get('maximum_native_path_deviation_per_mm_sr',.00065),'Allowed angular deviation between normalized physical path lengths',.0000001,2.)
    guard=float_value(options.get('nonlinear_original_sigma_multiple',2.7),'Calibration precision allowance for nonlinear optics',.1,25.)
    signed=later-current
    actual=paired.flags==0
    skew=actual&(np.abs(signed)-guard*v>minimum)
    D1,d1=_direct(first.capture,options)
    D2,d2=_direct(other.capture,options)
    both=D1 is not None and D2 is not None
    same_shape=actual.sum()>0
    depth_rate0=D1/state.path_mm if both else None
    depth_rate1=D2/witness.path_mm if both else None
    epsilon=float_value(options.get('maximum_independent_per_mm_occlusion_change',.021),'Maximum backed ballistic coefficient difference across paths',.000001,2.)
    physical_choice=np.abs(depth_rate1-depth_rate0)<=epsilon if both else None
    summary=paired.report|{'path_before_mm':state.path_mm,'independently_observed_path_after_mm':witness.path_mm,
             'physical_path_ratio':witness.path_mm/state.path_mm,'direct_ballistic_depth_first':D1,'direct_ballistic_depth_returned':D2,
             'direct_ballistic_depth_per_mm_first':depth_rate0,'direct_ballistic_depth_per_mm_returned':depth_rate1,
             'per_mm_direct_ballistic_rates_match':bool(physical_choice) if physical_choice is not None else None,
             'direct_ballistic_paths':{'initial':d1['source_original_images']['ballistic'],'after':d2['source_original_images']['ballistic']},
             'apparent_per_path_rate_pass_does_not_prove_one_scattering_event':True,'native_angular_violation_count':int(skew.sum()),
             'original_angular_shape_linearity_possibly_invalid':bool(skew.any()) if same_shape else None,
             'matched_independent_angle_witness':True}
    return Transit(current,later,signed,v,skew,paired.flags,summary)


def _fit_basis(current,smoothed,flags,variance,options):
    good=flags==0
    floor=float_value(options.get('closure_linear_variance_floor',.00055),'Angular relative noise floor at compared detector site',1.e-8,.1)**2
    w=np.where(good,1./np.maximum(variance,floor),0.)
    selector=good.sum(axis=0)
    signal=np.sum(np.where(good,current,0.),axis=0)/np.maximum(selector,1)
    wanted=smoothed-signal
    D=np.sum(w*wanted**2)
    return w,wanted,D


def physical_broadening(first,state,other,options):
    evidence=check_path(first,state,other,options)
    theta=first.geometry.center_deg
    assumed=float_value(options.get('multiple_scatter_angular_flattening',.24),'Fractional slow forward angular intensity variation',0.,1.)
    win=np.sum((evidence.flags==0)*np.sin(np.deg2rad(theta))[None,:],axis=0)
    window=win>0
    actual_first=np.where(evidence.flags==0,evidence.linear_forecast,0.)
    total=float(np.sum(actual_first*np.sin(np.deg2rad(theta))[None,:]))
    law=1.-assumed*np.sin(np.deg2rad(theta))**2
    times=total/max(float(law@win),1e-18)
    w,shaped,D=_fit_basis(evidence.linear_forecast,times*law,evidence.flags,evidence.residual_sd**2,options)
    if D<1.e-9 or not np.any(window):
        raise InputError('The original angles cannot distinguish a diffuse optical residual from a path-linear source.')
    raw=float(np.sum(w*shaped*evidence.residual)/D)
    alpha=float(np.clip(raw,0.,1.))
    estimate=alpha*shaped
    residue=evidence.residual-estimate[None,:]
    score=float(np.sum(w*residue**2))
    zer=float(np.sum(w*evidence.residual**2))
    observed=evidence.flags==0
    receipt=evidence.report|{'fitted_diffuse_angular_fraction':alpha,'conditional_fraction_standard_uncertainty':float(1./np.sqrt(D)),
                 'direct_angular_broadening_residual_chi2':score,'without_broadening_original_residual_chi2':zer,
                 'actual_native_marginal_residue':float(np.sqrt(np.mean(residue[observed]**2))),
                 'scope':'Conditional diffuse component; does not authenticate physical event multiplicity by itself.'}
    return evidence,estimate,residue,receipt


def absolute_single_assay(visit,state,options):
    plus=options.get('closure_use_spherical_population_model',True)
    if type(plus) is not bool:
        raise InputError('Choose whether to compute the population model witness for optical closure.')
    budget,notes=angular_budget.complement(visit,state,options)
    original_power=notes['original_angular_power_thickness_coefficient']
    ext=notes['held_independent_ballistic_log_extinction']
    if plus:
        _,_,result=inversion.population(visit,state,options)
        physical_model=result['absolute_model_optical_depth']
        predicted=float(physical_model)
    else:
        result={}
        predicted=None
    target=float_value(options.get('minimum_absorption_reported_shortfall',.009),'Minimum physically witnessed coefficient shortfall',.00001,1.)
    mismatch=ext-predicted if predicted is not None else None
    noise=notes['original_angular_coefficient_standard_uncertainty']
    applicable=bool(abs(mismatch)<=target+3*noise) if mismatch is not None else None
    return budget,notes|{'independent_population_raster_fit':result,'spherical_fit_versus_actual_ballistic_optical_depth':mismatch,
                 'independent_model_closure_agrees':applicable,'closure_maximum_requested_shortfall':target,
                 'conditioned_real_angular_portion_per_mu':original_power/ext,'narrow_pupil_instrument_does_not_add_unobserved_regions':True}
