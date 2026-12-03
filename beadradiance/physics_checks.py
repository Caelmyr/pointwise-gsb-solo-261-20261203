"""Independent polarization, optical depth and return checks on actual native angles."""
from dataclasses import dataclass

import numpy as np

from . import inversion, pupil, radiometry
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Pair:
    field: np.ndarray
    uncertainty: np.ndarray
    flags: np.ndarray
    first: np.ndarray
    second: np.ndarray
    report: dict


def polarization(visit,state,options):
    paired=[row for row in visit.capture.states if abs(row.wavelength_um-state.wavelength_um)<=.00001 and row.path_mm==state.path_mm]
    s=next((row for row in paired if row.polarization=='s'),None)
    p=next((row for row in paired if row.polarization=='p'),None)
    if s is None or p is None:
        raise InputError('This polarization comparison needs separately observed s and p images at the same actual wavelength and physical cell length.')
    a=visit.state(s)
    b=visit.state(p)
    total=a.value+b.value
    noise=np.sqrt(a.variance+b.variance)
    allowed=float_value(options.get('minimum_total_polar_signal_in_sigma',3.8),'Minimum independently observed s+p signal level',.1,30.)
    flags=a.flags|b.flags
    mark(flags,total<=allowed*noise,Reason.LOW_OPEN_SIGNAL)
    valid=flags==0
    difference=np.divide(a.value-b.value,total,out=np.zeros(total.shape),where=valid)
    sa=np.divide(2.*b.value,total**2,out=np.zeros(total.shape),where=valid)
    sb=np.divide(2.*a.value,total**2,out=np.zeros(total.shape),where=valid)
    uncertainty=np.sqrt(sa**2*a.variance+sb**2*b.variance)
    report={'s_native_state':s.public(),'p_native_state':p.public(),'covered_independent_linear_comparisons':int(valid.sum()),
            'mathematical_definition':'(s−p)/(s+p), available only with both signed input states and actual joint support.',
            'measured_s_p_at_native_centre':[float(q) for q in (a.value[a.value.shape[0]//2,a.value.shape[1]//2],b.value[a.value.shape[0]//2,a.value.shape[1]//2])],
            'separate_exposure_reference_to_each_input':True}
    return Pair(difference,uncertainty,flags,a.value,b.value,report)


def extinct(visit,state,options):
    if options.get('extinction_from_population',False) is True:
        view,predicted,model=inversion.population(visit,state,options)
        depth=model['absolute_model_optical_depth']
    else:
        fitted=inversion.fit_shape(visit,state,options,False)
        model=fitted.document
        depth=model['population_areal_number_per_um2']*model['model_single_physical_bead_extinction_um2']
    original=pupil.read(visit.capture,options)
    report=original.report
    independent=report['ballistic_only_to_empty_power_ratio']
    total=report['ordinary_assembled_to_empty_power_ratio']
    estimate=float(-np.log(independent)) if independent is not None and independent>0. else None
    apparent=float(-np.log(total)) if total is not None and total>0. else None
    tolerance=float_value(options.get('maximum_independent_extinction_error',.028),'Independent optical depth tolerance',.0001,.8)
    resolved=estimate is not None
    rd={key:model[key] for key in model if key.startswith('model_single') or key in ('conditional_bead_diameter_um','observed_density_by_class_per_um2')}
    return original,original.report|rd|{'phase_fit_predicted_total_optical_depth':depth,'unfiltered_direct_detector_apparent_depth':apparent,
          'independently_measured_ballistic_depth':estimate,'difference_from_predicted_real_extinction_depth':estimate-depth if resolved else None,
          'absolute_extinction_tolerance':tolerance,'independent_ballistic_acceptance':abs(estimate-depth)<=tolerance if resolved else None,
          'actual_angular_response_and_held_direct_power_are_distinct_evidence':True}


def _axis_map(first,second,options):
    radius=float_value(options.get('maximum_paired_angular_distance_deg',.14),'Maximum physical original matching difference',.00001,4.)
    theta0=first.center_deg
    theta1=second.center_deg
    after=np.searchsorted(theta1,theta0).clip(0,len(theta1)-1)
    before=(after-1).clip(0,len(theta1)-1)
    side=np.where(np.abs(theta1[after]-theta0)<np.abs(theta1[before]-theta0),after,before)
    certain=(np.abs(theta1[side]-theta0)<=radius)&first.coverage&second.coverage[side]
    if len(second.azimuth_deg)!=len(first.azimuth_deg) or not np.allclose(second.azimuth_deg,first.azimuth_deg,rtol=0.,atol=.05):
        raise InputError('Returns must have the same independently registered azimuth samples for an exact comparison.')
    return side,certain,radius


def followup(first,state,second,options):
    if first.capture.specimen!=second.capture.specimen or first.capture.input_hash==second.capture.input_hash:
        raise InputError('Choose an independently observed original cell with the same physical specimen identity.')
    choices=[row for row in second.capture.states if abs(row.wavelength_um-state.wavelength_um)<=.00001 and row.polarization==state.polarization]
    if len(choices)!=1:
        raise InputError('The independent original must record the same exact wavelength and polarization state once.')
    a=first.state(state)
    b=second.state(choices[0])
    site,keep,tol=_axis_map(a.geometry,b.geometry,options)
    actual=b.value[:,site]*state.path_mm/choices[0].path_mm
    var=b.variance[:,site]*(state.path_mm/choices[0].path_mm)**2
    flags=a.flags|b.flags[:,site]
    mark(flags,~np.broadcast_to(keep,a.value.shape),Reason.PARTNER_MISSING)
    difference=actual-a.value
    sigma=np.sqrt(a.variance+var)
    limit=float_value(options.get('minimum_independent_radiance_changing_per_sr',.0006),'Minimum physically significant angular radiance change',.000001,.3)
    floor=float_value(options.get('return_change_uncertainty_multiple',3.),'Independent optical significance envelope',.01,20.)
    changed=(flags==0)&(np.abs(difference)-floor*sigma>limit)
    supported=flags==0
    x,y=points(options.get('point',[first.capture.shape[1]//2,first.capture.shape[0]//2]),first.capture.shape)
    return Pair(difference,sigma,flags,a.value,actual,{'physically_paired_camera_sites':int(supported.sum()),
                 'changed_independent_radiance_sites':int(changed.sum()),'backed_true_original_angular_mapping_tolerance':tol,
                 'recorded_original_state':state.public(),'independent_optical_state':choices[0].public(),
                 'normalized_by_each_independent_actual_cell_path':True,'physically_matching_return_native_column_map':site.tolist(),
                 'observed_point':{'original_column_row':[x,y],'return_column_row':[int(site[x]),y] if keep[x] else None,
                    'initial_step_angular_rate':float(a.value[y,x]) if supported[y,x] else None,
                    'independent_angular_rate':float(actual[y,x]) if supported[y,x] else None,
                    'independent_physical_difference':float(difference[y,x]) if supported[y,x] else None}})
