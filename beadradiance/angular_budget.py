"""Integrate only original supported angular optics and state physically bounded gaps."""
from dataclasses import dataclass

import numpy as np

from . import inversion, mie, pupil
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points, sequence


@dataclass(frozen=True)
class Budget:
    observed: np.ndarray
    uncertainty: np.ndarray
    flags: np.ndarray
    outside_model: np.ndarray
    codes: np.ndarray
    report: dict


def _area(capture,geom,options):
    raw=options.get('integration_theta_deg',[capture.optics.angular_start_deg,capture.optics.angular_end_deg])
    limits=inversion.interval({'theta':raw},'theta',raw,'Physical scattering integration angle',0.,180.)
    low=np.maximum(geom.limits_deg[:-1],limits[0])
    high=np.minimum(geom.limits_deg[1:],limits[1])
    width=high>low
    solid=np.where(width,np.cos(np.deg2rad(low))-np.cos(np.deg2rad(high)),0.)
    az_span=np.deg2rad(capture.optics.azimuth_span_deg/capture.shape[0])
    integral=np.broadcast_to(solid*az_span,capture.shape)
    return integral,limits


def physical_sums(view,weight,options):
    inside=weight>0
    supported=view.valid&inside
    power=view.value*weight
    error=view.variance*weight**2
    signed=float(np.sum(power[supported]))
    uncertainty=float(np.sqrt(np.sum(error[supported])))
    independent=float_value(options.get('angular_power_correlated_scale',.01),'Shared radiometric intensity scale standard uncertainty',0.,.45)
    minimum=float_value(options.get('physical_power_valid_angle_fraction',.66),'Minimum original paired solid angle coverage',.0,1.)
    total=float(np.sum(weight[inside]))
    retained=float(np.sum(weight[supported]))
    area_ratio=retained/total if total else 0.
    calibrated=float(np.hypot(uncertainty,abs(signed)*independent))
    return power,np.sqrt(error),inside,supported,{'original_angular_power_thickness_coefficient':signed if supported.any() else None,
          'original_angular_coefficient_standard_uncertainty':calibrated if supported.any() else None,
          'unshared_detector_count_uncertainty':uncertainty if supported.any() else None,'physical_shared_scale_uncertainty':independent,
          'surveyed_total_native_solid_angle_sr':total,'independently_witnessed_solid_angle_sr':retained,'actually_missing_solid_angle_sr':total-retained,
          'available_physical_angle_share':area_ratio,'fully_witnessed_original_integration_region':area_ratio>=minimum,
          'original_signed_sums_measure_noise_without_creating_unsupported_light':True}


def integrated(visit,state,options):
    view=visit.state(state)
    weight,interval=_area(visit.capture,view.geometry,options)
    power,uncertainty,inside,supported,report=physical_sums(view,weight,options)
    flags=view.flags.copy()
    mark(flags,~inside,Reason.OUTSIDE_REGION)
    codes=np.select((supported,inside), (1,2),default=0)
    return Budget(power,uncertainty,flags,weight,codes,report|{'actual_integration_theta_deg':list(interval),'physical_optical_state':state.public()})


def complement(visit,state,options):
    basic=integrated(visit,state,options)
    optical=pupil.read(visit.capture,options).report
    first=optical['ballistic_only_to_empty_power_ratio']
    if first is None or not 0.<first<1.:
        raise InputError('An independent positive below-unity ballistic transmission witness is required for an energy bound.')
    state_wavelength=state.wavelength_um
    ref=visit.capture.optics.emission_reference_wavelength_um
    if abs(state_wavelength-ref)>.00001:
        raise InputError('The independent direct path was recorded at another wavelength.')
    bound=-np.log(first)
    known=basic.report['original_angular_power_thickness_coefficient']
    if known is None:
        raise InputError('At least part of the angular field must actually be observed.')
    error=basic.report['original_angular_coefficient_standard_uncertainty']
    multiple=float_value(options.get('closure_uncertainty_multiple',3.),'Independent angular uncertainty scale',.1,12.)
    lower=known-multiple*error
    upper=bound-max(0.,lower)
    return basic,basic.report|{'held_independent_ballistic_log_extinction':float(bound),'actual_angular_witness_floor':float(lower),
         'conditionally_unobserved_scattering_maximum':float(max(0.,upper)),
         'reason_for_upper_bound':'In single-scattering approximation an independently measured total extinction coefficient bounds scattering plus any absorption.',
         'physically_incompatible_scatter_exceeds_extinction':bool(upper<0.),'actual_ballistic_original':optical['source_original_images']['ballistic']}


def projected_missing(visit,state,options):
    basic=integrated(visit,state,options)
    main=visit.capture
    radius=float_value(options.get('model_particle_diameter_um',14.),'Independent light-scatter reference diameter',.025,33.)
    index=float_value(options.get('model_reference_particle_index',main.optics.reference_index),'Independent bead index',1.001,4.8)
    physical_model=mie.model(radius,state.wavelength_um,index,main.optics.medium_index,visit.geometry.center_deg)
    branch=physical_model.branch(state.polarization)
    ratio=float_value(options.get('modeled_areal_population_number',.000285),'Physically referenced areal number concentration',.00000001,4.)
    actual_location=np.broadcast_to(branch,basic.observed.shape)*basic.outside_model*ratio
    missing=(basic.codes==2)
    lost=float(np.sum(actual_location[missing]))
    # Model-only estimates outside the detector angle range remain outside this raster.
    active_alt=basic.codes>0
    hypothetical_axis=np.linspace(0.,180.,7001)
    room,whole=mie.total_angular(radius,state.wavelength_um,index,main.optics.medium_index,hypothetical_axis)
    total=float(room[-1]*ratio)
    measured_raw=basic.report['original_angular_power_thickness_coefficient']
    dish={'model_hypothesis_unobserved_inside_detector_zone':lost,
          'model_hypothesis_detector_only_totals':[float(np.sum(actual_location[active_alt])),float(np.sum(actual_location[~active_alt]))],
          'physical_hypothesis_all_polarizations_mean_scattering':total,'relative_to_actual_observed_coefficient':measured_raw,
          'model_diameter_um':radius,'model_real_index':index,'declared_population_reference':ratio,
          'model_prediction_does_not_change_original_support':True}
    code=np.where(missing,0,int(Reason.OUTSIDE_REGION)).astype(np.uint16)
    return basic,actual_location,code,basic.report|dish
