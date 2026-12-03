"""Cross-validate the physical angular calibration station by station."""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.polynomial import polyvander

from . import angles
from .layers import Reason, mark
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class Influence:
    reference: np.ndarray
    departure: np.ndarray
    spread: np.ndarray
    actual_bin_width: np.ndarray
    flags: np.ndarray
    report: dict


def calibrated_coordinate(points, width, coefficient):
    original = np.asarray(points)
    scaled = 2. * original / max(width-1, 1) - 1.
    design = polyvander(np.atleast_1d(scaled), len(coefficient)-1)
    return (design @ coefficient).reshape(original.shape), design.reshape(original.shape+(len(coefficient),))


def held_station_doc(record, reduced_training, width, order):
    coefficient, cov, fit_score = angles._weight_fit(reduced_training, order, width)
    angle, terms = calibrated_coordinate(record.column, width, coefficient)
    map_sd = np.sqrt(max(float(terms @ cov @ terms),0.))
    uncertainty = (map_sd ** 2 + record.angular_sd_deg ** 2) ** .5
    return coefficient, cov, record.public()|{'reduced_map_angle_deg':float(angle),
        'held_original_error_deg':float(angle-record.angle_deg),
        'held_abs_error_in_joint_original_sigma':abs(float(angle-record.angle_deg))/uncertainty,
        'conditional_angular_uncertainty_deg':uncertainty,
        'reduced_physical_training_weighted_error':fit_score}


def _azimuth_solid_difference(geometry, new_edges):
    prior = np.cos(np.deg2rad(geometry.limits_deg[:-1]))-np.cos(np.deg2rad(geometry.limits_deg[1:]))
    proposed = np.cos(np.deg2rad(new_edges[:-1]))-np.cos(np.deg2rad(new_edges[1:]))
    return np.divide(proposed-prior,prior,out=np.zeros(prior.shape),where=prior>1.e-15)


def influence(view):
    options = view.options
    geometry = view.visit.geometry
    height,width = view.capture.shape
    training = [mark for mark in view.capture.marks if not mark.held]
    held = [mark for mark in view.capture.marks if mark.held]
    if len(training) < 4 or not held:
        raise InputError('This read requires four physical training stations and an independent held station.')
    proposed = geometry.math['fitted_physical_angle_degree']
    order = int_value(options.get('station_influence_mapping_degree',min(proposed,len(training)-2)),
                      'Physical degree for angular station influence',1,len(training)-2)
    limit = float_value(options.get('station_influence_maximum_variation_deg',.22),
                        'Allowed actual station-map angular influence',.0001,20.)
    coefficient,_,_ = angles._weight_fit(training,order,width)
    cells=np.arange(width,dtype='float64')
    edges=np.arange(width+1,dtype='float64')-.5
    nominal, _ = calibrated_coordinate(cells,width,coefficient)
    lower = view.capture.optics.angular_start_deg
    upper = view.capture.optics.angular_end_deg
    all_omit = []
    physical = []
    result = []
    for station in training:
        reduced=[item for item in training if item is not station]
        c,cov,evidence=held_station_doc(station,reduced,width,order)
        current,scaled=calibrated_coordinate(cells,width,c)
        width_trial,_=calibrated_coordinate(edges,width,c)
        monotone=bool(np.all(np.diff(width_trial)>0.))
        confirmed=[calibrated_coordinate(item.column,width,c)[0]-item.angle_deg for item in held]
        proof=scaled @ cov
        uncertainty=np.sqrt(np.maximum(np.einsum('ij,ij->i',proof,scaled),0.))
        variation=current-nominal
        result.append(evidence|{'true_physical_section_is_monotone':monotone,
                    'separately_untouched_held_residuals_deg':[float(value) for value in confirmed],
                    'largest_native_change_deg':float(np.max(np.abs(variation[geometry.coverage]))) if geometry.coverage.any() else None,
                    'maximum_reduced_model_sigma_deg':float(np.max(uncertainty))})
        if monotone:
            all_omit.append(variation)
            physical.append(_azimuth_solid_difference(geometry,np.clip(width_trial,lower,upper)))
    if not all_omit:
        raise InputError('No station-omitted map remains physically monotone. An angular field cannot be verified.')
    largest=np.max(np.abs(all_omit),axis=0)
    scatter=np.std(all_omit,axis=0)
    area_span=np.max(np.abs(physical),axis=0)
    native=(largest<=limit)&geometry.coverage
    excluded=~geometry.coverage
    flags=np.zeros(width,dtype=np.uint16)
    mark(flags,excluded,Reason.UNRESOLVED_GEOMETRY)
    shape=(height,width)
    return Influence(np.broadcast_to(nominal,shape),np.broadcast_to(largest,shape),np.broadcast_to(scatter,shape),
                     np.broadcast_to(area_span,shape),np.broadcast_to(flags,shape),
                     {'actual_station_influence_receipts':result,'qualified_native_stable_columns':int(native.sum()),
                      'native_available_outside_station_limit':int((~native & ~excluded).sum()),
                      'monotone_training_station_omissions':len(all_omit),'actual_omission_variation_limit_deg':limit,
                      'true_independent_held_mark_observations':[record.public() for record in held]})
