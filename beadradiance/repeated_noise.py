"""Measure shared spatial structure in physically matched independent scattering residuals."""
from dataclasses import dataclass

import numpy as np

from . import physics_checks
from .layers import Reason
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class Structure:
    earlier: np.ndarray
    later: np.ndarray
    coincidence: np.ndarray
    local_difference: np.ndarray
    flags: np.ndarray
    report: dict


def local_departure(image, valid, gap, minimum):
    height,width=image.shape
    if width<2*gap+1:
        raise InputError('The camera cannot support a local background window at this physical detector spacing.')
    banks=np.zeros((height,width))
    support=np.zeros((height,width),dtype=int)
    for sample in range(1,gap+1):
        banks[:,sample:]+=np.where(valid[:,:-sample],image[:,:-sample],0.)
        banks[:,:-sample]+=np.where(valid[:,sample:],image[:,sample:],0.)
        support[:,sample:]+=valid[:,:-sample]
        support[:,:-sample]+=valid[:,sample:]
    expected=np.divide(banks,support,out=np.zeros(banks.shape),where=support>0)
    active=valid&(support>=minimum)
    return image-expected,active


def quadrant_agreement(first,second,mask):
    if int(mask.sum())<4:
        return None
    x=first[mask]
    y=second[mask]
    keep=np.maximum(np.abs(x),np.abs(y))>0.
    if not keep.any():
        return None
    return float(np.mean(np.sign(x[keep])==np.sign(y[keep])))


def independent_correlation(first,second,mask):
    x=first[mask]
    y=second[mask]
    if len(x)<5:
        return None
    x=x-np.median(x)
    y=y-np.median(y)
    top=float(np.dot(x,y))
    variance_product=float(np.dot(x,x)*np.dot(y,y))
    return top/(variance_product**.5) if variance_product>0. else None


def adjacent_correlation(first,second,mask,azimuth_gap,theta_gap):
    rows=slice(azimuth_gap,None)
    cols=slice(theta_gap,None)
    origin_rows=slice(None,-azimuth_gap or None)
    origin_cols=slice(None,-theta_gap or None)
    joined=mask[origin_rows,origin_cols]&mask[rows,cols]
    return {'azimuth_detector_step':azimuth_gap,'theta_detector_step':theta_gap,
            'backed_optical_pairs':int(joined.sum()),
            'signed_original_residual_correlation':independent_correlation(first[origin_rows,origin_cols],second[rows,cols],joined)}


def measure(view):
    options=view.options
    response=physics_checks.followup(view.visit,view.state,view.alternate,options)
    minimum_width=min((response.first.shape[1]-1)//2,18)
    half_width=int_value(options.get('matching_noise_neighbor_columns',min(4,minimum_width)),
                           'Local detector width to estimate the repeat residual',1,minimum_width)
    minimum_count=int_value(options.get('matching_noise_minimum_neighbors',half_width),
                           'Minimum supported local detector neighbors',1,2*half_width)
    maximum=float_value(options.get('matching_noise_observation_sigma_bound',8.),
                        'Original measured residual reporting scale',.05,80.)
    shared=response.flags==0
    first, keep0=local_departure(response.first,shared,half_width,minimum_count)
    after, keep1=local_departure(response.second,shared,half_width,minimum_count)
    support=keep0&keep1
    if support.sum()<32:
        raise InputError('Thirty-two physically paired detector positions are needed to compare structured residuals.')
    noise=response.uncertainty
    earlier_scaled=np.clip(np.divide(first,noise,out=np.zeros(first.shape),where=noise>0.),-maximum,maximum)
    later_scaled=np.clip(np.divide(after,noise,out=np.zeros(first.shape),where=noise>0.),-maximum,maximum)
    product=earlier_scaled*later_scaled
    flags=response.flags|np.where(support,0,int(Reason.PARTNER_MISSING))
    correlations=[adjacent_correlation(first,after,support,a,b)
                  for a,b in ((0,0),(0,1),(0,2),(1,0),(2,0),(1,1))]
    return Structure(first,after,product,after-first,flags,
                     {'actual_mated_camera_observation_sources':[view.capture.provenance(),view.alternate.capture.provenance()],
                      'supported_physically_paired_residual_pixels':int(support.sum()),
                      'native_cross_residuals_in_adjacent_angles':correlations,
                      'signed_native_residual_coincidence_share':quadrant_agreement(first,after,support),
                      'calibrated_local_background_neighbor_count':minimum_count,
                      'local_structured_original_residuals_can_include_real_specimen_structure':True})
