"""Combine physically compatible native exposure windows without replacing missing angular evidence."""
from dataclasses import dataclass

import numpy as np

from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Fusion:
    rate: np.ndarray
    standard_uncertainty: np.ndarray
    effective_samples: np.ndarray
    exposure_ratio: np.ndarray
    original_difference: np.ndarray
    original_conflict: np.ndarray
    donor: np.ndarray
    flags: np.ndarray
    report: dict


def _series(visit,state,options):
    allowed=float_value(options.get('same_window_wavelength_tolerance_um',.00008),'Maximum physical wavelength disagreement for fusion',1e-7,.03)
    media=visit.capture
    records=[row for row in media.states if row.polarization==state.polarization and abs(row.wavelength_um-state.wavelength_um)<=allowed
             and abs(row.path_mm-state.path_mm)<=1e-5]
    if len(records)<2:
        raise InputError('Select a source with separately acquired exposures of the same wavelength, cell path and polarization.')
    order=sorted(records,key=lambda row:(row.relative_exposure,row.clock_s,row.name))
    g=int_value(options.get('maximum_exposures_combined',12),'Maximum recorded optical exposure slots',2,40)
    if len(records)>g:
        raise InputError('A set of too many independent exposure original frames needs a more precise selection.')
    if len({row.incident_frame for row in records})!=len(records) or len({row.empty_frame for row in records})!=len(records):
        raise InputError('The short and long exposures must each carry independently measured incident and empty-cell references.')
    if len({row.relative_exposure for row in records})<2:
        raise InputError('Independently observed high and low excitation windows must have physically different calibrated exposures.')
    return order


def overlap(visit,state,options):
    states=_series(visit,state,options)
    views=[visit.state(row) for row in states]
    raw=np.stack([row.value for row in views])
    var=np.stack([row.variance for row in views])
    available=np.stack([row.valid for row in views])
    numerical=(var>0.)&available
    count=available.sum(axis=0)
    precision=np.where(numerical,1./np.maximum(var,1e-16),0.)
    weight=precision.sum(axis=0)
    estimate=np.divide(np.sum(precision*raw,axis=0),weight,out=np.zeros(weight.shape),where=weight>0)
    finite=np.divide(1.,weight,out=np.zeros(weight.shape),where=weight>0)
    common=float_value(options.get('repeat_shared_radiometry_uncertainty',.014),'Shared optical scale uncertainty',0.,.9)
    combined=np.hypot(np.sqrt(finite),common*estimate)
    amount=float_value(options.get('native_exposure_overlap_allowed_sigma',5.),'Independent exposure compatibility bound',.05,30.)
    floor=float_value(options.get('minimum_independent_exposure_difference_per_sr',.0005),'Smallest consequential HDR measurement change',.000001,1.)
    mismatch=np.zeros(weight.shape,dtype=bool)
    difference=np.zeros(weight.shape)
    pairs=[]
    for k in range(len(states)):
        for j in range(k):
            both=available[k]&available[j]
            change=abs(raw[k]-raw[j])
            independent_unc=np.sqrt(var[k]+var[j])
            bad=both&(change-amount*independent_unc>floor)
            mismatch|=bad
            difference=np.maximum(difference,np.where(both,change,0.))
            pairs.append({'independent_short_frame':states[j].public(),'independent_long_frame':states[k].public(),
              'shared_native_optical_sites':int(both.sum()),'original_conflicting_measurement_sites':int(bad.sum())})
    flags=np.zeros(weight.shape,dtype=np.uint16)
    mark(flags,count==0,Reason.MISSING_FRAME)
    mark(flags,mismatch,Reason.INCONSISTENT_CONTACT)
    donor=np.where(count>0,1+np.argmax(precision,axis=0),0)
    factor=np.array([row.relative_exposure for row in states])
    highest=np.max(np.where(available,factor[:,None,None],0.),axis=0)
    reference=factor.min()
    x,y=points(options.get('point',[visit.capture.shape[1]//2,visit.capture.shape[0]//2]),visit.capture.shape)
    receipt={'physically_equal_recorded_optical_states':[row.public() for row in states],
             'original_selected_site':views[0].geometry.point(x,y)|{'accepted_separate_exposures':int(count[y,x]),
               'dominant_native_donor_name':states[donor[y,x]-1].name if donor[y,x] else None,
               'independently_fused_absolute_scattering':float(estimate[y,x]) if flags[y,x]==0 else None},
             'single_original_only_sites':int(np.count_nonzero(count==1)),
             'original_multi_exposure_sites':int(np.count_nonzero(count>1)),
             'current_physical_all_exposure_conflict_cells':int(mismatch.sum()),'absolute_weighted_native_rate_sites':int(np.count_nonzero(flags==0)),
             'shared_calibration_noise_is_not_divided_by_repeats':common,'same_original_radiometric_overlap_pairs':pairs,
             'no_available_frame_ever_turns_a_zero_coverage_angle_into_measurement':True}
    return Fusion(estimate,combined,count,highest/reference,difference,mismatch,donor,flags,receipt)
