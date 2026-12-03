"""Correct independent raw dark, empty-cell glare and source dose measurements."""
from dataclasses import dataclass

import numpy as np

from . import angles
from .layers import Reason, mark
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class Detector:
    bias: np.ndarray
    read_variant: np.ndarray
    independent_dark_count: np.ndarray
    gain: np.ndarray
    support_flags: np.ndarray
    floor: int
    saturation: int
    report: dict


@dataclass(frozen=True)
class Radiance:
    state: object
    value: np.ndarray
    variance: np.ndarray
    flags: np.ndarray
    geometry: object
    blank_fraction: np.ndarray
    photometric_scale: np.ndarray
    report: dict

    @property
    def valid(self):
        return self.flags==0

    def point(self,x,y):
        usable=self.valid[y,x]
        return self.geometry.point(x,y)|{'observed_state':self.state.public(),
                'absolute_differential_optical_coefficient_per_sr':float(self.value[y,x]) if usable else None,
                'independent_sd_per_sr':float(np.sqrt(self.variance[y,x])) if usable else None,
                'detector_reference_gain':float(self.photometric_scale[y,x]) if usable else None,
                'empty_cell_fraction':float(self.blank_fraction[y,x]) if usable else None,
                'original_flags':int(self.flags[y,x])}


@dataclass(frozen=True)
class Profile:
    theta_deg: np.ndarray
    mean: np.ndarray
    uncertainty: np.ndarray
    measured_columns: np.ndarray
    n: np.ndarray
    azimuth_joint: np.ndarray
    azimuth_sd: np.ndarray
    report: dict


def _split_average(raw,cover):
    count=cover.sum(axis=0)
    total=np.sum(np.where(cover,raw,0.),axis=0,dtype=float)
    mean=np.divide(total,count,out=np.zeros(count.shape),where=count>0)
    vari=np.sum(np.where(cover,(raw-mean)**2,0.),axis=0)
    error=vari/np.maximum(count*np.maximum(count-1,1),1)
    return mean,np.maximum(error,.03),count


def detector(capture,options):
    low=int_value(options.get('original_detector_floor_adu',1),'Original detector floor ADU',0,65534)
    top=int_value(options.get('original_detector_sat_adu',65490),'Original detector saturation ADU',low+1,65535)
    ck=int_value(options.get('minimum_independent_dark_frames',2),'Actual independent dark exposures',1,359)
    dark=capture.arrays['dark']
    keep=capture.arrays['dark_mask']&(dark<top)
    bias,var,count=_split_average(dark,keep)
    flat=capture.arrays['flat']
    ref,_,nflat=_split_average(flat,capture.arrays['flat_mask']&(flat>low)&(flat<top))
    check=ref-bias
    valid=(count>=ck)&(nflat>0)&(check>180.)
    if not valid.any():
        raise InputError('Independent dark and flat reference calibration are not both supported on any detector site.')
    divisor=float(np.median(check[valid]))
    gain=np.divide(check,divisor,out=np.ones(check.shape),where=valid)
    flags=np.zeros(bias.shape,dtype=np.uint16)
    mark(flags,count<ck,Reason.MISSING_DARK)
    mark(flags,nflat<=0,Reason.MISSING_OPEN)
    mark(flags,(nflat>0)&(check<=180),Reason.LOW_OPEN_SIGNAL)
    return Detector(bias,var,count,gain,flags,low,top,{'original_independent_dark_frames':len(dark),
         'actual_independent_flat_frames':len(flat),'calibrated_original_dark_flat_sites':int(valid.sum()),
         'recorded_mid_flat_signal_adu':divisor,'original_detector_min_max':[low,top]})


def read(capture,state,calibration,geometry,options):
    values,mask=capture.frame(capture.index(state),'scatter')
    empty,empty_mask=capture.frame(state.empty_frame,'empty')
    incident,monitor_mask=capture.frame(state.incident_frame,'incident')
    dark=calibration.bias
    response=(incident.astype(float)-dark)*state.relative_exposure
    signal=values.astype(float)-empty.astype(float)
    flags=calibration.support_flags.copy()
    ceiling=calibration.saturation
    mark(flags,~(mask&empty_mask&monitor_mask),Reason.MISSING_FRAME)
    mark(flags,(values>=ceiling)|(empty>=ceiling)|(incident>=ceiling),Reason.CODE_AT_CEILING)
    mark(flags,values<=calibration.floor,Reason.CODE_AT_FLOOR)
    mark(flags,~np.broadcast_to(geometry.coverage,values.shape),Reason.UNRESOLVED_GEOMETRY)
    limit=float_value(options.get('minimum_incident_reference_adu',235.),'Minimum independent incident power',2.,60000.)
    mark(flags,(incident-dark)<limit,Reason.LOW_OPEN_SIGNAL)
    scale=capture.optics.pixel_solid_angle_scale
    use=response>0.
    value=np.divide(signal,response,out=np.zeros(signal.shape),where=use)*scale
    blank_fraction=np.divide(empty-dark,response,out=np.zeros(signal.shape),where=use)*scale
    var=np.divide((values.astype(float)+empty.astype(float))*scale**2,response**2,out=np.zeros(signal.shape),where=use)
    extra=(incident.astype(float)+calibration.read_variant)*state.relative_exposure**2
    var+=np.divide(value**2*extra,response**2,out=np.zeros(signal.shape),where=use)
    return Radiance(state,value,np.maximum(var,1e-14),flags,geometry,blank_fraction,calibration.gain,calibration.report|geometry.math|{
                       'actual_optical_state':state.public(),'independent_observed_sample_pixels':int(np.count_nonzero(flags==0)),
                       'measured_quantity':'Absolute sample volume angular coefficient along the actual cell path per steradian; negative noise is retained.',
                       'measured_signal_has_actual_independent_cuvette_subtraction':True})


def profile(view,options):
    valid=view.valid
    effective=valid.sum(axis=0)
    fraction=float_value(options.get('minimum_azimuth_observed_fraction',.70),'Minimum witnessed azimuth mask fraction',.05,1.)
    minimum=max(2,int(np.ceil(fraction*valid.shape[0])))
    number=np.maximum(effective,1.)
    mean=np.sum(np.where(valid,view.value,0.),axis=0)/number
    stochastic=np.sqrt(np.sum(np.where(valid,view.variance,0.),axis=0))/number
    residual=view.value-mean
    azimuth_std=np.sqrt(np.sum(np.where(valid,residual**2,0.),axis=0)/number)
    qualify=effective>=minimum
    return Profile(view.geometry.center_deg,mean,stochastic,qualify,effective,effective/valid.shape[0],azimuth_std,{
            'actual_qualified_angle_columns':int(qualify.sum()),'required_native_azimuth_original_fraction':fraction,
            'physically_observed_native_state':view.state.public(),'azimuth_averaging_keeps_independent_camera_and_angle_evidence':True})


class Visit:
    def __init__(self, capture, options):
        self.capture=capture
        self.options=options
        self.detector=detector(capture,options)
        self._geometry=None
        self._fields={}

    @property
    def geometry(self):
        if self._geometry is None:
            self._geometry=angles.read(self.capture,self.options)
        return self._geometry

    def state(self, state):
        if state.name not in self._fields:
            self._fields[state.name]=read(self.capture,state,self.detector,self.geometry,self.options)
        return self._fields[state.name]
