"""Calibrated directional harmonics and non-spherical source witnesses."""
from dataclasses import dataclass

import numpy as np

from . import physics_checks
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Harmonics:
    mean: np.ndarray
    magnitude: np.ndarray
    signed_axis_deg: np.ndarray
    residual: np.ndarray
    coverage: np.ndarray
    condition: np.ndarray
    predicted: np.ndarray
    valid: np.ndarray
    angle_flags: np.ndarray
    metric: dict


def _fit_columns(view,order,options,radius):
    az=np.deg2rad(view.geometry.azimuth_deg)
    G=np.column_stack((np.ones(az.shape),np.cos(order*az),np.sin(order*az)))
    variance=view.variance
    valid=view.valid
    count=valid.sum(axis=0)
    baseline=float_value(options.get('azimuth_count_noise_floor',.00018),'Conditional detector variation floor',.0000001,1.)**2
    weight=np.where(valid,1./np.maximum(variance,baseline),0.)
    mean_scale=weight.mean(axis=0)
    H=np.einsum('ki,kx,kj->xij',G,weight,G,optimize=True)
    b=np.einsum('ki,kx,kx->xi',G,weight,view.value,optimize=True)
    ev=np.linalg.eigvalsh(H)
    condition=np.sqrt(np.divide(ev[:,-1],ev[:,0],out=np.full(len(count),1e12),where=ev[:,0]>0))
    ceiling=float_value(options.get('maximum_azimuth_angular_condition',9.),'Maximum condition from actual azimuth support',1.01,1000.)
    minimum=int_value(options.get('minimum_original_azimuth_references',max(6,len(az)//2)),
                      'Minimum independently read azimuth sectors per angle',3,len(az))
    supported=(count>=minimum)&(condition<=ceiling)&(ev[:,0]>1e-10)
    coef=np.zeros((len(count),3))
    cov=np.zeros(H.shape)
    if supported.any():
        coef[supported]=np.linalg.solve(H[supported],b[supported,:,None])[...,0]
        cov[supported]=np.linalg.inv(H[supported])
    forecast=G@coef.T
    error=view.value-forecast
    rms=np.sqrt(np.sum(np.where(valid,error**2,0.),axis=0)/np.maximum(count,1))
    blob=np.hypot(coef[:,1],coef[:,2])
    projection=np.divide(coef[:,1:],blob[:,None],out=np.zeros(coef[:,1:].shape),where=blob[:,None]>0)
    material_variance=np.einsum('...i,...ij,...j->...',projection,cov[:,1:,1:],projection,optimize=True)
    allowed=blob>=radius*np.sqrt(np.maximum(material_variance,0.))
    dominant=np.rad2deg(np.arctan2(coef[:,2],coef[:,1]))/order
    return coef,forecast,dominant,blob,rms,count,supported,supported&allowed,condition


def measure(visit,state,options):
    view=visit.state(state)
    order=int_value(options.get('azimuth_harmonic_order',2),'Physical angular harmonic order',1,8)
    evidence=float_value(options.get('minimum_azimuth_harmonic_sigma',4.5),'Minimum independent harmonics significance',.1,40.)
    coef,model,axis,amplitude,rms,n,valid,direction,condition=_fit_columns(view,order,options,evidence)
    floor=float_value(options.get('azimuth_minimum_independent_mean',.0003),'Minimum absolute azimuthal signal for a contrast ratio',.0000001,.9)
    amplitude_ok=valid&(coef[:,0]>=floor)
    amplitude_fraction=np.divide(amplitude,coef[:,0],out=np.zeros(amplitude.shape),where=amplitude_ok)
    a_flags=np.zeros(n.shape,dtype=np.uint16)
    mark(a_flags,~valid,Reason.UNRESOLVED_GEOMETRY)
    mark(a_flags,valid&~amplitude_ok,Reason.LOW_OPEN_SIGNAL)
    direction &= amplitude_ok
    shape=view.value.shape
    flags=np.broadcast_to(a_flags,shape).copy()|view.flags
    cutoff=float_value(options.get('minimum_mean_anisotropic_fraction',.115),'Minimum resolved normalized angular asymmetry',.001,6.)
    anisotropic=direction&(amplitude_fraction>=cutoff)
    x,y=points(options.get('point',[shape[1]//2,shape[0]//2]),shape)
    summary={'azimuth_optical_harmonic_order':order,'qualified_rotation_direction_bins':int(direction.sum()),
             'actual_azimuth_exposure_channel':state.public(),'independent_anisotropic_columns':int(anisotropic.sum()),
             'minimum_qualifying_modulation':cutoff,'actual_local_independent_original_point':view.geometry.point(x,y)|{
                  'resolved_positive_angular_modulation':float(amplitude_fraction[x]) if amplitude_ok[x] else None,
                  'dominant_cyclic_azimuth_deg':float(axis[x]) if direction[x] else None,'supporting_native_azimuth_sectors':int(n[x])},
             'cyclic_orientation_range_degrees':360./order,'raw_detector_coverage_cannot_fill_azimuth_harmonics':True}
    return Harmonics(coef[:,0],amplitude_fraction,axis,rms,n,condition,model,direction,a_flags,summary|{'native_grid_flags_policy':flags.dtype.name})


def return_rotation(initial,state,other,options):
    first=initial.capture
    second=other.capture
    if first.input_hash==second.input_hash or first.specimen!=second.specimen:
        raise InputError('Use separately observed images of the same physical optical cuvette for the rotation proof.')
    matches=[one for one in second.states if abs(one.wavelength_um-state.wavelength_um)<1e-5 and one.polarization==state.polarization]
    if len(matches)!=1:
        raise InputError('The independent rotation needs the same directly read wavelength and polarization.')
    one=measure(initial,state,options)
    two=measure(other,matches[0],options)
    index,witness,limit=physics_checks._axis_map(initial.geometry,other.geometry,options)
    period=one.metric['cyclic_orientation_range_degrees']
    before=one.signed_axis_deg
    after=two.signed_axis_deg[index]
    relative=(after-before+.5*period)%period-.5*period
    validity=witness&one.valid&two.valid[index]
    r=float_value(options.get('minimum_actual_rotation_deg',23.),'Minimum physically significant anisotropy orientation movement',.00001,period/2.)
    altered=validity&(np.abs(relative)>=r)
    info={'initial':one.metric,'independent_return':two.metric,'physical_original_angular_pair_tolerance':limit,
          'actual_paired_direction_columns':int(validity.sum()),'actual_changed_orientation_columns':int(altered.sum()),
          'native_median_physical_orientation_change_deg':float(np.median(relative[validity])) if validity.any() else None,
          'cyclic_azimuth_modulus':period,'no_joint_direction_when_both_amplitudes_lack_original_support':True}
    return relative,validity,altered,one,two,index,info


def mask_decomposition(visit,state,options):
    spectrum=measure(visit,state,options)
    view=visit.state(state)
    shape=view.value.shape
    expected=np.broadcast_to(spectrum.mean,shape)
    ratio=np.broadcast_to(spectrum.magnitude,shape)
    change=spectrum.predicted-expected
    residual=view.value-spectrum.predicted
    flags=np.broadcast_to(spectrum.angle_flags,shape)|view.flags
    receipt=spectrum.metric|{'mean_only_rayleigh_average_is_not_a_replacement_for_original_azimuth':True,
             'native_witness_differences_have_stationary_calibration':True,'same_lattice_parameter_count':3}
    return change,residual,ratio,flags,receipt
