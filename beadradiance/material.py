"""Conditional material absorption inferred from angular images and independent extinction."""
from dataclasses import dataclass

import numpy as np

from . import inversion, mie, pupil
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Absorbing:
    model: np.ndarray
    observed: np.ndarray
    residual: np.ndarray
    flags: np.ndarray
    actual_conditional_density: float
    document: dict


def _direct_observation(visit,state,options):
    q=pupil.read(visit.capture,options).report
    independent=q['ballistic_only_to_empty_power_ratio']
    if independent is None or not 0.<independent<1.:
        raise InputError('An actually observed unmasked collimated extinction is required to distinguish material loss.')
    gap=float_value(options.get('material_held_extinction_sigma',.0022),'Independently backed ballistic observation tolerance',.00001,.4)
    physical=float(-np.log(independent))
    first=visit.capture.states[0]
    if abs(first.wavelength_um-visit.capture.optics.emission_reference_wavelength_um)>1e-5:
        raise InputError('The angular fixture does not record compatible spectral conditions for the ballistic measurement.')
    return physical,gap,first,q


def model_extinction(visit,state,options):
    rows,review,path=inversion.series(visit,options)
    original,margin,power,readback=_direct_observation(visit,state,options)
    d0,d1=inversion.interval(options,'absorbing_particle_diameter_um',(3.8,6.2),'Physical absorbing bead diameter',.07,29.)
    k0,k1=inversion.interval(options,'absorption_index_interval',(0.,.072),'Bead imaginary refractive index bounds',0.,.8)
    dims=int_value(options.get('absorption_diameter_count',25),'Physical bead diameter candidates',7,80)
    count=int_value(options.get('absorption_index_count',37),'Measured material loss candidates',6,80)
    if count*dims*sum(int(row.score.sum()) for row in rows)>2_000_000:
        raise InputError('The physical complex index inversion has too many native angle trials.')
    material=float_value(options.get('loss_real_particle_index',visit.capture.optics.reference_index),'Independent real material index',1.001,4.5)
    medium=visit.capture.optics.medium_index
    observation,weights=inversion._input_shape(rows,options)
    y=np.r_[observation,original]
    w=np.r_[weights,1./margin**2]
    trials=[]
    for d in np.linspace(d0,d1,dims):
        for k in np.linspace(k0,k1,count):
            index=material+1j*k
            current=inversion.signature(visit,rows,d,index)
            props=mie.model(d,power.wavelength_um,index,medium,[90.])
            w2=np.r_[current,props.extinction_um2*power.path_mm/path]
            denom=float(np.sum(w*w2**2))
            mass=max(float(np.dot(w,w2*y))/max(denom,1e-14),0.)
            err=float(np.sum(w*(w2*mass-y)**2))
            trials.append((err,float(d),float(k),mass,props.extinction_um2,props.scattering_um2))
    best=sorted(trials)
    residual,diameter,imag,mass,ext,scat=best[0]
    limit=float_value(options.get('relative_loss_candidate_increment',12.),'Loss fit score compatibility bound',.01,1000.)
    kept=[value for value in best if value[0]<=residual+limit]
    image=visit.state(state)
    shape_model=mie.model(diameter,state.wavelength_um,material+1j*imag,medium,image.geometry.center_deg)
    plane=np.broadcast_to(shape_model.branch(state.polarization)*mass*state.path_mm/path,image.value.shape)
    remaining=[]
    for row in review:
        held=row.profile.mean[row.score]
        forecast=inversion.signature(visit,[row],diameter,material+1j*imag)*mass
        mismatch=float(np.sqrt(np.mean((held-forecast)**2)))
        remaining.append({'held_state':row.state.public(),'measured_independent_angular_residual_per_sr':mismatch})
    upper=max(a[2] for a in kept)
    lower=min(a[2] for a in kept)
    accepted=[a[1] for a in kept]
    info={'physical_absorption_candidate_mass_per_um2':mass,'conditional_diameter_um':diameter,'provided_real_bead_index':material,
          'conditional_particle_imaginary_index':imag,'conditional_imaginary_index_bracket':[lower,upper],
          'physical_candidate_diameter_range_um':[min(accepted),max(accepted)],'ballistic_original_od':original,
          'modeled_absolute_single_sphere_extinction_um2':ext,'modeled_absolute_single_sphere_scattering_um2':scat,
          'modeled_absolute_single_sphere_absorption_um2':max(0.,ext-scat),'modeled_population_cross_check_od':mass*ext*power.path_mm/path,
          'independently_held_angular_original_residuals':remaining,'used_distinct_ballistic_native_frame':readback['source_original_images']['ballistic'],
          'guarded_joint_likelihood_value':residual,'joint_model_uses_true_separately_measured_attenuation':True,
          'unmodeled_non_spherical_or_multiparticle_cross_sections_can_bias_the_inverse':True}
    return Absorbing(plane,image.value,image.value-plane,image.flags,mass,info)


@dataclass(frozen=True)
class OpticalTheorem:
    native_band: np.ndarray
    modeled_power: np.ndarray
    discrepancy: np.ndarray
    flags: np.ndarray
    results: dict


def conservative_cross_section(visit,state,options):
    import numpy as np
    from . import angular_budget

    d=float_value(options.get('theorem_particle_diameter_um',14.),'Physical reference bead diameter µm',.025,29.)
    n=float_value(options.get('theorem_particle_index',visit.capture.optics.reference_index),'Physical reference sphere material',1.001,4.7)
    k=float_value(options.get('theorem_material_imaginary_index',0.),'Physical reference sphere extinction',0.,.5)
    density=float_value(options.get('theorem_reference_number_path_density',.000286),'Independently counted optical path density',1e-9,.5)
    grid=np.linspace(0.,180.,6001)
    exact,physical=mie.total_angular(d,state.wavelength_um,n+1j*k,visit.capture.optics.medium_index,grid)
    step=visit.geometry.center_deg
    projection=mie.model(d,state.wavelength_um,n+1j*k,visit.capture.optics.medium_index,step).branch(state.polarization)*density
    local=angular_budget.integrated(visit,state,options)
    data=np.broadcast_to(projection,local.observed.shape)*local.outside_model
    e=physical.extinction_um2; s=physical.scattering_um2
    beta=float(exact[-1])
    if e+1e-8<s or abs(beta-s)>max(1e-5,.02*s):
        raise InputError('The numerical scattering law exceeds conservative integration error for this size parameter.')
    return OpticalTheorem(local.observed,data,local.observed-data,local.flags,local.report|{
             'modeled_complete_differential_optical_scattering_integral_um2':beta,'analytical_mie_scattering_cross_section_um2':s,
             'analytical_total_extinction_um2':e,'conditioned_assumed_mechanical_number_density':density,
             'closed_sphere_scatter_relative_numeric_error':abs(beta-s)/max(s,1.e-18),'uses_all_angles_only_in_theoretical_prediction':True,
             'physical_component_prefactors_are_mie_hypotheses_not_originals':True})
