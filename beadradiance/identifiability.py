"""Identify support-limited physical size/index interpretations of a scatterer."""
from dataclasses import dataclass

import numpy as np

from . import inversion, mie
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Leverage:
    diameter_sensitivity: np.ndarray
    index_sensitivity: np.ndarray
    relative_density_sensitivity: np.ndarray
    measured_scale: np.ndarray
    flags: np.ndarray
    report: dict


def _physical_parameters(visit,options):
    d=float_value(options.get('identifiability_candidate_diameter_um',14.),'Physical reference diameter',.06,27.)
    n=float_value(options.get('identifiability_candidate_index',visit.capture.optics.reference_index),'Physical reference globule index',1.005,4.2)
    gain=float_value(options.get('identifiability_candidate_density_per_um2',.000285),'Reference population line density',1e-9,.1)
    dd=float_value(options.get('identifiability_diameter_step_um',.045),'Physical diameter derivative increment',.00001,min(d*.4,1.5))
    dn=float_value(options.get('identifiability_index_step',.001),'Particle index derivative increment',.000001,.10)
    return d,n,gain,dd,dn


def _columns(visit,state,optical,parameters):
    d,n,f,dd,dn=parameters
    medium=visit.capture.optics.medium_index
    def p(a,b):
        return mie.model(a,state.wavelength_um,b,medium,optical).branch(state.polarization)
    step_d=f*(p(d+dd,n)-p(d-dd,n))/(2.*dd)
    step_n=f*(p(d,n+dn)-p(d,n-dn))/(2.*dn)
    base=f*p(d,n)
    return step_d,step_n,base


def _information(visit,options,parameters):
    used,held,_=inversion.series(visit,options)
    measurement=[]
    weighted_design=[]
    for row in used:
        state=row.state
        theta=row.profile.theta_deg[row.score]
        u=_columns(visit,state,theta,parameters)
        variance=row.profile.uncertainty[row.score]**2
        known_floor=float_value(options.get('identifiability_confidence_radiometry_floor',8e-5),'Independent radiometry floor',1.e-9,.5)**2
        stable=np.sqrt(np.maximum(variance,known_floor))
        dvalues=np.stack(u,axis=-1)*row.path_scale/stable[:,None]
        weighted_design.append(dvalues)
        measurement.append(state.public()|{'native_angular_jacobian_rows':int(row.score.sum()),'path_length_scale':row.path_scale})
    cells=np.concatenate(weighted_design)
    coupled=cells.T@cells
    axes=np.linalg.norm(cells,axis=0)
    normalized=cells/np.maximum(axes,1e-14)
    singular=np.linalg.svd(normalized,compute_uv=False)
    ceiling=float_value(options.get('maximum_joint_support_condition',1100.),'Physically acceptable local fit geometry condition',1.01,1.0e8)
    if singular[0]>ceiling*singular[-1] or np.min(axes)<=1.e-9:
        fit_cov=None
    else:
        cov=np.linalg.inv(coupled)
        fit_cov={'conditional_std_diameter_um':float(np.sqrt(max(cov[0,0],0.))),
                 'conditional_std_index':float(np.sqrt(max(cov[1,1],0.))),
                 'conditional_relative_density_std':float(np.sqrt(max(cov[2,2],0.))),
                 'paired_diameter_index_correlation':float(cov[0,1]/np.sqrt(max(cov[0,0]*cov[1,1],1e-18)))}
    return {'measured_reference_states_and_leverage_rows':measurement,'local_normalized_singular_values':singular.tolist(),
            'local_measured_three_parameter_condition':float(singular[0]/max(singular[-1],1.e-14)),
            'locally_independently_supported_parameters':fit_cov,
            'physical_material_local_model_is_not_global_alias_resolution':True}


def leverage(visit,state,options):
    inputs=_physical_parameters(visit,options)
    a=visit.state(state)
    dd,dn,base=_columns(visit,state,a.geometry.center_deg,inputs)
    shape=a.value.shape
    width=np.maximum(np.sqrt(a.variance),1e-8)
    value=dd[None,:]/width
    idx=dn[None,:]/width
    intensity=base[None,:]/width
    x,y=points(options.get('point',[shape[1]//2,shape[0]//2]),shape)
    proposed={'reference_diameter_um':inputs[0],'reference_particle_index':inputs[1],
             'reference_areal_number_per_um2':inputs[2],'physical_gradient_estimation_steps_um_ri':[inputs[3],inputs[4]],
             'at_actual_detected_angle':a.geometry.point(x,y)|{'physical_diameter_derivative_in_native_noise':float(value[y,x]) if a.valid[y,x] else None,
                    'physical_index_derivative_in_native_noise':float(idx[y,x]) if a.valid[y,x] else None}}
    return Leverage(value,idx,intensity,np.broadcast_to(base,shape),a.flags,proposed|_information(visit,options,inputs))


@dataclass(frozen=True)
class Witness:
    reference: np.ndarray
    alternate: np.ndarray
    residual_delta: np.ndarray
    flags: np.ndarray
    outcome: dict


def compare_hypotheses(visit,state,options):
    rows,held,path=inversion.series(visit,options)
    d,n,_,_,_=_physical_parameters(visit,options)
    d_alt=float_value(options.get('alternate_particle_diameter_um',13.45),'Physically possible rival diameter',.025,29.)
    n_alt=float_value(options.get('alternate_particle_index',n+.017),'Physically possible rival index',1.002,4.8)
    if d==d_alt and n==n_alt:
        raise InputError('Choose distinct physical particle hypotheses.')
    y,w=inversion._input_shape(rows,options)
    shapes=[]
    outcomes=[]
    width=float_value(options.get('maximum_native_competing_model_error',.0011),'Conditional independent hypothesis residual',.0000001,3.)
    for size,index in ((d,n),(d_alt,n_alt)):
        template=inversion.signature(visit,rows,size,index)
        denom=np.dot(w,template**2)
        if denom<=1.e-14:
            raise InputError('The optical original cannot constrain the proposed population scales.')
        mass=float(max(np.dot(y,w*template)/denom,0.))
        state_model=mie.model(size,state.wavelength_um,index,visit.capture.optics.medium_index,visit.geometry.center_deg)
        signature=state_model.branch(state.polarization)*mass*state.path_mm/path
        check=[]
        for row in held:
            measured=row.profile.mean[row.score]
            forecast=mass*inversion.signature(visit,[row],size,index)
            err=float(np.sqrt(np.mean((measured-forecast)**2)))
            check.append({'state':row.state.public(),'actual_rmse_per_sr':err,'meets_independent_model_error':err<=width})
        perfect=float(np.sqrt(np.mean((y-template*mass)**2)))
        outcomes.append({'particle_diameter_um':size,'particle_index':index,'fit_independent_density_per_um2':mass,
                         'native_training_residual_per_sr':perfect,'separate_held_actual_checks':check,
                         'qualifies_train_and_held':perfect<=width and bool(check) and all(r['meets_independent_model_error'] for r in check)})
        shapes.append(signature)
    image=visit.state(state)
    forecasts=[np.broadcast_to(row,image.value.shape) for row in shapes]
    contrast=np.abs(image.value-forecasts[1])-np.abs(image.value-forecasts[0])
    flags=image.flags.copy()
    mark(flags,~np.isfinite(contrast),Reason.PHYSICAL_RANGE)
    return Witness(forecasts[0],forecasts[1],contrast,flags,{'separate_physical_hypotheses':outcomes,
                    'actual_optical_error_tolerance_per_sr':width,'physically_admissible_material_hypotheses':sum(r['qualifies_train_and_held'] for r in outcomes),
                    'optical_extinction_can_retain_ambiguity_under_unseen_branches':True})
