"""Fit measured angular radiance against physical bead models and independent holdouts."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

from . import mie, radiometry
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points, sequence


def interval(options,key,default,label,lower,upper):
    low,high=sequence(options.get(key,list(default)),label,2,2)
    low=float_value(low,label+' lower',lower,upper)
    high=float_value(high,label+' upper',lower,upper)
    if low>=high:
        raise InputError(f'{label} requires a strictly increasing physical interval.')
    return low,high


@dataclass(frozen=True)
class ReferenceSeries:
    state: object
    field: object
    profile: object
    score: np.ndarray
    path_scale: float


@dataclass(frozen=True)
class ShapeFit:
    diameter: float
    index: float
    density: float
    expected: np.ndarray
    observed: np.ndarray
    residual: np.ndarray
    lower_score: np.ndarray
    flags: np.ndarray
    document: dict


def series(visit,options):
    all_states=visit.capture.states
    training=[s for s in all_states if not s.independent]
    requested=options.get('fit_state_ids')
    if requested is not None:
        if not isinstance(requested,list) or not requested or any(not isinstance(k,str) for k in requested) or len(requested)!=len(set(requested)):
            raise InputError('Choose distinct recorded scattering training state IDs.')
        actual={s.name:s for s in training}
        if not set(requested)<=set(actual):
            raise InputError('A held or unavailable state cannot be used as training.')
        training=[actual[key] for key in requested]
    minimum=int_value(options.get('minimum_native_angle_observations',18),'Minimum backed scattering angle columns',5,visit.capture.shape[1])
    average=train_length(visit,training,options)
    w_lo,w_hi=interval(options,'scattering_fit_angle_interval_deg',(3.,156.),'Physical angle support for fitted scattering',0.,180.)
    accepted=[]
    hold=[]
    for state in (*training,*(s for s in all_states if s.independent)):
        view=visit.state(state)
        profile=radiometry.profile(view,options)
        usable=profile.measured_columns&(profile.theta_deg>=w_lo)&(profile.theta_deg<=w_hi)
        if int(usable.sum())<minimum:
            continue
        row=ReferenceSeries(state,view,profile,usable,state.path_mm/average)
        (hold if state.independent else accepted).append(row)
    if not accepted:
        raise InputError('No original measured training state has enough independent angle rows.')
    return accepted,hold,average


def train_length(visit,states,options):
    if not states:
        raise InputError('No directly measured training scattering states are available.')
    return float_value(options.get('density_referenced_cell_length_mm',states[0].path_mm),'Physical density reference path mm',.002,1200.)


def _input_shape(inputs,options):
    y=np.concatenate([a.profile.mean[a.score] for a in inputs])
    sd=np.concatenate([a.profile.uncertainty[a.score] for a in inputs])
    relative=float_value(options.get('scattering_relative_systematic_error',.017),'Relative optical reference uncertainty',0.,1.)
    negligible=float_value(options.get('scattering_absolute_noise_floor',.00007),'Radiometric non-shot uncertainty floor',.0000001,1.)
    weights=1./np.maximum(sd**2+(relative*y)**2,negligible**2)
    return y,weights


def signature(visit,rows,diameter,index):
    medium=visit.capture.optics.medium_index
    return np.concatenate([mie.model(diameter,row.state.wavelength_um,index,medium,row.profile.theta_deg[row.score]).branch(row.state.polarization)*row.path_scale
                           for row in rows])


def fit_shape(visit,state,options,joint):
    accepted,hold,path=series(visit,options)
    d0,d1=interval(options,'diameter_search_um',(2.,22.),'Physical diameter bracket µm',.025,75.)
    size=int_value(options.get('diameter_steps',71),'Physical diameter grid size',9,350)
    span=np.linspace(d0,d1,size)
    nominal=visit.capture.optics.reference_index
    if joint:
        n0,n1=interval(options,'index_search',(max(1.005,nominal-.075),min(4.5,nominal+.075)),'Physical particle index bracket',1.001,4.8)
        nsize=int_value(options.get('index_steps',21),'Physical refractive-index grid size',5,71)
        indices=np.linspace(n0,n1,nsize)
    else:
        indices=np.array([float_value(options.get('reference_particle_material_index',nominal),'Referenced bead real index',1.001,4.8)])
    if len(span)*len(indices)*sum(int(row.score.sum()) for row in accepted)>1_700_000:
        raise InputError('Use fewer candidate sizes, indices or recorded angles for the physical inversion.')
    y,w=_input_shape(accepted,options)
    trials=[]
    for d in span:
        for n in indices:
            expect=signature(visit,accepted,d,n)
            denom=np.dot(w,expect**2)
            density=float(max(np.dot(w,expect*y)/max(denom,1.e-18),0.))
            error=float(np.dot(w,(density*expect-y)**2))
            information=1./np.sqrt(denom) if denom>0 else np.inf
            trials.append((error,float(d),float(n),density,information))
    trials.sort()
    error,d,index,mass,uncertainty=trials[0]
    delta=float_value(options.get('bead_fit_score_increment',9.6),'Physically retained population fit candidates',.01,50000.)
    allowed=np.array([row[1:5] for row in trials if row[0]<=error+delta])
    medium=visit.capture.optics.medium_index
    v=visit.state(state)
    selected=mie.model(d,state.wavelength_um,index,medium,v.geometry.center_deg)
    ppm=selected.branch(state.polarization)*mass*state.path_mm/path
    observed=v.value
    expected=np.broadcast_to(ppm,v.value.shape)
    changed=v.flags.copy()
    reliable=np.broadcast_to(v.geometry.coverage,v.value.shape)
    mark(changed,~reliable,Reason.UNRESOLVED_GEOMETRY)
    held_receipt=[]
    for row in hold:
        one=signature(visit,[row],d,index)*mass
        obs=row.profile.mean[row.score]
        err0=float(np.sqrt(np.mean((one-obs)**2)))
        held_receipt.append({'actual_state':row.state.public(),'held_observed_angle_columns':int(row.score.sum()),'held_angular_model_rmse_per_sr':err0})
    summary={'conditional_bead_diameter_um':d,'adopted_index':index,'population_areal_number_per_um2':mass,
             'relative_standard_density_uncertainty':uncertainty/mass if mass>0 and np.isfinite(uncertainty) else None,
             'conditional_diameter_nm_bounds':(1000*np.array([allowed[:,0].min(),allowed[:,0].max()])).tolist(),
             'conditional_particle_index_bounds':[float(allowed[:,1].min()),float(allowed[:,1].max())],
             'actual_confidence_models':len(allowed),'reference_length_mm':path,'recorded_training_states':[r.state.public() for r in accepted],
             'indeed_independent_held_optical_states':held_receipt,'particle_count_density_per_mm3':mass*1e6/path,
             'native_conditioned_weighted_error':error/max(len(y)-len(indices)-1,1),
             'model_single_physical_bead_extinction_um2':selected.extinction_um2,
             'model_single_physical_bead_scattering_um2':selected.scattering_um2,'detector_result_equation':'Supported image radiance is fitted against absolute differential cross section times measured population path density.'}
    return ShapeFit(d,index,mass,expected,observed,observed-expected,np.broadcast_to(np.sqrt(v.variance),observed.shape),changed,summary)


def population(visit,state,options):
    fit_rows,held,path=series(visit,options)
    default=[2.8,14.]
    values=sequence(options.get('particle_size_classes_um',default),'Standard particle size classes',2,26)
    values=np.array([float_value(d,'Certified bead class diameter µm',.025,70.) for d in values])
    if np.any(np.diff(values)<=0):
        raise InputError('Declare strictly increasing independently certified bead class widths.')
    medium=visit.capture.optics.medium_index
    n=float_value(options.get('common_bead_index',visit.capture.optics.reference_index),'Common certified particle index',1.001,4.8)
    y,w=_input_shape(fit_rows,options)
    signature_matrix=np.stack([signature(visit,fit_rows,d,n) for d in values],axis=1)
    W=np.sqrt(w)
    A=signature_matrix*W[:,None]
    b=y*W
    alpha=float_value(options.get('population_regularization',.00),'Non-negative population first difference coupling',0.,1e6)
    if alpha>0 and len(values)>2:
        rough=np.diff(np.eye(len(values)),n=2,axis=0)*np.sqrt(alpha)
        A=np.vstack((A,rough))
        b=np.r_[b,np.zeros(len(rough))]
    fit=lsq_linear(A,b,bounds=(0.,np.inf),lsmr_tol='auto')
    parts=fit.x
    v=visit.state(state)
    types=[mie.model(d,state.wavelength_um,n,medium,v.geometry.center_deg) for d in values]
    expected=np.sum(np.stack([amount*part.branch(state.polarization) for amount,part in zip(parts,types)]),axis=0)*state.path_mm/path
    check=[]
    for row in held:
        m=np.stack([signature(visit,[row],d,n) for d in values],axis=-1)
        observed=row.profile.mean[row.score]
        check.append({'actual_state':row.state.public(),'held_separate_optical_residual':float(np.sqrt(np.mean((m@parts-observed)**2)))})
    S=parts.sum()
    info={'declared_physical_classes_um':values.tolist(),'observed_density_by_class_per_um2':parts.tolist(),
          'original_population_classes_inverse_condition':float(np.linalg.cond(A)),
          'total_fit_native_observations':len(y),'absolute_model_optical_depth':float(sum(x*r.extinction_um2 for x,r in zip(parts,types))),
          'particle_d50_um_discrete':float(values[np.argmax(np.cumsum(parts)>=.5*S)]) if S>1.e-20 else None,
          'absolute_population_number_per_mm3':float(S)*1.e6/path,'actual_training_optical_states':[f.state.public() for f in fit_rows],
          'retained_held_actual_mixture_optical_states':check,'fit_conditional_rmse':float(np.sqrt(np.mean((signature_matrix@parts-y)**2)))}
    return v,np.broadcast_to(expected,v.value.shape),info
