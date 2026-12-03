"""Conditional continuous particle distributions from supported finite angle images."""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite import hermgauss

from . import inversion, mie
from .layers import Reason, mark
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class Distribution:
    measurement: np.ndarray
    best_distribution: np.ndarray
    monodisperse_fit: np.ndarray
    independent_difference: np.ndarray
    flags: np.ndarray
    report: dict


def density_nodes(median,log_sigma,z,v):
    theta=np.exp(np.log(median)+np.sqrt(2.)*log_sigma*z)
    return theta,v/np.sqrt(np.pi)


def _gauges(visit,options):
    median=inversion.interval(options,'lognormal_bead_median_range_um',(10.,17.),'Physical number median diameter',.09,23.)
    width=inversion.interval(options,'lognormal_bead_sigma_range',(0.,.19),'Dimensionless lognormal diameter spread',0.,.34)
    size=int_value(options.get('lognormal_diameter_trials',21),'Count of true particle median candidates',7,60)
    spread=int_value(options.get('lognormal_sigma_trials',13),'Count of width candidates',5,40)
    number=int_value(options.get('particle_log_quadrature_nodes',7),'Real integral nodes per population',4,15)
    if size*spread*number>3300:
        raise InputError('The conditional continuous population search needs fewer optical candidates.')
    index=float_value(options.get('lognormal_qualified_particle_index',visit.capture.optics.reference_index),'Independent particle index',1.001,4.5)
    return np.linspace(*median,size),np.linspace(*width,spread),*hermgauss(number),index


def _mixed_signature(visit,states,middle,log_sigma,z,v,index):
    orders,weight=density_nodes(middle,log_sigma,z,v)
    # Limiting the maximum size prevents overrun near the material resonance;
    # the missed tail cannot silently be counted as a smaller population.
    if not np.isfinite(orders).all() or orders[-1]>780*min(row.state.wavelength_um for row in states)/(2*np.pi*visit.capture.optics.medium_index):
        return None
    if log_sigma<=1e-12:
        return inversion.signature(visit,states,middle,index)
    line=np.stack([inversion.signature(visit,states,d,index) for d in orders])
    return weight@line


def _normalized_likelihood(target,weight,design):
    denominator=np.dot(weight,design**2)
    if denominator<=1.e-15:
        return float('inf'),0.
    strength=float(max(np.dot(weight,design*target)/denominator,0.))
    error=np.dot(weight,(target-strength*design)**2)
    return float(error),strength


def _distribution_model(current,state,angles,center,width,kernel,num,index):
    diameters,weight=density_nodes(center,width,kernel,num)
    matrix=np.stack([mie.model(d,state.wavelength_um,index,current.capture.optics.medium_index,angles).branch(state.polarization)
                     for d in diameters])
    return weight@matrix


def fit_size_distribution(visit,state,options):
    primary,held,path=inversion.series(visit,options)
    y,w=inversion._input_shape(primary,options)
    medians,spreads,z,v,index=_gauges(visit,options)
    if len(medians)*len(spreads)*len(z)*len(y)>2_650_000:
        raise InputError('Choose fewer actual source optical degrees for this conditional distribution.')
    fits=[]
    zero=[]
    for d in medians:
        mono=inversion.signature(visit,primary,d,index)
        zerr,zscale=_normalized_likelihood(y,w,mono)
        zero.append((zerr,float(d),zscale))
        for s in spreads:
            native=_mixed_signature(visit,primary,d,s,z,v,index)
            if native is None:
                continue
            err,scale=_normalized_likelihood(y,w,native)
            fits.append((err,float(d),float(s),scale))
    if not fits:
        raise InputError('No allowed physical diameter distribution stays inside the stable scatter model bounds.')
    loss,d,width,mass=min(fits)
    prev,mono,other_mass=min(zero)
    delta=max(0.,prev-loss)
    physical_limit=float_value(options.get('polydispersity_confidence_change',16.),'Likelihood increment for physical diameter distribution',.01,1e4)
    feasible=[row for row in fits if row[0]<=loss+physical_limit]
    lower=float(np.min([row[2] for row in feasible])); upper=float(np.max([row[2] for row in feasible]))
    distribution=[]
    for r in held:
        v0=_mixed_signature(visit,[r],d,width,z,v,index)
        if v0 is None:
            continue
        best=mass*v0
        forecast=other_mass*inversion.signature(visit,[r],mono,index)
        actual=r.profile.mean[r.score]
        distribution.append({'separate_independent_wavelength':r.state.public(),'native_lognormal_held_rmse':float(np.sqrt(np.mean((actual-best)**2))),
            'native_monodisperse_held_rmse':float(np.sqrt(np.mean((actual-forecast)**2))),'true_source_record_count':int(r.score.sum())})
    image=visit.state(state)
    wv=image.geometry.center_deg
    line=_distribution_model(visit,state,wv,d,width,z,v,index)*mass*state.path_mm/path
    baseline=mie.model(mono,state.wavelength_um,index,visit.capture.optics.medium_index,wv).branch(state.polarization)*other_mass*state.path_mm/path
    best=np.broadcast_to(line,image.value.shape)
    first=np.broadcast_to(baseline,image.value.shape)
    note={'calibrated_lognormal_median_um':d,'conditional_natural_log_of_relative_spread':width,'actual_log_width_bounds':[lower,upper],
          'conditional_number_path_density_um2':mass,'physical_population_number_p10_p90_um':[float(d*np.exp(-1.281552*width)),float(d*np.exp(1.281552*width))],
          'native_independent_mean_squared_error':loss,'same_model_fixed_monodisperse_diameter_um':mono,'native_monodisperse_chi2':prev,
          'change_of_population_conditional_likelihood':delta,'verified_training_measurement_population_classes':[r.state.public() for r in primary],
          'independently_held_native_optical_data':distribution,'model_based_width_is_not_direct_particle_count_or_unobserved_geometry':True}
    return Distribution(image.value,best,first,image.value-best,image.flags,note)
