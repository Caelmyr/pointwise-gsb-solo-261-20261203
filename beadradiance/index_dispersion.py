"""Fit wavelength-dependent bead index on independently recorded phase functions."""
from dataclasses import dataclass

import numpy as np

from . import inversion, mie, pupil
from .layers import Reason, mark
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class Dispersion:
    optics: np.ndarray
    calibrated: np.ndarray
    dispersion_shift: np.ndarray
    flags: np.ndarray
    document: dict


def _choices(visit,options):
    size=float_value(options.get('known_dispersion_bead_diameter_um',7.),'Independently measured sphere bead diameter µm',.06,28.)
    b=inversion.interval(options,'physical_particle_dispersion_interval_um2',(0.,.055),'Physically allowable Cauchy coefficient µm²',0.,.18)
    bq=int_value(options.get('measured_dispersion_coefficient_candidates',34),'Independent coefficient proposals',7,90)
    n=inversion.interval(options,'particle_reference_index_asymptote',(1.44,1.62),'Asymptotic material index',1.001,4.5)
    nq=int_value(options.get('particle_asymptotic_index_candidates',28),'Independent index proposals',5,90)
    return size,np.linspace(*b,bq),np.linspace(*n,nq)


def _row(visit,rows,diameter,index,B):
    medium=visit.capture.optics.medium_index
    signatures=[]
    for row in rows:
        state=row.state
        wav=state.wavelength_um
        theory=mie.model(diameter,wav,index+B/wav**2,medium,row.profile.theta_deg[row.score]).branch(state.polarization)
        signatures.append(theory*row.path_scale)
    return np.concatenate(signatures)


def _candidate_table(visit,rows,data,w,size,disp,indices):
    if len(disp)*len(indices)*len(data)>1_850_000:
        raise InputError('Choose a smaller physically supported spectral index search or fewer observed states.')
    trials=[]
    for n in indices:
        for b in disp:
            model=_row(visit,rows,size,n,b)
            denom=float(np.dot(w,model**2))
            if denom<=1.e-15:
                continue
            concentration=float(max(np.dot(data,w*model)/denom,0.))
            mismatch=float(np.dot(w,(data-concentration*model)**2))
            trials.append((mismatch,float(n),float(b),concentration))
    return sorted(trials)


def _independent_read(visit,held,diameter,n,B,density):
    rows=[]
    if not held:
        return rows
    for actual in held:
        comparison=density*_row(visit,[actual],diameter,n,B)
        observed=actual.profile.mean[actual.score]
        rows.append({'independent_held_actual_state':actual.state.public(),
                     'conditioned_actual_same_state_index':n+B/actual.state.wavelength_um**2,
                     'independently_observed_comparison_angular_bins':int(actual.score.sum()),
                     'held_physically_calibrated_native_rmse':float(np.sqrt(np.mean((observed-comparison)**2)))})
    return rows


def fit_dispersion(visit,state,options):
    rows,held,path=inversion.series(visit,options)
    if len({row.state.wavelength_um for row in rows})<2:
        raise InputError('At least two distinct physical wavelengths must be part of the measured index fit.')
    if not held:
        raise InputError('This dispersive model needs a separate excluded wavelength to verify its prediction.')
    size,disp,index=_choices(visit,options)
    y,w=inversion._input_shape(rows,options)
    candidates=_candidate_table(visit,rows,y,w,size,disp,index)
    if not candidates:
        raise InputError('No material index values give a physically supported population model.')
    error,n,B,amount=candidates[0]
    shell=float_value(options.get('particle_dispersion_interval_score_change',14.),'Supported dispersive physical candidate tolerance',.001,1e5)
    nearby=[p for p in candidates if p[0]<=error+shell]
    other=min((x for x in candidates if x[2]==0.),default=None)
    model_wavelength=state.wavelength_um
    specific=n+B/model_wavelength**2
    source=visit.capture
    actual=visit.state(state)
    angles=actual.geometry.center_deg
    volume=amount*state.path_mm/path
    local=mie.model(size,model_wavelength,specific,source.optics.medium_index,angles).branch(state.polarization)*volume
    reference=(mie.model(size,model_wavelength,other[1],source.optics.medium_index,angles).branch(state.polarization)*other[3]*state.path_mm/path
               if other is not None else np.zeros(local.shape))
    shape=source.shape
    emitted=np.broadcast_to(local,shape)
    const=np.broadcast_to(reference,shape)
    proof=None
    if 'pupil' in source.arrays:
        closed=pupil.read(source,options).report['ballistic_only_to_empty_power_ratio']
        if closed is not None and 0.<closed<1.:
            wavelength=source.optics.emission_reference_wavelength_um
            distribution=mie.model(size,wavelength,n+B/wavelength**2,source.optics.medium_index,[90.])
            proof={'independently_observed_path':float(-np.log(closed)),'model_at_that_measured_wavelength':distribution.extinction_um2*amount*state.path_mm/path}
    summary={'conditional_all_manual_reference_diameter_um':size,'fitted_spherical_material_cauchy_A':n,
              'cauchy_coefficient_um2':B,'conditional_native_radiance_density_per_um2':amount,
              'genuinely_observed_optical_wavelengths':[row.state.public() for row in rows],
              'statistically_admitted_spectral_parameters_count':len(nearby),
              'conditional_cauchy_B_range_um2':[min(p[2] for p in nearby),max(p[2] for p in nearby)],
              'conditional_A_range':[min(p[1] for p in nearby),max(p[1] for p in nearby)],
              'fitted_index_at_displayed_wavelength':specific,'physically_used_index_function':'n(λ)=A+B/λ²','weighted_relative_error':error,
              'constant_index_model_error':other[0] if other else None,
              'genuinely_independent_held_scatter_spectrum':_independent_read(visit,held,size,n,B,amount),
              'independent_absolute_ballistic_control':proof}
    return Dispersion(emitted,actual.value,emitted-const,actual.flags,summary)
