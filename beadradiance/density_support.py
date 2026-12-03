"""Nonnegative physical population bounds from witnessed angular intervals."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from . import inversion, mie, pupil, radiometry
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points, sequence


@dataclass(frozen=True)
class DensityBounds:
    lower: np.ndarray
    upper: np.ndarray
    residual: np.ndarray
    flags: np.ndarray
    receipt: dict


def _physical_classes(capture,options):
    values=sequence(options.get('density_bound_diameters_um',[2.8,14.]),'Independent candidate physical class diameters',2,13)
    diameter=[float_value(d,'Particle size hypothesis µm',.025,34.) for d in values]
    if np.any(np.diff(diameter)<=0):
        raise InputError('Physical population basis must use increasing distinct diameter witness values.')
    index=float_value(options.get('density_bound_known_particle_index',capture.optics.reference_index),'Shared actual bead material index',1.01,4.7)
    return diameter,index


def _held_bands(groups,base,diameters,index,options):
    count=int_value(options.get('population_evidence_angle_bands',14),'Actual distinct native angle wedge groups',4,48)
    coverage=float_value(options.get('population_minimum_band_witness_share',.65),'Minimum angle evidence per physical wedge',.2,1.)
    floor=float_value(options.get('population_interval_radiometry_floor',.00018),'Native absolute radiance floor',1.e-8,.3)
    sigma=float_value(options.get('population_interval_sigma_multiple',3.8),'Native physical evidence interval multiple',.1,40.)
    relative=float_value(options.get('population_shared_scale_fraction',.023),'Retained physical optical scale uncertainty',0.,1.)
    rows=[]
    observation=[]
    tolerances=[]
    types=[]
    for one in groups:
        state=one.state
        full=one.profile.theta_deg
        width=len(full)
        refs=np.array([mie.model(d,state.wavelength_um,index,base.optics.medium_index,full).branch(state.polarization) for d in diameters])
        for indices in np.array_split(np.arange(width),count):
            kept=indices[one.score[indices]]
            if len(kept)<max(2,int(np.ceil(len(indices)*coverage))):
                continue
            w=np.mean(refs[:,kept],axis=1)*one.path_scale
            observed=float(np.mean(one.profile.mean[kept]))
            unc=float(np.sqrt(np.sum(one.profile.uncertainty[kept]**2))/len(kept))
            error=sigma*float(np.hypot(unc,max(floor,relative*abs(observed))))
            rows.append(w)
            observation.append(observed)
            tolerances.append(error)
            types.append({'physical_state':state.name,'original_angle_interval_deg':[float(full[indices[0]]),float(full[indices[-1]])],
                          'independent_indices_used':len(kept),'band_observed_mean_per_sr':observed,'bound_radius_per_sr':error})
    if len(observation)<len(diameters):
        raise InputError('Too few independently witnessed native wedges remain for these physical classes.')
    return np.stack(rows),np.array(observation),np.array(tolerances),types


def _append_extinction(visit,params,rows,obs,err,bands,index,states_path):
    choice=params.get('include_independent_ballistic_constraint',False)
    if type(choice) is not bool:
        raise InputError('Choose whether to use a separate ballistic standard as a condition on population bounds.')
    if not choice:
        return rows,obs,err,None
    native=pupil.read(visit.capture,params)
    physical=native.report['ballistic_only_to_empty_power_ratio']
    if physical is None or not 0.<physical<1.:
        raise InputError('The original data cannot physically support a positive ballistic extinction constraint.')
    state=visit.capture.states[0]
    scale=state.path_mm/states_path
    cross=np.array([mie.model(d,state.wavelength_um,index,visit.capture.optics.medium_index,[90.]).extinction_um2 for d in bands])*scale
    od=-np.log(physical)
    margin=float_value(params.get('ballistic_optical_depth_interval_support',.0035),'Independent optical depth tolerance',.000001,.6)
    return np.vstack((rows,cross)),np.r_[obs,od],np.r_[err,margin],{'independent_pupil_frame':native.report['source_original_images']['ballistic'],
                      'actual_ballistic_optical_depth':float(od),'independent_extinction_half_width':margin}


def _bounded(a,y,err):
    upper=y+err
    lower=y-err
    A=np.vstack((a,-a))
    b=np.r_[upper,-lower]
    n=a.shape[1]
    zero=np.zeros(n)
    root=linprog(zero,A_ub=A,b_ub=b,bounds=(0.,None),method='highs')
    potentials=[]
    if root.success:
        for row in np.vstack((np.eye(n),np.ones(n))):
            small=linprog(row,A_ub=A,b_ub=b,bounds=(0.,None),method='highs')
            big=linprog(-row,A_ub=A,b_ub=b,bounds=(0.,None),method='highs')
            potentials.append([float(small.fun) if small.success else None,float(-big.fun) if big.success else None])
    return root,potentials


def fit_bounds(visit,state,options):
    bands,index=_physical_classes(visit.capture,options)
    sources,held,path=inversion.series(visit,options)
    A,y,delta,raw=_held_bands(sources,visit.capture,bands,index,options)
    coefficients,physical,tolerance,closure=_append_extinction(visit,options,A,y,delta,bands,index,path)
    solution,intervals=_bounded(coefficients,physical,tolerance)
    receipt={'original_model_intervals':raw,'independently_observed_ballistic_condition':closure,
             'primary_original_states':[row.state.public() for row in sources],'calibrated_held_states':[row.state.public() for row in held],
             'material_index':index,'actual_candidate_diameter_um':bands,'native_linear_bound_exists':bool(solution.success),
             'whether_chosen_population_count_is_identified':bool(solution.success and intervals[-1][1] is not None),
             'reference_path_mm':path,'actual_population_intervals_per_um2':intervals[:-1] if intervals else [],
             'total_population_interval_per_um2':intervals[-1] if intervals else None,
             'counts_remain_conditional_to_the_physical_input_classes':True}
    image=visit.state(state)
    flags=image.flags.copy()
    expected=np.zeros(image.value.shape)
    lower=np.zeros(image.value.shape)
    upper=np.zeros(image.value.shape)
    if not solution.success or any(None in span for span in intervals[:-1]):
        mark(flags,np.ones(flags.shape,dtype=bool),Reason.INCONSISTENT_CONTACT)
    else:
        source=visit.capture
        response=np.stack([mie.model(d,state.wavelength_um,index,source.optics.medium_index,image.geometry.center_deg).branch(state.polarization) for d in bands])
        intervals=np.asarray(intervals)
        lower[:]=intervals[:-1,0]@response*state.path_mm/path
        upper[:]=intervals[:-1,1]@response*state.path_mm/path
        expected[:]=solution.x@response*state.path_mm/path
        receipt['summed_point_bounds_are_conservative_not_joint_shape_solutions']=True
    return DensityBounds(lower,upper,image.value-expected,flags,receipt)


def dilution(first,state,second,options):
    if first.capture.specimen!=second.capture.specimen or first.capture.input_hash==second.capture.input_hash:
        raise InputError('A dilution or concentration return needs separate measured images of the same material class.')
    matching=next((row for row in second.capture.states if row.polarization==state.polarization and abs(row.wavelength_um-state.wavelength_um)<1e-7),None)
    if matching is None:
        raise InputError('No same-state independent dilution exists in this native original.')
    image0,y0,ratio0=inversion.population(first,state,options)
    image1,y1,ratio1=inversion.population(second,matching,options)
    ratios=np.array(ratio0['observed_density_by_class_per_um2'])/ratio0.get('reference_length_mm',state.path_mm)
    actual=np.array(ratio1['observed_density_by_class_per_um2'])/ratio1.get('reference_length_mm',matching.path_mm)
    keep=ratios>1e-10
    observed=np.divide(actual,ratios,out=np.zeros(actual.shape),where=keep)
    accepted=float_value(options.get('expected_independent_solution_dilution',.50),'Measured reference dilution to check',.000001,5.)
    tol=float_value(options.get('max_found_physical_dilution_error',.11),'Allowed independent class dilution discrepancy',.000001,2.)
    notes=[]
    for i,label in enumerate(ratio0['declared_physical_classes_um']):
        notes.append({'original_physical_class_um':label,'observed_number_per_um2_mm':float(ratios[i]),
                      'separate_return_number_per_um2_mm':float(actual[i]),'actual_retention':float(observed[i]) if keep[i] else None,
                      'within_independent_dilution':bool(abs(observed[i]-accepted)<=tol) if keep[i] else None})
    return image0,image1,{'initial_population':ratio0,'independent_population_return':ratio1,'each_actual_dilution_class':notes,
        'physically_expected_solution_dilution':accepted,'allowed_independent_class_error':tol,
        'physically_reproduced_size_classes':sum(row['within_independent_dilution'] is True for row in notes)}
