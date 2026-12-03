"""Compare angular bead models across separately observed detector sectors."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

from . import inversion, mie
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points, sequence


@dataclass(frozen=True)
class SectorEvidence:
    physically_selected_part: np.ndarray
    local_density: np.ndarray
    local_model_mismatch: np.ndarray
    alternative_density: np.ndarray
    flags: np.ndarray
    sector_id: np.ndarray
    report: dict


def _identity(capture,options):
    values=sequence(options.get('sector_model_diameter_classes_um',[2.8,14.]),'Independent physical bead class shapes',2,12)
    cutoff=[float_value(one,'Physical bead diameter definition µm',.025,27.) for one in values]
    if np.any(np.diff(cutoff)<=0):
        raise InputError('The candidate physical class diameters must be increasing.')
    index=float_value(options.get('sector_model_nominal_particle_index',capture.optics.reference_index),'Independent particle index',1.001,4.8)
    return cutoff,index


def _response(series,capture,classes,index):
    result=[]
    for row in series:
        state=row.state
        by_degree=row.profile.theta_deg
        p=[mie.model(d,state.wavelength_um,index,capture.optics.medium_index,by_degree).branch(state.polarization)*row.path_scale for d in classes]
        result.append(np.stack(p,axis=-1))
    return result


def _data(current,model,indices,counts,floor):
    A=[]
    V=[]
    W=[]
    for stored,reference in zip(current,model):
        original=stored.field
        exposed=original.valid[indices]&stored.score[None,:]
        rows=np.where(exposed.sum(axis=0)>=counts)[0]
        if rows.size==0:
            continue
        n=exposed.sum(axis=0)[rows]
        f=original.value[indices][:,rows]
        real=exposed[:,rows]
        values=np.sum(np.where(real,f,0.),axis=0)/n
        s=np.sqrt(np.sum(np.where(real,original.variance[indices][:,rows],0.),axis=0))/n
        uncertainty=np.maximum(s,floor)
        A.append(reference[rows]); V.append(values); W.append(1./uncertainty)
    return (np.concatenate(A),np.concatenate(V),np.concatenate(W)) if A else None


def compare(visit,state,options):
    capture=visit.capture
    measured,held,path=inversion.series(visit,options)
    n_sectors=int_value(options.get('number_of_physical_azimuth_regions',5),'Distinct nonoverlapping physical azimuth regions',2,min(16,capture.shape[0]//2))
    classes,n=_identity(capture,options)
    expected=_response(measured,capture,classes,n)
    witness=_response(held,capture,classes,n)
    indices=np.array_split(np.arange(capture.shape[0]),n_sectors)
    floor=float_value(options.get('sector_fitted_radiance_noise_floor',.00016),'Sector inverse physically relevant uncertainty',1.e-9,.4)
    need=int_value(options.get('sector_minimum_independent_angle_model_points',22),'Native distinct angular samples within a sector',4,2000)
    coverage=float_value(options.get('minimum_physical_sector_coverage_fraction',.6),'Minimum witnessed angular detector sites in each sector',.1,1.)
    effective=[max(2,int(np.ceil(len(batch)*coverage))) for batch in indices]
    key=int_value(options.get('sector_displayed_class_index',len(classes)-1),'Selected actual modeled class',0,len(classes)-1)
    images=[np.zeros(capture.shape) for _ in range(5)]
    selected,density,mismatch,alternate,sector_map=images
    flags=np.zeros(capture.shape,dtype=np.uint16)
    logged=[]
    for i,(part,amount) in enumerate(zip(indices,effective)):
        block=_data(measured,expected,part,amount,floor)
        center=visit.geometry.azimuth_deg[part]
        if block is None or len(block[1])<need:
            flags[part]=int(Reason.MISSING_FRAME)
            logged.append({'sector':i+1,'first_and_last_measured_extent_deg':[float(center[0]),float(center[-1])],
              'supported_training_angular_cells':len(block[1]) if block is not None else 0,'conditionally_identified':False})
            continue
        A,y,w=block
        conditioned=A*w[:,None]
        result=lsq_linear(conditioned,y*w,bounds=(0.,np.inf),lsmr_tol='auto')
        sizes=result.x
        error=np.sqrt(np.mean((A@sizes-y)**2))
        polarized_fit=_data(held,witness,part,amount,floor)
        independently_held=None
        if polarized_fit and len(polarized_fit[1])>=need:
            independently_held=float(np.sqrt(np.mean((polarized_fit[0]@sizes-polarized_fit[1])**2)))
        model=mie.model(classes[key],state.wavelength_um,n,capture.optics.medium_index,visit.geometry.center_deg).branch(state.polarization)
        low=state.path_mm/path
        selected[part]=sizes[key]*model*low
        density[part]=sizes[key]
        mismatch[part]=error
        alternate[part]=np.sum(sizes)-sizes[key]
        sector_map[part]=i+1
        logged.append({'sector':i+1,'azimuth_sample_bounds_deg':[float(center[0]),float(center[-1])],
                         'standard_fit_absolute_class_coefficients':sizes.tolist(),'independent_original_angle_count':len(y),
                         'training_measured_residual':float(error),'independent_held_vs_model_error':independently_held,
                         'physical_condition':float(np.linalg.cond(conditioned)),
                         'conditionally_identified':bool(result.success)})
    flags|=visit.state(state).flags
    result={'physical_azimuth_partition_argument':n_sectors,'actual_source_training_states':[row.state.public() for row in measured],
            'independent_held_optical_source_by_sector':[row.state.public() for row in held],
            'coordinate_system':capture.optics.public(),'certified_candidate_size_classes_um':classes,
            'sector_specific_population_families':logged,'native_regions_with_calibrated_angular_data':sum(row['conditionally_identified'] for row in logged),
            'physical_scope':'A sector-specific equivalent spherical density can signal anisotropy as well as population change. It is not a local fluid concentration map.'}
    return SectorEvidence(selected,density,mismatch,alternate,flags,sector_map,result)
