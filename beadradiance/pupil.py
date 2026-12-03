"""Evaluate a physical collection pupil with separately observed ballistic and stray light."""
from dataclasses import dataclass

import numpy as np

from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Aperture:
    direct: np.ndarray
    received: np.ndarray
    glare: np.ndarray
    flags: np.ndarray
    optical_angle_deg: np.ndarray
    columns: np.ndarray
    used_radius_deg: float
    report: dict


def _metadata(capture,options):
    lookup={}
    for i,one in enumerate(capture.pupil_frames):
        if one.role in lookup:
            pick=options.get(f'pupil_{one.role.replace("-","_")}_frame')
            if pick is None:
                raise InputError('Select each actual independent receiving image when the original contains multiple roles.')
            if one.name==pick:
                lookup[one.role]=(i,one)
        else:
            lookup[one.role]=(i,one)
    for role,pointer in lookup.items():
        pick=options.get(f'pupil_{role.replace("-","_")}_frame')
        if pick is not None and pick!=pointer[1].name:
            raise InputError('An independently selected receiving frame is missing from the original.')
    if not {'blank','assembled','ballistic'}<=lookup.keys():
        raise InputError('Optical pupil readings require the separate actual empty, assembled and ballistic detector captures.')
    return lookup


def _originals(capture,rows,options):
    dark=capture.arrays['pupil-dark']
    db=capture.arrays['pupil-dark_mask']
    dark_count=db.sum(axis=0)
    bias=np.sum(np.where(db,dark,0.),axis=0)/np.maximum(dark_count,1)
    cap=int_value(options.get('pupil_camera_ceiling_adu',65500),'Pupil detector clipping ADU',1,65535)
    output={}
    for name,(index,frame) in rows.items():
        plane,mask=capture.frame(index,'pupil')
        kept=mask&(plane<cap)&(dark_count>=2)
        signal=(plane.astype(float)-bias)/frame.incident_adu
        sd2=(plane.astype(float)+np.maximum(bias,1.)/np.maximum(dark_count,1))/frame.incident_adu**2
        output[name]=(signal,sd2,kept)
    return output


def _power(value,variance,valid,into,minimum):
    resolved=valid&into
    truth=float(np.sum(value[resolved]))
    stdev=float(np.sqrt(np.sum(variance[resolved])))
    wanted=int(into.sum())
    count=int(resolved.sum())
    acceptable=wanted>0 and count>=wanted*minimum
    return {'measured_integral_incident_fraction':truth if acceptable else None,'conditional_unshared_shot_sd':stdev if acceptable else None,
            'independently_observed_received_sites':count,'total_original_pupil_sites':wanted,'sufficient_exposure_support':acceptable}


def read(capture,options):
    if 'pupil' not in capture.arrays:
        raise InputError('This observation lacks an original direct-light pupil camera group.')
    chosen=_metadata(capture,options)
    ir=chosen['assembled'][1].physical_iris_deg
    actual=capture.arrays['pupil-angle-deg']
    want=float_value(options.get('pupil_angular_radius_deg',ir if ir is not None else min(.85,float(actual[-1]))),
          'Physical collection pupil radius in degrees',float(actual[1]),float(actual[-1]))
    spread=float_value(options.get('minimum_real_pupil_cell_fraction',.999),'Minimum independently observed native pupil share',.1,1.)
    opt=_originals(capture,chosen,options)
    geometric=actual<=want
    shape=capture.arrays['pupil'].shape[1:]
    into=np.broadcast_to(geometric,shape)
    measured={name:_power(*value,into,spread) for name,value in opt.items()}
    physical=all(measured[name]['sufficient_exposure_support'] for name in ('assembled','blank','ballistic'))
    values={name:value['measured_integral_incident_fraction'] for name,value in measured.items()}
    sigmas={name:value['conditional_unshared_shot_sd'] for name,value in measured.items()}
    blank=values['blank']
    physical=physical and blank>0
    clear=(values['assembled']-values['ballistic'])/blank if physical else None
    reserve=np.hypot(sigmas['assembled'],sigmas['ballistic'])/blank if physical else None
    threshold=float_value(options.get('pupil_minimum_blank_throughput',.995),'Minimum independently transmitted blank light fraction',.0001,1.)
    gap=float_value(options.get('pupil_maximum_ballistic_bias',.009),'Maximum nonballistic light relative to the recorded blank',.00001,.7)
    v0,v1,v2=(opt[k][0] for k in ('blank','assembled','ballistic'))
    cover=opt['blank'][2]&opt['assembled'][2]&opt['ballistic'][2]
    flags=np.zeros(shape,dtype=np.uint16)
    mark(flags,~cover,Reason.PARTNER_MISSING)
    mark(flags,~into,Reason.OUTSIDE_REGION)
    r={'actual_observed_installed_radius_deg':ir,'stated_or_measured_selected_angular_radius_deg':want,
        'used_largest_original_column_angle_deg':float(actual[geometric][-1]),'source_original_images':{k:row.public()|{'frame':index} for k,(index,row) in chosen.items()},
        'raw_per_channel_observations':measured,'actual_empty_branch_power':blank if physical else None,
        'ballistic_only_to_empty_power_ratio':values['ballistic']/blank if physical else None,
        'ordinary_assembled_to_empty_power_ratio':values['assembled']/blank if physical else None,
        'independently_observed_assembled_excess_ratio':clear,'independent_original_shot_sd_for_excess':reserve,
        'actually_independent_holder_excess_ratio':values.get('holder-glow')/blank if physical and values.get('holder-glow') is not None else None,
        'measured_particle_single_scatter_over_blank':values.get('sample-scatter')/blank if physical and values.get('sample-scatter') is not None else None,
        'ordinary_blank_illumination_qualification':bool(blank>=threshold) if physical else None,
        'ordinary_ballistic_bias_qualification':bool(abs(clear)<=gap) if physical else None,
        'clear_pupil_blank_threshold':threshold,'ballistic_independence_threshold':gap,
        'a_known_particle_shape_cannot_replace_either_independent_receiving_measurement':True}
    return Aperture(v2,v1,v1-v2,flags,actual,columns=geometric,used_radius_deg=want,report=r)


def sweep(capture,options):
    actual=read(capture,options)
    index=np.arange(len(actual.optical_angle_deg))
    picked=options.get('maximum_pupil_sweep_columns',100)
    number=int_value(picked,'Maximum selected original pupil trial boundaries',4,250)
    trials=np.unique(np.linspace(1,len(index)-1,min(number,len(index)-1)).astype(int))
    reports=[]
    rows=_metadata(capture,options)
    sources=_originals(capture,rows,options)
    shape=capture.arrays['pupil'].shape[1:]
    gap=float_value(options.get('pupil_maximum_ballistic_bias',.009),'Maximum independently observed nonballistic light ratio',.00001,.7)
    small=float_value(options.get('minimum_real_pupil_cell_fraction',.999),'Minimum physically observed native pupil coverage',.1,1.)
    high=float_value(options.get('pupil_minimum_blank_throughput',.995),'Minimum independent empty port throughput',.0001,1.)
    for i in trials:
        mask=np.broadcast_to(index<=i,shape)
        one,second,third=[_power(*sources[role],mask,small) for role in ('blank','assembled','ballistic')]
        nothing=one['measured_integral_incident_fraction']
        if second['sufficient_exposure_support'] and third['sufficient_exposure_support'] and nothing is not None and nothing>0:
            bias=(second['measured_integral_incident_fraction']-third['measured_integral_incident_fraction'])/nothing
        else:
            bias=None
        reports.append({'actual_trial_boundary_deg':float(actual.optical_angle_deg[i]),'actual_empty_branch_power':nothing,
                        'qualified_independent_detected_bias':bias,'empty_meets_minimum':nothing>=high if nothing is not None else None,
                        'bias_within_limit':abs(bias)<=gap if bias is not None else None})
    return actual,reports
