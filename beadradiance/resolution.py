"""Native finite-angle detector integration and independently observed lobe support."""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss

from . import inversion, mie, radiometry
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Finite:
    point_model: np.ndarray
    pixel_model: np.ndarray
    expected_resolution_loss: np.ndarray
    sample_model_disagreement: np.ndarray
    flags: np.ndarray
    report: dict


def _controls(visit,options):
    rad=float_value(options.get('finite_angular_reference_diameter_um',14.),'Physical bead diameter for aperture evaluation',.024,30.)
    nominal=float_value(options.get('finite_angular_bead_index',visit.capture.optics.reference_index),'Compatible bead index',1.001,4.8)
    density=float_value(options.get('finite_angular_bead_areal_density',.000286),'Measured population areal density',1.e-9,.45)
    blur=float_value(options.get('angular_point_spread_sd_degree',.08),'Independent optical point spread angular scale',0.,4.)
    count=int_value(options.get('finite_bin_angular_quadrature',10),'Angular quadrature nodes per native bin',4,35)
    return rad,nominal,density,blur,count


def tiny_partition(geom,nodes):
    base,weight=leggauss(nodes)
    corners=geom.limits_deg
    A,B=corners[:-1],corners[1:]
    euclidean=.5*(B-A)
    mean=.5*(A+B)
    design=mean[:,None]+euclidean[:,None]*base[None,:]
    normalized=weight[None,:]*np.sin(np.deg2rad(design))
    support=normalized.sum(axis=1)
    factor=np.divide(normalized,support[:,None],out=np.zeros(design.shape),where=support[:,None]>0.)
    return design,factor


def _camera_transfer(width,grid,weights,diameter,index,known,wave,polar):
    if width<=1.e-8:
        beam=mie.model(diameter,wave,index,known,grid.ravel()).branch(polar).reshape(grid.shape)
        return np.sum(beam*weights,axis=1)
    shifting=width*np.array([-2.5,-1.5,-.5,.5,1.5,2.5])
    pi=np.exp(-.5*(shifting/width)**2)
    pi/=pi.sum()
    physical=np.clip(grid[...,None]+shifting,0.,180.)
    scattered=mie.model(diameter,wave,index,known,physical.ravel()).branch(polar).reshape(physical.shape)
    average=np.einsum('...i,i->...',scattered,pi,optimize=True)
    return np.sum(average*weights,axis=1)


def finite(visit,state,options):
    img=visit.state(state)
    diameter,index,density,blur,nodes=_controls(visit,options)
    geometry=img.geometry
    x,weights=tiny_partition(geometry,nodes)
    wave=state.wavelength_um
    n=visit.capture.optics.medium_index
    sample=density*_camera_transfer(blur,x,weights,diameter,index,n,wave,state.polarization)
    spike=mie.model(diameter,wave,index,n,geometry.center_deg).branch(state.polarization)*density
    detector_image=np.broadcast_to(sample,img.value.shape)
    nominal=np.broadcast_to(spike,img.value.shape)
    uncertainty=float_value(options.get('finite_measured_model_noise',.0001),'Independently calibrated native angular noise floor',1.e-9,.5)
    local=np.maximum(np.sqrt(img.variance),uncertainty)
    discrepancy=(img.value-detector_image)/local
    flags=img.flags.copy()
    pixel=points(options.get('point',[img.value.shape[1]//2,img.value.shape[0]//2]),img.value.shape)
    xp,yp=pixel
    input_ok=flags[yp,xp]==0
    registered={'original_detector_bin_quadrature_nodes':nodes,'optical_spread_sigma_degree':blur,'recovered_angular_reference_diameter':diameter,
      'physical_refractive_certificate':index,'physical_active_number_path_density_per_um2':density,
      'conditional_forecast_only_has_camera_radiance_valid_where_observed':True,
      'actual_selected_angle_bin':{'native_column_row':[xp,yp],'surveyed_pixel_edges_deg':[float(geometry.limits_deg[xp]),float(geometry.limits_deg[xp+1])],
         'measured_phase_function_per_sr':float(img.value[yp,xp]) if input_ok else None,
         'actual_finite_prediction_per_sr':float(detector_image[yp,xp]) if input_ok else None,
         'center_sample_model_per_sr':float(nominal[yp,xp]) if input_ok else None},'total_binned_model_area_is_conditional':True}
    return Finite(nominal,detector_image,detector_image-nominal,discrepancy,flags,registered)


@dataclass(frozen=True)
class Lobes:
    raw_peaks: np.ndarray
    widths: np.ndarray
    uncertainty: np.ndarray
    qualified: np.ndarray
    flags: np.ndarray
    report: dict


def _continuous_width(a,b,sample_index,starts,ends,level):
    left=sample_index
    right=sample_index
    for k in range(sample_index-1,starts-1,-1):
        if a[k]<level:
            break
        left=k
    for k in range(sample_index+1,ends):
        if a[k]<level:
            break
        right=k
    if left==starts or right==ends-1:
        return None
    # Include only actual bracketed half-height crossings. No width from an
    # unresolved zero-coverage tail is promoted to a measured angular width.
    a0=left-1
    b1=right+1
    x=(level-a[a0])/(a[left]-a[a0])
    y=(level-a[right])/(a[b1]-a[right])
    return (b[right]+y*(b[b1]-b[right]))-(b[a0]+x*(b[left]-b[a0]))


def sample_lobes(visit,state,options):
    view=visit.state(state)
    r=radiometry.profile(view,options)
    fields=view.value.shape
    mask=r.measured_columns
    base=r.mean
    threshold=float_value(options.get('lobe_minimum_real_change_in_sigma',3.2),'Measured lobe prominence over native uncertainty',.01,24.)
    radius=int_value(options.get('lobe_background_bracket_columns',4),'Native independent angular samples each side',2,20)
    maxwidth=float_value(options.get('maximum_reportable_original_lobe_deg',28.),'Maximum actually continuous observed lobe width',.1,140.)
    codes=np.zeros(len(mask),dtype=np.int16)
    observed=np.zeros(len(mask))
    linewidth=np.zeros(len(mask))
    rows=[]
    for x in range(radius,len(mask)-radius):
        if not mask[x-radius:x+radius+1].all() or not base[x]>max(base[x-1],base[x+1]):
            continue
        lo=float(max(base[x-radius],base[x+radius]))
        prominence=float(base[x]-lo)
        if prominence<=threshold*r.uncertainty[x]:
            continue
        actual_width=_continuous_width(base,r.theta_deg,x,x-radius,x+radius+1,lo+.5*prominence)
        observed[x]=prominence
        valid=actual_width is not None and actual_width<=maxwidth
        if valid:
            linewidth[x]=actual_width
        codes[x]=2 if valid else 1
        rows.append({'original_native_angle_col':x,'physically_observed_theta_deg':float(r.theta_deg[x]),
                     'scatter_signal_prominence_per_sr':prominence,'original_profile_angle_sd':float(view.geometry.theta_sd[x]),
                     'original_physical_lobe_width_deg':float(actual_width) if valid else None,'same_surface_actual_left_right_span':radius})
    flags=np.where(mask,0,int(Reason.PARTNER_MISSING)).astype(np.uint16)
    supported_width=np.broadcast_to(np.where(codes==2,0,int(Reason.UNRESOLVED_GEOMETRY)),fields)
    info={'actual_angular_lobes_original_receipt':rows,'resolved_lobe_width_columns':int(np.count_nonzero(codes==2)),
          'requires_original_half_level_crossings_both_directions':True,'minimum_four_native_adjacent_samples_after_coverage':True}
    return Lobes(np.broadcast_to(observed,fields),np.broadcast_to(linewidth,fields),np.broadcast_to(r.uncertainty,fields),
                 np.broadcast_to(codes,fields),np.broadcast_to(flags,fields)|supported_width,info)
