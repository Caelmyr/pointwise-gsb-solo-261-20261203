"""Read physical scattering angles and solid angle from independent original marks."""
from dataclasses import dataclass

import numpy as np

from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class Geometry:
    center_deg: np.ndarray
    limits_deg: np.ndarray
    theta_sd: np.ndarray
    azimuth_deg: np.ndarray
    steradians: np.ndarray
    coverage: np.ndarray
    math: dict

    def point(self,column,row):
        keep=self.coverage[column]
        return {'column':column,'row':row,'physical_theta_deg':float(self.center_deg[column]) if keep else None,
               'angle_standard_sd_deg':float(self.theta_sd[column]) if keep else None,
               'physical_azimuth_deg':float(self.azimuth_deg[row]),'actual_native_solid_angle_sr':float(self.steradians[row,column]) if keep else None,
               'independently_calibrated_original_coordinates':bool(keep)}


def _weight_fit(mark,order,width):
    positions=np.array([row.column for row in mark])
    velocities=np.array([row.angle_deg for row in mark])
    sigma=np.array([row.angular_sd_deg for row in mark])
    normalized=2.*positions/max(width-1,1)-1.
    structure=np.polynomial.polynomial.polyvander(normalized,order)
    planned=structure/sigma[:,None]
    recovered,_,rank,_=np.linalg.lstsq(planned,velocities/sigma,rcond=None)
    if rank<order+1:
        raise InputError('The training marks cannot support that physical angle-map degree.')
    residue=(velocities-structure@recovered)/sigma
    typical=float(np.sum(residue**2)/max(len(mark)-order-1,1))
    cov=np.linalg.inv(planned.T@planned)*max(typical,1.)
    return recovered,cov,typical


def read(capture,options):
    height,width=capture.shape
    training=[row for row in capture.marks if not row.held]
    held=[row for row in capture.marks if row.held]
    if len(training)<3 or not held:
        raise InputError('Original scattering geometry needs three training angle marks and a distinct held mark.')
    order=int_value(options.get('angle_mapping_polynomial_degree',2),'Angular instrument degree',1,min(4,len(training)-1))
    coef,cov,residual=_weight_fit(training,order,width)
    def evaluate(axis):
        matrix=np.polynomial.polynomial.polyvander(2.*np.asarray(axis)/(width-1)-1.,order)
        var=np.einsum('...i,ij,...j->...',matrix,cov,matrix,optimize=True)
        return matrix@coef,np.sqrt(np.maximum(var,0.))
    x=np.arange(width)
    center,sd=evaluate(x)
    edge,_=evaluate(np.arange(width+1)-.5)
    if np.any(np.diff(edge)<=0):
        raise InputError('The measured scattering angle changes direction on the declared detector.')
    allowed=float_value(options.get('maximum_held_angle_difference_deg',.23),'Maximum independently held angle discrepancy',.0001,10.)
    outward=float_value(options.get('native_angle_bridge_px',.75),'Maximum permissible boundary extrapolation',0.,12.)
    limit=np.array([min(row.column for row in training)-outward,max(row.column for row in training)+outward])
    inside=(x>=limit[0])&(x<=limit[1])
    optics=capture.optics
    edge=np.clip(edge,optics.angular_start_deg,optics.angular_end_deg)
    inside &= (center>=optics.angular_start_deg)&(center<=optics.angular_end_deg)&(np.diff(edge)>1e-12)
    measured,expected=evaluate(np.array([row.column for row in held]))
    witness=[]
    for i,row in enumerate(held):
        difference=float(measured[i]-row.angle_deg)
        witness.append(row.public()|{'physically_predicted_deg':float(measured[i]),'signed_original_error_deg':difference,
            'conditional_predicted_sd':float(expected[i]),'independent_original_angle_agrees':abs(difference)<=allowed})
    spans=np.deg2rad(optics.azimuth_span_deg/height)
    solid=(np.cos(np.deg2rad(edge[:-1]))-np.cos(np.deg2rad(edge[1:])))*spans
    sectors=optics.azimuth_zero_deg+(np.arange(height)+.5)*optics.azimuth_span_deg/height
    qualified=all(row['independent_original_angle_agrees'] for row in witness)
    if not qualified:
        inside=np.zeros(width,dtype=bool)
    data={'training_angle_sources':[row.public() for row in training],'held_independent_angle_originals':witness,'maximum_independent_error_deg':allowed,
         'number_of_supported_angle_columns':int(inside.sum()),'fit_training_reduced_chi_square':residual,
         'fitted_physical_angle_degree':order,'fit_original_polynomial_coefficients':coef.tolist(),
         'fit_parameter_covariance':cov.tolist(),'incidence_scattering_angles_do_not_use_camera_rgb_values':True,
         'full_solid_angle_written':'Per recorded camera cell, dφ(cos θ_left−cos θ_right).'}
    return Geometry(center,edge,sd,sectors,np.broadcast_to(solid,(height,width)),inside,data)
