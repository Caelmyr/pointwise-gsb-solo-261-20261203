"""Solid-angle phase basis estimates with explicit original support and physical units."""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import legvander, legval

from .layers import Reason
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class PhaseBasis:
    field: np.ndarray
    residual: np.ndarray
    uncertainty: np.ndarray
    leverage: np.ndarray
    flags: np.ndarray
    result: dict


def sample_geometry(view, options):
    minimum = int_value(options.get('phase_basis_linear_polarization_frames', 1),
                        'Required measured states per polarization', 1, 100)
    same = [state for state in view.visit.capture.states
            if abs(state.wavelength_um - view.state.wavelength_um) < .00001
            and abs(state.path_mm - view.state.path_mm) < .0001 and not state.independent]
    by_polarization = {pol: [view.visit.state(state) for state in same if state.polarization == pol]
                       for pol in ('s', 'p')}
    if any(len(series) < minimum for series in by_polarization.values()):
        raise InputError('A physical unpolarized phase function requires separate p and s original records.')
    return by_polarization


def aggregate(fields):
    values = np.stack([row.value for row in fields])
    variants = np.stack([row.variance for row in fields])
    supports = np.stack([row.valid for row in fields])
    weights = np.where(supports, 1. / variants, 0.)
    total = weights.sum(axis=0)
    mean = np.divide(np.sum(weights * values, axis=0), total,
                     out=np.zeros(total.shape), where=total > 0.)
    variance = np.divide(1., total, out=np.zeros(total.shape), where=total > 0.)
    return mean, variance, total > 0.


def matched_phase(view, options):
    by_polarization = sample_geometry(view, options)
    s, sd_s, keep_s = aggregate(by_polarization['s'])
    p, sd_p, keep_p = aggregate(by_polarization['p'])
    geometry = view.visit.geometry
    supported = keep_s & keep_p & (geometry.steradians > 0.)
    mean = (s + p) * .5
    variance = (sd_s + sd_p) * .25
    readout = {pol: [field.state.name for field in series] for pol, series in by_polarization.items()}
    return mean, variance, supported, readout


def native_normal_matrix(design, weight, values, maximum_condition):
    matrix = design * weight[:, None]
    result, singular, right = np.linalg.svd(matrix, full_matrices=False)
    minimum = singular[0] / maximum_condition
    valid = singular > minimum
    if np.count_nonzero(valid) < design.shape[1]:
        raise InputError('The actual scattering angle support cannot constrain the selected phase basis.')
    rotated = result.T @ (values * weight)
    coefficients = (right.T / singular) @ rotated
    white_residual = (values - design @ coefficients) * weight
    noise_factor = max(1., float(np.sum(np.square(white_residual))) / max(len(values)-len(coefficients), 1))
    inverse = (right.T / singular) @ (right / singular[:, None]) * noise_factor
    return coefficients, inverse, float(singular[0] / singular[-1]), noise_factor


def projected_moment(coefficients, covariance, order, max_condition):
    normal = coefficients[0]
    index = order
    if normal <= 0. or covariance[0, 0] > normal ** 2:
        return {'order':order, 'conditional_moment':None, 'conditional_moment_sd':None,
                'physically_denominator_supported':False}
    factor = float(2 * order + 1)
    magnitude = coefficients[index] / (factor * normal)
    gradient = np.zeros(len(coefficients))
    gradient[0] = -magnitude / normal
    gradient[index] += 1. / (factor * normal)
    deviation = np.sqrt(max(float(gradient @ covariance @ gradient), 0.))
    return {'order':order, 'conditional_moment':float(magnitude), 'conditional_moment_sd':float(deviation),
            'physically_denominator_supported':True, 'rank_limit':max_condition}


def fit(view):
    options = view.options
    order = int_value(options.get('phase_basis_order', 9), 'Physical Legendre phase order', 2, 24)
    limit = float_value(options.get('phase_basis_maximum_condition', 1.e5),
                        'Acceptable measured angular-basis condition', 1., 1.e9)
    noise_floor = float_value(options.get('phase_basis_power_floor', .00008),
                              'Minimum physical absolute scattering error', 1.e-8, .1)
    geometry = view.visit.geometry
    measured, variance, supported, inputs = matched_phase(view, options)
    if int(supported.sum()) < (order + 1) * 4:
        raise InputError('Fewer than four original angular cells per fitted basis coefficient are supported.')
    theta = np.broadcast_to(geometry.center_deg, measured.shape)
    angular = np.cos(np.deg2rad(theta))
    points = legvander(angular[supported], order)
    uncertainty = np.sqrt(variance + noise_floor ** 2)
    solid = geometry.steradians
    normalized_solid = solid[supported] / np.median(solid[supported])
    weight = np.sqrt(normalized_solid) / uncertainty[supported]
    coefficients, covariance, conditioning, lack_of_fit = native_normal_matrix(points, weight, measured[supported], limit)
    full_design = legvander(angular, order)
    fitted = legval(angular, coefficients)
    model_variance = np.einsum('...i,ij,...j->...', full_design, covariance, full_design, optimize=True)
    native_leverage = np.sqrt(np.maximum(model_variance, 0.)) / uncertainty
    remaining = measured - fitted
    flags = np.where(supported, 0, int(Reason.PARTNER_MISSING))
    negative = fitted < 0.
    conditional_total = float(coefficients[0] * 4. * np.pi)
    result = {'legendre_order':order, 'recorded_polarization_for_equal_weights':inputs,
              'conditional_full_sphere_coefficient':conditional_total,
              'conditional_full_sphere_sigma':float(np.sqrt(covariance[0,0]) * 4. * np.pi),
              'backed_original_solid_angle_sr':float(solid[supported].sum()),
              'unobserved_mode_has_unsupported_negative_cells':int((negative & ~supported).sum()),
              'actual_samples_with_physically_negative_fit':int((negative & supported).sum()),
              'conditional_moments':[projected_moment(coefficients, covariance, i, limit) for i in range(1, order+1)],
              'conditional_coefficients_per_sr':coefficients.tolist(),
              'condition_number_with_native_cell_weights':conditioning,
              'original_white_residual_scale':lack_of_fit,
              'native_data_are_used_at_observed_solid_angles_only':True}
    return PhaseBasis(fitted, remaining, np.sqrt(np.maximum(model_variance, 0.)), native_leverage, flags, result)


@dataclass(frozen=True)
class PolarOrder:
    contrast: np.ndarray
    significant: np.ndarray
    width: np.ndarray
    variation: np.ndarray
    flags: np.ndarray
    result: dict


def contrast_from_unpolarized(view):
    groups = sample_geometry(view, view.options)
    s, var_s, valid_s = aggregate(groups['s'])
    p, var_p, valid_p = aggregate(groups['p'])
    sum_power = s + p
    keep = (valid_s & valid_p) & (sum_power > 3. * np.sqrt(var_s + var_p))
    ratio = np.divide(s-p, sum_power, out=np.zeros(sum_power.shape), where=keep)
    variation = np.divide(4. * (p ** 2 * var_s + s ** 2 * var_p), sum_power ** 4,
                          out=np.ones(sum_power.shape), where=keep)
    return ratio, variation, keep


def sign_runs(angle, signal, error, supported, sigma):
    code = np.sign(signal) * (np.abs(signal) > sigma * error)
    delimiter = (code[1:] != code[:-1]) | ~supported[:-1] | ~supported[1:]
    edges = np.r_[0, np.flatnonzero(delimiter)+1, len(signal)]
    spans = []
    amplitude = np.zeros(signal.shape)
    for begin, end in zip(edges[:-1], edges[1:]):
        if not supported[begin] or code[begin] == 0:
            continue
        left, right = float(angle[begin]), float(angle[end-1])
        spans.append({'first_physical_angle_deg':left, 'last_physical_angle_deg':right,
                      'qualified_pixel_columns':int(end-begin), 'sign':int(code[begin]),
                      'mean_observed_contrast':float(signal[begin:end].mean()),
                      'contains_physical_zero_crossing_evidence':False})
        amplitude[begin:end] = right-left
    return code, amplitude, spans


def polarization_runs(view):
    ratio, variance, supported = contrast_from_unpolarized(view)
    minimum = int_value(view.options.get('polar_order_minimum_azimuth_rows', 15),
                        'Observed same-azimuth rows for polarization order', 1, ratio.shape[0])
    threshold = float_value(view.options.get('polar_order_required_sd', 2.),
                            'Independent optical significance for a polarization order', 1., 10.)
    weights = np.divide(1., variance, out=np.zeros(variance.shape), where=supported & (variance > 0.))
    combined = weights.sum(axis=0)
    available = supported.sum(axis=0) >= minimum
    mean = np.divide(np.sum(ratio * weights, axis=0), combined,
                     out=np.zeros(combined.shape), where=combined > 0.)
    error = np.sqrt(np.divide(1., combined, out=np.ones(combined.shape), where=combined > 0.))
    code, span, detail = sign_runs(view.visit.geometry.center_deg, mean, error, available, threshold)
    flag = np.where(available, 0, int(Reason.PARTNER_MISSING))
    plane = lambda array: np.broadcast_to(array, ratio.shape)
    return PolarOrder(plane(mean), plane(code), plane(span), plane(error), plane(flag),
                      {'sign_receipts':detail, 'actual_polarization_orders':len(detail),
                       'minimum_actual_azimuth_rows':minimum, 'sign_measured_sigma_threshold':threshold,
                       'actual_original_joint_eligibility_columns':int(available.sum()),
                       'outside_a_supported_run_no_zero_crossing_is_asserted':True})
