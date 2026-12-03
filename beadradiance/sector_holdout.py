"""Block out physical angle sectors, and independently test optical parameter transfer."""
from dataclasses import dataclass, replace

import numpy as np

from . import inversion
from .layers import Reason
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class SectorResult:
    fitted: np.ndarray
    explained: np.ndarray
    scale: np.ndarray
    reserve: np.ndarray
    flags: np.ndarray
    report: dict


@dataclass(frozen=True)
class Sweep:
    diameters: np.ndarray
    indices: np.ndarray
    candidates: tuple
    train: np.ndarray
    hold: np.ndarray


def physical_subsets(rows, low, high, minimum):
    retained, obscured = [], []
    for row in rows:
        window = (row.profile.theta_deg >= low) & (row.profile.theta_deg < high)
        part = row.score & window
        outer = row.score & ~window
        if int(outer.sum()) >= minimum:
            retained.append(replace(row, score=outer))
        if int(part.sum()) >= minimum:
            obscured.append(replace(row, score=part))
    return retained, obscured


def grid(visit, rows, held, options):
    d0,d1 = inversion.interval(options, 'diameter_search_um', (7.,22.),
                              'Physical grid size for angular holdout', .05, 75.)
    n0,n1 = inversion.interval(options, 'index_search', (1.49,1.67),
                              'Physical index grid for angular holdout', 1.001,4.8)
    length = int_value(options.get('sector_test_diameter_steps', 21), 'Holdout bead diameter steps', 9, 51)
    breadth = int_value(options.get('sector_test_index_steps', 11), 'Holdout bead index steps', 5, 31)
    diameters = np.linspace(d0, d1, length)
    indices = np.linspace(n0, n1, breadth)
    candidates = tuple((float(d), float(n)) for d in diameters for n in indices)
    return Sweep(diameters, indices, candidates,
                 np.stack([inversion.signature(visit, rows, *pair) for pair in candidates]),
                 np.stack([inversion.signature(visit, held, *pair) for pair in candidates]) if held else None)


def scored(base, values, weights, selected, density=None):
    phi = base[:, selected]
    level = values[selected]
    weight = weights[selected]
    active = np.maximum(1., np.count_nonzero(selected))
    if density is None:
        top = phi @ (weight * level)
        bot = np.square(phi) @ weight
        density = np.maximum(np.divide(top, bot, out=np.zeros_like(top), where=bot > 0.), 0.)
    error = np.square(phi * density[:, None] - level) @ weight / active
    return error, density


def actual_score_for_state(state, forecast, density, chosen):
    match = state.score
    measured = state.profile.mean
    delta = np.abs(forecast * density - measured)
    mask = (match & chosen)
    if not mask.any():
        return None
    return float(np.median(delta[mask]))


def held_rows(references, sweep, candidates, density, options):
    if sweep.hold is None:
        return []
    rows = []
    offset = 0
    for row in references:
        count = int(row.score.sum())
        data, weight = inversion._input_shape([row], options)
        patterns = sweep.hold[candidates, offset:offset+count]
        residual = patterns * density[:, None] - data
        score = np.square(residual) @ weight / count
        rows.append({'physically_independent_header':row.state.public(),
                     'actual_retained_angle_columns':count,
                     'conditional_first_training_chi_square':float(score[0]),
                     'conditional_complete_training_chi_square':float(score[1]),
                     'absolute_original_residual_median_for_each':np.median(np.abs(residual),axis=1).tolist()})
        offset += count
    return rows


def analyse(view):
    options = view.options
    rows, held, path = inversion.series(view.visit, options)
    low, high = inversion.interval(options, 'sector_held_angle_limits_deg', (13.,49.),
                                    'Angular region to hold outside the conditional fit', 0.,180.)
    minimum = int_value(options.get('sector_holdout_angle_tracks', 10),
                        'Minimum witnessed angle cells on both sides of holdout', 4, 75)
    retained, obscured = physical_subsets(rows, low, high, minimum)
    if not retained or not obscured:
        raise InputError('There is inadequate original angle support inside and outside the selected holdout sector.')
    sweep = grid(view.visit, rows, held, options)
    training_data, training_weight = inversion._input_shape(rows, options)
    original_columns = [row.profile.theta_deg[row.score] for row in rows]
    support = np.concatenate(original_columns)
    selection = (support < low) | (support >= high)
    scores, coefficient = scored(sweep.train, training_data, training_weight, selection)
    total_scores, total_coefficient = scored(sweep.train, training_data, training_weight, np.ones_like(selection))
    first, second = int(np.argmin(scores)), int(np.argmin(total_scores))
    gate = float_value(options.get('sector_holdout_score_reserve', .20),
                       'Allowed loss over the best training chi square', .001, 20.)
    protected = scores <= scores[first] + gate
    detached, _ = scored(sweep.train, training_data, training_weight, ~selection, coefficient)
    independent = held_rows(held, sweep, [first, second], np.array([coefficient[first], total_coefficient[second]]), options)
    theta = view.visit.geometry.center_deg
    use = (theta >= low) & (theta < high)
    environment = view.capture.optics.medium_index
    fit_type = view.state.polarization
    sphere = inversion.mie.model
    first_optics = sphere(sweep.candidates[first][0], view.state.wavelength_um, sweep.candidates[first][1], environment, theta)
    second_optics = sphere(sweep.candidates[second][0], view.state.wavelength_um, sweep.candidates[second][1], environment, theta)
    factor = view.state.path_mm / path
    estimated = first_optics.branch(fit_type) * coefficient[first] * factor
    global_fit = second_optics.branch(fit_type) * total_coefficient[second] * factor
    predictions = []
    for point, density in zip(np.asarray(sweep.candidates)[protected], coefficient[protected]):
        signature = sphere(float(point[0]), view.state.wavelength_um, float(point[1]), environment, theta)
        predictions.append(signature.branch(fit_type) * density * factor)
    span = np.ptp(predictions, axis=0)
    image = view.image
    observed = np.broadcast_to(estimated,image.value.shape)
    accepted = (image.flags == 0) & np.broadcast_to(use, image.value.shape)
    flagged = image.flags | np.broadcast_to(np.where(use, 0, int(Reason.OUTSIDE_REGION)), image.value.shape)
    actual_residual = observed - image.value
    return SectorResult(observed, actual_residual,
                        np.broadcast_to(estimated-global_fit, image.value.shape),
                        np.broadcast_to(span, image.value.shape),flagged,
                        {'physical_training_angle_holdout_deg':[low, high],
                         'actual_omitted_native_state_angle_counts':{row.state.name:int(row.score.sum()) for row in obscured},
                         'physically_distinct_training_diameter_and_index':list(sweep.candidates[first]),
                         'complete_training_diameter_and_index':list(sweep.candidates[second]),
                         'qualified_comparable_training_candidates':int(protected.sum()),
                         'allowed_original_training_reserve':gate,
                         'fit_median_native_sector_absolute_error':float(np.median(np.abs(actual_residual[accepted]))) if accepted.any() else None,
                         'candidate_native_angular_reserve_median':float(np.median(span[use])) if use.any() else None,
                         'independent_actual_sector_error_chi_square':float(detached[first]),
                         'independent_actual_wavelength_checks':independent,
                         'models_in_transfer_are_conditional_to_original_scattering_angle_support':True})
