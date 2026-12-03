"""Additional scientific measurements on actual source field support."""
import numpy as np

from . import (angular_budget, azimuth, calibration_route, density_support, exposure, identifiability, index_dispersion,
               material, polydisperse, pupil_analysis, resolution, sector_model, spectral, transport)
from . import angle_reliability, detector_evidence, phase_basis, pupil_precision, repeated_noise, sector_holdout
from .layers import Reason
from .operations import Operation, layer, median, metric, pupil_layers


def _plane(v,column):
    return np.broadcast_to(column,v.capture.shape)


def direction(v):
    found=azimuth.measure(v.visit,v.state,v.options)
    mark=np.where(found.valid,0,int(Reason.CALIBRATION_LIMIT))|found.angle_flags
    flags=_plane(v,found.angle_flags)|v.image.flags
    return [layer('true-azimuth-harmonic-magnitude','Same-site calibrated azimuth modulation','fraction',_plane(v,found.magnitude),flags),
            layer('oriented-bead-azimuth-direction','Signed axis of original azimuth modulation','°',_plane(v,found.signed_axis_deg),_plane(v,mark)|v.image.flags,'phase',(-90.,90.)),
            layer('azimuth-fit-native-residual','Angular modal residual','sr⁻¹',_plane(v,found.residual),flags),
            layer('original-azimuth-optical-sectors','Actual native covered azimuth sectors','count',_plane(v,found.coverage))],found.metric|{
                'primary_metric':metric('Independently anisotropic angular columns',found.metric['independent_anisotropic_columns'],'cols')}


def directions_return(v):
    delta,keep,moved,a,b,ids,detail=azimuth.return_rotation(v.visit,v.state,v.alternate,v.options)
    gate=_plane(v,np.where(keep,0,int(Reason.PARTNER_MISSING)))
    return [layer('independent-change-of-azimuth-axis','Independently changed signed material angle','°',_plane(v,delta),gate,'phase',(-90.,90.)),
            layer('initial-true-azimuth','Initial backed original axis','°',_plane(v,a.signed_axis_deg),gate,'phase',(-90.,90.)),
            layer('observed-azimuth-after-return','Physically paired independent azimuth','°',_plane(v,b.signed_axis_deg[ids]),gate,'phase',(-90.,90.)),
            layer('changed-native-original-axis-map','Changed actual optical orientations','class',_plane(v,np.where(keep,1+moved,0)),palette='zones',limits=(0.,3.))],detail|{
                 'primary_metric':metric('Changed independent orientation columns',detail['actual_changed_orientation_columns'],'cols')}


def harmonic_residue(v):
    foreground,residue,contrast,flags,info=azimuth.mask_decomposition(v.visit,v.state,v.options)
    return [layer('physically-supported-azimuth-harmonic','Direction-dependent original component','sr⁻¹',foreground,flags,'diverging'),
            layer('optical-azimuthal-model-residual','Actual angular power beyond conditioned harmonic','sr⁻¹',residue,flags,'diverging'),
            layer('native-anisotropy-contrast','Optical contrast supported by actual angular image','fraction',contrast,flags)],info|{
                'primary_metric':metric('Original azimuth model median residual',median(residue,flags),'sr⁻¹')}


def integrated(v):
    r=angular_budget.integrated(v.visit,v.state,v.options)
    return [layer('integrated-physical-angular-cell','Observed contribution in actual solid angle','coefficient',r.observed,r.flags),
            layer('native-solid-angle-uncertainty','Unshared physical angular integration uncertainty','coefficient',r.uncertainty,r.flags),
            layer('native-angular-integration-support','Explicit measured and missing angular cells','class',r.codes,palette='zones',limits=(0.,3.))],r.report|{
                'primary_metric':metric('Observed solid-angle coverage',r.report['available_physical_angle_share'],'fraction')}


def missing_power(v):
    r,data,flags,info=angular_budget.projected_missing(v.visit,v.state,v.options)
    return [layer('native-angular-model-at-missing-sites','Conditional predicted angular energy in original gaps','coefficient',data,flags,'magnitude'),
            layer('actual-supported-angle-baseline','Physically observed contribution to total','coefficient',r.observed,r.flags),
            layer('missing-model-support','Original angular observation authority','class',r.codes,palette='zones',limits=(0.,3.))],info|{
                'primary_metric':metric('Conditional scatter estimate in original gaps',info['model_hypothesis_unobserved_inside_detector_zone'],'coefficient')}


def true_complement(v):
    r,info=angular_budget.complement(v.visit,v.state,v.options)
    return [layer('directly-integrated-known-scatter','Original scatter contributors to supported bound','coefficient',r.observed,r.flags),
            layer('actual-integral-support-mask','Native original evidence and unobserved angles','class',r.codes,palette='zones',limits=(0.,3.))],info|{
                'primary_metric':metric('Upper compatible unobserved scattering coefficient',info['conditionally_unobserved_scattering_maximum'],'OD equivalent')}


def length(v):
    r=transport.check_path(v.visit,v.state,v.alternate,v.options)
    return [layer('deviation-from-path-linear-scatter','Difference at two independently observed cell lengths','sr⁻¹ mm⁻¹',r.residual,r.flags,'diverging'),
            layer('initial-scatter-per-actual-path','First actual normalized path','sr⁻¹ mm⁻¹',r.linear_forecast,r.flags),
            layer('returned-scatter-per-actual-path','Independent normalized path','sr⁻¹ mm⁻¹',r.observed_per_section,r.flags),
            layer('original-path-linearity-evidence','Measured native path linearity support','class',np.where(r.flags==0,1+r.nonlinear,0),palette='zones',limits=(0.,3.))],r.report|{
                'primary_metric':metric('Actual path-linear shape violations',r.report['native_angular_violation_count'],'px')}


def broaden(v):
    origin,wide,remaining,info=transport.physical_broadening(v.visit,v.state,v.alternate,v.options)
    return [layer('independently-broadened-terms','Conditional measured diffuser over path-linear prediction','sr⁻¹ mm⁻¹',_plane(v,wide),origin.flags,'diverging'),
            layer('path-volume-residual-after-fit','Independently measured residual after contribution fit','sr⁻¹ mm⁻¹',remaining,origin.flags,'diverging'),
            layer('per-path-original-difference','Actual original difference from longer path','sr⁻¹ mm⁻¹',origin.residual,origin.flags)],info|{
                'primary_metric':metric('Conditionally fitted diffuse angular fraction',info['fitted_diffuse_angular_fraction'],'fraction')}


def absolute_assay(v):
    r,info=transport.absolute_single_assay(v.visit,v.state,v.options)
    return [layer('actually-observed-single-scatter','Native angular coefficient used in closure','coefficient',r.observed,r.flags),
            layer('actual-ballistic-assay-angle-support','Observed angular scope for path closure','class',r.codes,palette='zones',limits=(0.,3.))],info|{
                'primary_metric':metric('Independent optical depth minus candidate population',info['spherical_fit_versus_actual_ballistic_optical_depth'],'OD')}


def leverage(v):
    r=identifiability.leverage(v.visit,v.state,v.options)
    return [layer('physical-local-diameter-sensitivity','Signed diameter sensitivity in conditional camera noise','σ/µm',r.diameter_sensitivity,r.flags,'diverging'),
            layer('physical-local-index-sensitivity','Signed local index sensitivity in detector noise','σ/RI',r.index_sensitivity,r.flags,'diverging'),
            layer('physical-local-density-sensitivity','Relative amplitude sensitivity in raw camera noise','σ',r.relative_density_sensitivity,r.flags)],r.report|{
                'primary_metric':metric('Local measured three-parameter condition',r.report['local_measured_three_parameter_condition'],'condition')}


def compare_fit(v):
    r=identifiability.compare_hypotheses(v.visit,v.state,v.options)
    return [layer('actual-angle-bead-model-one','First physical sphere and fitted line population','sr⁻¹',r.reference,r.flags),
            layer('actual-angle-bead-model-two','Second physical sphere and fitted line population','sr⁻¹',r.alternate,r.flags),
            layer('independent-hypothesis-residual-gap','Measured optical residual favoring each physical candidate','sr⁻¹',r.residual_delta,r.flags,'diverging')],r.outcome|{
                 'primary_metric':metric('Both training and held-supported bead hypotheses',r.outcome['physically_admissible_material_hypotheses'],'count')}


def optical_population_bounds(v):
    r=density_support.fit_bounds(v.visit,v.state,v.options)
    width=r.upper-r.lower
    return [layer('physical-population-radiance-low','Lower bound on class-compatible detector scattering','sr⁻¹',r.lower,r.flags),
            layer('physical-population-radiance-high','Upper bound on class-compatible detector scattering','sr⁻¹',r.upper,r.flags),
            layer('native-compatible-population-width','Width of conservative scattering envelope','sr⁻¹',width,r.flags)],r.receipt|{
                'primary_metric':metric('Conservative native population envelope median',median(width,r.flags),'sr⁻¹')}


def dilute(v):
    a,b,doc=density_support.dilution(v.visit,v.state,v.alternate,v.options)
    if a.value.shape!=b.value.shape:
        # This UI reports the first angular population image and retains the
        # actual independently inferred population in the numeric receipt.
        blanks=np.full(a.value.shape,int(Reason.PARTNER_MISSING),dtype=np.uint16)
        paired=np.zeros(a.value.shape)
    else:
        blanks=a.flags|b.flags
        paired=b.value
    return [layer('native-initial-dilution-image','First recorded image entering the true dilution fit','sr⁻¹',a.value,a.flags),
            layer('native-independent-dilution-image','Independent returned population camera image','sr⁻¹',paired,blanks)],doc|{
                'primary_metric':metric('Independently reproduced physical dilution classes',doc['physically_reproduced_size_classes'],'classes')}


def pupil_sources(v):
    d=pupil_analysis.evidence(v.visit,v.options)
    return [layer('original-holder-blocked-glow','Actually measured mount-caused stray power','fraction',d.stray,d.flags,'magnitude'),
            layer('separate-bead-scatter-path','Actually separately observed sample scattering','fraction',d.scattered,d.flags),
            layer('unexplained-pupil-composition','Original received minus separately observed contributions','fraction',d.unexplained,d.flags,'diverging'),
            layer('pupil-residual-shot-scale','Independent-branch radiometry uncertainty','fraction',d.certitude,d.flags)],d.report|{
                'primary_metric':metric('Unexplained power after original measured source split',d.report['unexplained_original_power_after_all_independent_witnesses'],'fraction')}


def beam_width(v):
    d=pupil_analysis.near_beam(v.visit,v.options)
    return [layer('absolute-empty-pupil-power','Native observed radial blank annulus integrals','fraction',d.angular_observed,d.flags),
            layer('probable-independent-beam-profile','Fitted measured native blank profile','fraction',d.angular_model,d.flags),
            layer('observed-cumulative-empty-pupil','Cumulative actually read beam power','fraction',d.cumulative,d.flags),
            layer('corresponding-physical-beam-prediction','Cumulative conditioned beam forecast','fraction',d.pulse_model,d.flags)],d.report|{
                'primary_metric':metric('Conditional empty-beam width',d.report['conditional_gaussian_angular_sigma_deg'],'°')}


def pupil_return(v):
    a,b,delta,flags,info=pupil_analysis.incoming_return(v.visit,v.alternate,v.options)
    return [layer('independent-changed-pupil-glare','Change in real pupil source excess','fraction',delta,flags,'diverging'),
            layer('separately-measured-returned-pupil','Native power on the new receiving camera','fraction',b.received,flags),
            layer('actual-native-pupil-first-glow','Initial physically apparent excess','fraction',a.glare,flags)],info|{
                'primary_metric':metric('Independent nonballistic pupil change',info['absolute_same_mount_pupil_change'],'fraction')}


def absorption(v):
    r=material.model_extinction(v.visit,v.state,v.options)
    return [layer('calibrated-absorbing-sphere-model','Measured extinction-constrained sphere model','sr⁻¹',r.model,r.flags),
            layer('original-absorbing-particle-scatter','Corrected actual angular intensity','sr⁻¹',r.observed,r.flags),
            layer('native-absorbing-model-discrepancy','Angular residual at confirmed extinction','sr⁻¹',r.residual,r.flags,'diverging')],r.document|{
                'primary_metric':metric('Conditional particle imaginary index',r.document['conditional_particle_imaginary_index'],'k')}


def optical_theorem(v):
    r=material.conservative_cross_section(v.visit,v.state,v.options)
    return [layer('actual-angle-cross-section-part','Original supported optical-depth contribution','coefficient',r.native_band,r.flags),
            layer('model-equivalent-detected-part','Conditioned model contribution to same native angle','coefficient',r.modeled_power,r.flags),
            layer('conditional-cross-section-deviation','Actual scatter minus reference-based optical calculation','coefficient',r.discrepancy,r.flags,'diverging')],r.results|{
                'primary_metric':metric('Single-sphere analytical scattering cross section',r.results['analytical_mie_scattering_cross_section_um2'],'µm²')}


def wavelengths(v):
    r=spectral.spectrum(v.visit,v.state,v.options)
    return [layer('independent-measured-wavelength-ratio','Path-normalized actual two-wave scattering ratio','ratio',r.ratio,r.flags),
            layer('actual-spectral-scattering-exponent','Paired independent scattering exponent','exponent',r.scattering_index,r.flags,'diverging'),
            layer('two-wavelength-independent-precision','Propagated actual wavelength-pair noise','exponent',r.uncertainty,r.flags)],r.report|{
                'primary_metric':metric('Native median scattering wavelength exponent',median(r.scattering_index,r.flags),'exponent')}


def moments(v):
    r=spectral.angular_moments(v.visit,v.state,v.options)
    return [layer('observed-unpolarized-scatter-moment','Actually measured matched p/s angular energy','coefficient',r.measured_energy,r.validity),
            layer('first-angle-cosine-moment-witness','Native direction-cosine-weighted scattering contribution','coefficient',r.first_moment,r.validity,'diverging'),
            layer('per-site-measured-polarized-energy','Independent measured polarized portion','coefficient',r.polarized_energy,r.validity,'diverging')],r.report|{
                'primary_metric':metric('Physically observed partial scattering asymmetry',r.asymmetry,'g')}


def cumulative_model(v):
    d,f,info=spectral.model_cumulative(v.visit,v.state,v.options)
    return [layer('conditional-model-cumulative-phase','Whole-sphere model cumulative scattering at actual angles','fraction',d,f,'magnitude',(0.,1.))],info|{
                'primary_metric':metric('Conditional half-power scattering angle',info['physical_mie_scattering_side_half_angle_deg'],'°')}


def axis_transfer(v):
    r=calibration_route.compare(v.visit,v.alternate,v.options)
    return [layer('independent-true-angle-movement','Later original angle minus first on measured camera columns','°',r.actual_angle_delta,r.flags,'diverging'),
            layer('paired-angular-survey-uncertainty','Actually qualified angular reference uncertainty','°',r.expected_uncertainty,r.flags),
            layer('independent-angular-transfer-class','Physical survey transfer results','class',r.state,palette='zones',limits=(0.,4.))],r.detail|{
                'primary_metric':metric('Independently incompatible geometry columns',r.detail['physically_incompatible_angular_transfer_columns'],'cols')}


def empty_comparison(v):
    r=calibration_route.empty_power(v.visit,v.options)
    return [layer('blank-reflection-mean-rate','Actual separate empty-cell state mean','fraction',r.actual_open_span,r.flags),
            layer('empty-cell-state-wise-variation','Original between-state empty-cell rate variation','fraction',r.variation,r.flags),
            layer('empty-cell-drift-proof','Actually witnessed empty-cell drift class','class',r.drift,palette='zones',limits=(0.,3.))],r.evidence|{
                'primary_metric':metric('Changed original empty-cell power sites',r.evidence['physical_empty_original_radiance_drift_cells'],'px')}


def separate_sectors(v):
    d=sector_model.compare(v.visit,v.state,v.options)
    return [layer('original-sector-local-population-model','Conditional candidate class contribution by measured sector','sr⁻¹',d.physically_selected_part,d.flags),
            layer('native-sector-inferred-number-density','Conditional physical class equivalence per azimuth sector','µm⁻²',d.local_density,d.flags),
            layer('native-sector-original-mismatch','Observed independent angular residual per sector','sr⁻¹',d.local_model_mismatch,d.flags),
            layer('original-azimuth-sector-id','Actual registered azimuth fit sector','class',d.sector_id,palette='zones',limits=(0.,6.))],d.report|{
                'primary_metric':metric('Real calibrated angular sectors',d.report['native_regions_with_calibrated_angular_data'],'count')}


def detector_bin(v):
    r=resolution.finite(v.visit,v.state,v.options)
    delta=r.expected_resolution_loss
    return [layer('finite-angle-physical-optical-pixel','Physical finite-bin expected sphere intensity','sr⁻¹',r.pixel_model,r.flags),
            layer('center-only-conditional-angle-model','Point-sampled conditional sphere intensity','sr⁻¹',r.point_model,r.flags),
            layer('measured-angle-integration-difference','Finite-bin physical change versus centre sample','sr⁻¹',delta,r.flags,'diverging'),
            layer('finite-bin-observed-mismatch','Original angular measurement discrepancy','σ',r.sample_model_disagreement,r.flags)],r.report|{
                'primary_metric':metric('Median absolute finite-bin correction',median(abs(delta),r.flags),'sr⁻¹')}


def native_lobes(v):
    r=resolution.sample_lobes(v.visit,v.state,v.options)
    return [layer('measured-qualified-optical-lobe-width','Actual width of witnessed angular lobes','°',r.widths,r.flags),
            layer('allocated-original-lobe-prominence','Prominence of physically backed angular lobes','sr⁻¹',r.raw_peaks,r.flags),
            layer('native-calibrated-optical-lobe-class','Original lobe peak with both or missing widths','class',r.qualified,palette='zones',limits=(0.,3.))],r.report|{
                'primary_metric':metric('Physically resolved optical lobe columns',r.report['resolved_lobe_width_columns'],'cols')}


def continuous_population(v):
    z=polydisperse.fit_size_distribution(v.visit,v.state,v.options)
    return [layer('native-scatter-lognormal-prediction','Physically calibrated continuous distribution','sr⁻¹',z.best_distribution,z.flags),
            layer('same-original-mono-prediction','Same original simple single-size estimate','sr⁻¹',z.monodisperse_fit,z.flags),
            layer('original-scatter-minus-distribution','Signed native residual from physical size distribution','sr⁻¹',z.independent_difference,z.flags,'diverging')],z.report|{
                'primary_metric':metric('Conditional bead population logarithmic width',z.report['conditional_natural_log_of_relative_spread'],'spread')}


def multiple_exposure(v):
    r=exposure.overlap(v.visit,v.state,v.options)
    return [layer('independently-fused-scatter-exposures','Supported actual multi-exposure optical rate','sr⁻¹',r.rate,r.flags),
            layer('maximum-backed-native-optical-exposure','Highest independently usable exposure relative to shortest','×',r.exposure_ratio,r.flags),
            layer('joint-optical-exposure-disagreement','Independent native exposures inconsistent at same angle','class',r.original_conflict,palette='zones',limits=(0.,2.)),
            layer('relative-donor-exposure-row','Actually selected strongest source camera row','class',r.donor,palette='zones',limits=(0.,6.))],r.report|{
                'primary_metric':metric('Qualified independent fusion sites',r.report['absolute_weighted_native_rate_sites'],'px')}


def dispersion(v):
    r=index_dispersion.fit_dispersion(v.visit,v.state,v.options)
    return [layer('native-index-dispersive-prediction','Fitted dispersed sphere model at the actual wavelength','sr⁻¹',r.optics,r.flags),
            layer('independent-original-dispersive-angle','Actually read original angular scattering','sr⁻¹',r.calibrated,r.flags),
            layer('conditional-dispersive-model-change','Difference from the constant-index model','sr⁻¹',r.dispersion_shift,r.flags,'diverging')],r.document|{
                'primary_metric':metric('Conditional optical material dispersion coefficient',r.document['cauchy_coefficient_um2'],'µm²')}


def phase_components(v):
    r=phase_basis.fit(v)
    return [layer('physical-legendre-phase-field','Conditional phase coefficient at original angle','sr⁻¹',r.field,r.flags),
            layer('native-phase-fit-residual','Joint s/p original minus measured phase basis','sr⁻¹',r.residual,r.flags,'diverging'),
            layer('phase-basis-noise-uncertainty','Local phase basis uncertainty','sr⁻¹',r.uncertainty,r.flags),
            layer('phase-basis-geometric-leverage','Native angular model leverage','σ',r.leverage,r.flags)],r.result|{
                'primary_metric':metric('Conditioned phase basis physical angle coverage',r.result['backed_original_solid_angle_sr'],'sr')}


def polarization_orders(v):
    r=phase_basis.polarization_runs(v)
    return [layer('native-polarization-run-contrast','Original formed p/s differential scattering','fraction',r.contrast,r.flags,'diverging'),
            layer('optical-contrast-run-sign','Independent p/s preference sign','sign',r.significant,r.flags,'diverging',(-1.,1.)),
            layer('observed-polarization-sign-run-width','Run angular extent backed by repeat p/s','°',r.width,r.flags),
            layer('polarization-order-observed-sigma','Actual dual-polarization statistical error','fraction',r.variation,r.flags)],r.result|{
                'primary_metric':metric('Physically observed polarization orders',r.result['actual_polarization_orders'],'count')}


def angular_jackknife(v):
    r=sector_holdout.analyse(v)
    return [layer('angular-held-sector-forecast','Physical forecast outside the used angle witnesses','sr⁻¹',r.fitted,r.flags),
            layer('angular-held-original-error','Held original angular forecast error','sr⁻¹',r.explained,r.flags,'diverging'),
            layer('angular-held-fit-sensitivity','Effect of exposing the true held angles','sr⁻¹',r.scale,r.flags,'diverging'),
            layer('conditional-sector-candidate-width','Measured narrow-angle candidate uncertainty','sr⁻¹',r.reserve,r.flags)],r.report|{
                'primary_metric':metric('Median angular forecast error on unseen physical sector',r.report['fit_median_native_sector_absolute_error'],'sr⁻¹')}


def throughput_precision(v):
    r=pupil_precision.read(v.capture,v.options)
    return [layer('calibration-precision-original-blank','Actual blank intensity on the coaxial stop','fraction',r.baseline,r.flags),
            layer('calibration-precision-original-assembly','Actual accepted assembly camera cells','fraction',r.target,r.flags),
            layer('calibration-precision-pupil-excess','Native assembly-minus-direct per blank','fraction',r.difference,r.flags,'diverging'),
            layer('calibration-precision-original-noise','Original independent pupil code uncertainty','fraction',r.standard_error,r.flags),
            layer('native-measurement-confidence-state','Measured original confidence decision','class',r.threshold_support,r.flags,'zones',(0.,3.))],r.report|{
                'primary_metric':metric('Dark-aware actual pupil ratio uncertainty',r.report['independent_camera_conditional_ratio_sd'],'fraction')}


def pupil_repeatability(v):
    r=pupil_precision.compare(v.capture,v.alternate.capture,v.options)
    return [layer('returned-pupil-independent-excess','Independently measured returned excess','fraction',r.actual,r.flags,'diverging'),
            layer('initial-pupil-independent-excess','Initially witnessed pupil excess','fraction',r.reference,r.flags,'diverging'),
            layer('paired-pupil-difference-error','Difference in truly matched independently read cells','fraction',r.residual,r.flags,'diverging'),
            layer('paired-pupil-camera-statistical-error','Independent pupil change statistical error','fraction',r.sigma,r.flags)],r.report|{
                'primary_metric':metric('Change in actual independent excess rate',r.report['delta_in_instrument_contamination'],'fraction')}


def dark_transfer(v):
    r=detector_evidence.discover_dark_drift(v)
    return [layer('native-held-dark-drift','Actual held dark code minus prior','ADU',r.shift,r.flags,'diverging'),
            layer('native-held-dark-significance','Dark drift relative to independent prior uncertainty','σ',r.scatter,r.flags,'diverging'),
            layer('native-held-dark-code','Independently reserved dark observation','ADU',r.held_code,r.flags),
            layer('native-dark-training-support','Earlier supported dark frames','count',r.count,r.flags)],r.report|{
                'primary_metric':metric('Actual held dark deviation median',r.report['measured_median_dark_residue_adu'],'ADU')}


def support_atlas(v):
    r=detector_evidence.atlas(v)
    return [layer('native-supported-optical-states','Supported exposures at each native coordinate','states',r.valid),
            layer('native-floor-clipping-sequence','Original low-clipped camera frames','states',r.floor),
            layer('native-saturated-original-exposures','Original high-clipped detector frames','states',r.saturate),
            layer('native-weak-monitor-receipts','Incident monitor support deficit','states',r.deficit),
            layer('missing-native-branch-camera-evidence','Missing sample, blank or incident record','states',r.unsupported),
            layer('actual-native-angular-footprint-union','Original solid-angle coverage union','sr',r.solid)],r.report|{
                'primary_metric':metric('Actually occupied angular union',r.report['hull_physically_observable_in_any_state_sr'],'sr')}


def reference_light_drift(v):
    r=detector_evidence.light_drift(v)
    return [layer('independent-earlier-monitor-power','Earlier actually recorded incident power','ADU',r.start,r.flags),
            layer('independent-later-monitor-power','Later actually recorded incident power','ADU',r.returned,r.flags),
            layer('relative-incident-monitor-local-drift','Actual local variation from common dose change','fraction',r.relative,r.flags,'diverging'),
            layer('original-incident-light-residual','Actual monitor residual in detector codes','ADU',r.transfer_residual,r.flags,'diverging')],r.report|{
                'primary_metric':metric('Independent incident dose scale',r.report['conditional_dose_drift_ratio'],'ratio')}


def station_influence(v):
    r=angle_reliability.influence(v)
    return [layer('measured-station-angular-map','Original surveyed physical angular field','°',r.reference,r.flags),
            layer('angular-station-omission-departure','Largest effect of one original station exclusion','°',r.departure,r.flags),
            layer('angular-station-map-variability','Actual map spread from independent station support','°',r.spread,r.flags),
            layer('physical-solid-angle-change','Largest relative solid angle shift per original cell','fraction',r.actual_bin_width,r.flags)],r.report|{
                'primary_metric':metric('Stable measured scattering-angle calibration columns',r.report['qualified_native_stable_columns'],'cols')}


def shared_residuals(v):
    r=repeated_noise.measure(v)
    return [layer('original-native-structured-residual','Earlier original optical variation','sr⁻¹',r.earlier,r.flags,'diverging'),
            layer('returned-local-optical-residual','Later independently observed optical variation','sr⁻¹',r.later,r.flags,'diverging'),
            layer('native-spatial-repeatable-residual','Shared standardized local structure','σ²',r.coincidence,r.flags,'diverging'),
            layer('local-residual-change-after-return','Change in real spatial residual','sr⁻¹',r.local_difference,r.flags,'diverging')],r.report|{
                'primary_metric':metric('Same-sign local original residual share',r.report['signed_native_residual_coincidence_share'],'fraction')}


OPERATIONS_EXTENDED=(
    Operation('anisotropy','Original azimuth orientation and modulation','Angular optics','Fit actual physical orientation using calibrated angular masks.',direction),
    Operation('azimuth-return','Independently rotated optical witness','Return','Compare actual backed signed azimuths across two independent captures.',directions_return,'required'),
    Operation('angular-residue','Separate isotropic and azimuth components','Angular optics','Observe original angular contrast, fit separately calibrated harmonics and residuals.',harmonic_residue),
    Operation('angular-integral','Native solid-angle radiometry','Angular optics','Integrate truly observed angular detector cells with physical solid-angle weights.',integrated),
    Operation('missing-angles','Supported detector and angular model gaps','Angular optics','Report theoretical scatter in native gaps without promoting it to observations.',missing_power),
    Operation('scatter-complement','Independent ballistic bound on missing angles','Collection pupil','Use physical collimated extinction to bound compatible unmeasured scattering.',true_complement),
    Operation('path-linearity','Independent optical path-length audit','Return','Normalize by actual first and longer camera path and compare independently.',length,'required'),
    Operation('diffuse-fraction','Conditional diffuse angular broadening','Population','Identify diffuse native deviations from a true observed reference path.',broaden,'required'),
    Operation('absolute-assay','Check absolute population against transmission','Population','Compare independently measured scattering and ballistic depth on the same native optics.',absolute_assay),
    Operation('local-leverage','Physical measured size/index fit leverage','Population','Test supported local derivative and parameter discrimination for the recorded angles.',leverage),
    Operation('held-hypotheses','Compare physically distinct bead hypotheses','Population','Fit absolute population for each candidate and verify the truly held separate state.',compare_fit),
    Operation('population-bounds','Conditioned physical population bounds','Population','Solve nonnegative size constraints from actual original angular intervals.',optical_population_bounds),
    Operation('population-dilution','Independent population dilution evidence','Return','Use separate angular originals to remeasure size families on each true specimen.',dilute,'required'),
    Operation('pupil-sources','Independent pupil source split','Collection pupil','Separate original isolated bead scatter, real mount glare and unexplained received power.',pupil_sources),
    Operation('pupil-beam','Measured independent blank-beam width','Collection pupil','Fit absolute observed blank beam annuli and report physically measured coverage.',beam_width),
    Operation('pupil-return','Independent coaxial pupil return','Return','Check same surveyed coaxial pupil on a new independent observation.',pupil_return,'required'),
    Operation('absorption','Physical absorption with ballistic witness','Population','Fit conditioned complex particle index against actual angular and separate optical depth.',absorption),
    Operation('optical-theorem','Single-sphere cross section versus original','Angular optics','Compare independent original angular energy with a declared physical sphere scattering law.',optical_theorem),
    Operation('spectral-ratio','Measured scattering wavelength ratio','Angular optics','Normalize measured angles with independent actual optical wavelengths and references.',wavelengths),
    Operation('scattering-moments','Native forward and backward scattering moment','Angular optics','Compute physically backed moment and explicit unknown-angle optical bounds.',moments),
    Operation('cumulative-model','Conditional optical sphere power curve','Angular optics','Calculate a physical population profile over wide angles as a separate model.',cumulative_model),
    Operation('angle-transfer','Independent angular calibration transfer','Return','Verify the previous geometry against genuinely separate held angle originals.',axis_transfer,'required'),
    Operation('empty-stability','Original empty-cell stability','Original','Audit independent empty-cell and illumination states on native raw positions.',empty_comparison),
    Operation('separate-sectors','Physical azimuth-sector mixture fit','Population','Measure conditional populations in separate observed detector sectors.',separate_sectors),
    Operation('finite-angular-bin','Physical finite detector angle integration','Angular optics','Compare the physical finite-bin transfer with point-sampled angles.',detector_bin),
    Operation('optical-lobes','Measured native angular lobes','Angular optics','Find actually observed optical half-height widths and retain missing support.',native_lobes),
    Operation('polydisperse','Conditional continuous bead distribution','Population','Fit real calibrated mixtures, keep physical population width and independent held evidence.',continuous_population),
    Operation('exposure-fusion','Independently matched detector exposure fusion','Original','Combine physically matched raw short and long exposures with their actual references.',multiple_exposure),
    Operation('index-dispersion','Native dispersive particle refractive index','Population','Use observed independent wavelengths to estimate spherical material dispersion.',dispersion),
    Operation('phase-components','Native physical phase components','Angular optics','Inspect solid-angle Legendre modes from independent s/p camera inputs.',phase_components),
    Operation('polarization-orders','Witnessed polarization sign sequences','Angular optics','Read supported same-wavelength sign runs without bridging missing angles.',polarization_orders),
    Operation('angular-jackknife','Physical scattering-sector holdout','Population','Compare full-data conditional sphere inference with a reserved major angle sector and separate recorded wavelength.',angular_jackknife),
    Operation('throughput-precision','Coaxial pupil power uncertainty','Collection pupil','Propagate the real common dark and independent camera shot errors into pupil contamination evidence.',throughput_precision),
    Operation('pupil-repeatability','Independent coaxial pupil repeatability','Return','Compare independently acquired same-axis pupil contamination with its actual camera precision.',pupil_repeatability,'required'),
    Operation('dark-transfer','Held camera darkness transfer','Original','Read a real late dark code against independent prior camera darks.',dark_transfer),
    Operation('detector-support-atlas','Native detector exposure support atlas','Original','Measure the angular coverage intersection and union of actual optical states.',support_atlas),
    Operation('reference-light-drift','Independent incident monitor drift','Original','Compare actual independent incident lamp monitor fields at different clocks.',reference_light_drift),
    Operation('distance-geometry','Original angular station influence','Angular optics','Measure how independent survey-station omission changes physical angle and integration cells.',station_influence),
    Operation('repeat-structured-residuals','Shared structure in angular returns','Return','Compare independently recorded local optical residuals and their angular-lag coherence.',shared_residuals,'required'),
)
