"""Normal optical image measurement catalog."""
from dataclasses import dataclass

import numpy as np

from . import inversion, physics_checks, pupil, radiometry, reporting
from .layers import Analysis, ENGINE, Layer, Reason, mark
from .native import InputError, int_value, points


def metric(label,value,unit):
    return {'label':label,'value':value,'unit':unit}


def median(values,flags):
    active=values[flags==0]
    return float(np.median(active)) if len(active) else None


def layer(identity,title,unit,values,flags=None,palette='sequential',limits=None):
    data=np.asarray(values,dtype=float)
    errors=np.zeros(data.shape,dtype=np.uint16) if flags is None else np.array(flags,dtype=np.uint16,copy=True)
    mark(errors,~np.isfinite(data),Reason.PHYSICAL_RANGE)
    if limits is None:
        used=data[errors==0]
        if not len(used):
            limits=(0.,1.)
        else:
            lo,hi=np.quantile(used,[.02,.98])
            limits=float(lo),float(max(hi,lo+max(abs(lo),1.)*1e-8))
    return Layer.build(identity,title,unit,palette,data,errors,limits)


@dataclass(frozen=True)
class Operation:
    id: str
    title: str
    group: str
    help: str
    action: object
    independent: str='unused'

    def public(self):
        return {'id':self.id,'title':self.title,'group':self.group,'help':self.help,'independent_capture':self.independent}


@dataclass(frozen=True)
class View:
    visit: radiometry.Visit
    alternate: radiometry.Visit|None
    state: object
    options: dict
    point: tuple

    @property
    def capture(self):
        return self.visit.capture

    @property
    def image(self):
        return self.visit.state(self.state)


def original(v):
    family=v.options.get('raw_family','scatter')
    if family not in v.capture.arrays or family.endswith('_mask'):
        raise InputError('Choose an available original camera path.')
    frame=int_value(v.options.get('raw_index',v.capture.index(v.state) if family=='scatter' else 0),'Original recorded frame',0,len(v.capture.arrays[family])-1)
    data,keep=v.capture.frame(frame,family)
    default=[data.shape[1]//2,data.shape[0]//2]
    read=points(v.options.get('point',default),data.shape)
    flags=np.where(keep,0,int(Reason.MISSING_FRAME))
    return [layer('raw-optical-code','Native optical detector signal','ADU',data,flags,'gray'),
            layer('original-optical-mask','Original detector coverage','class',keep,palette='zones',limits=(0.,2.))],{
               'original_detector_point':reporting.native_point(v.capture,family,frame,list(read)),
               'original_frames':v.capture.frame_records(family),'primary_metric':metric('Directly supported native optical sites',int(keep.sum()),'px')}


def detector(v):
    r=v.visit.detector
    return [layer('native-dark-bias','Independently measured dark level','ADU',r.bias,r.support_flags),
            layer('native-detector-gain','Measured detector gain','×',r.gain,r.support_flags),
            layer('native-dark-sigma','Uncertainty of actual dark level','ADU',np.sqrt(r.read_variant),r.support_flags),
            layer('supported-dark-count','Valid independent dark records','rows',r.independent_dark_count)],r.report|{
                'primary_metric':metric('Calibrated detector sites',r.report['calibrated_original_dark_flat_sites'],'px')}


def angles(v):
    a=v.visit.geometry
    field=np.broadcast_to(a.center_deg,v.capture.shape)
    flags=np.broadcast_to(np.where(a.coverage,0,int(Reason.UNRESOLVED_GEOMETRY)),v.capture.shape)
    annulus=a.steradians
    return [layer('physical-scattering-angle','Physical scattering angle of each detector column','°',field,flags),
            layer('original-scatter-solid-angle','Actual solid angle per detector cell','sr',annulus,flags),
            layer('angle-calibration-uncertainty','Independently calibrated angle uncertainty','°',np.broadcast_to(a.theta_sd,v.capture.shape),flags)],a.math|{
                'measured_angle_at_original_site':a.point(*v.point),'primary_metric':metric('Physical scattering-angle columns',int(a.coverage.sum()),'cols')}


def radiance(v):
    d=v.image
    return [layer('absolute-angular-volume-radiance','Qualified absolute differential sample scattering','sr⁻¹',d.value,d.flags),
            layer('native-physical-radiance-sigma','Independent angular power uncertainty','sr⁻¹',np.sqrt(d.variance),d.flags),
            layer('measured-empty-signal','Actual independent empty-cell relative light','sr⁻¹',d.blank_fraction,d.flags)], d.report|{
               'native_physical_point':d.point(*v.point),'primary_metric':metric('Median observed differential sample scattering',median(d.value,d.flags),'sr⁻¹')}


def polarization(v):
    d=physics_checks.polarization(v.visit,v.state,v.options)
    return [layer('physical-linear-scattering-contrast','Independent p/s linear scattering contrast','fraction',d.field,d.flags,'diverging',(-1.,1.)),
           layer('polarized-contrast-uncertainty','Uncertainty of separately observed polarization','fraction',d.uncertainty,d.flags),
           layer('s-native-scattering','Independent s-state absolute scattering','sr⁻¹',d.first,d.flags),
           layer('p-native-scattering','Independent p-state absolute scattering','sr⁻¹',d.second,d.flags)],d.report|{
              'primary_metric':metric('Median independently observed linear contrast',median(d.field,d.flags),'fraction')}


def one_bead(v):
    d=inversion.fit_shape(v.visit,v.state,v.options,v.options.get('joint_particle_index',False) is True)
    return [layer('conditional-model-particle-angle','Conditional single-particle model at actual angle','sr⁻¹',d.expected,d.flags),
            layer('native-minus-bead-model','Measured raw scattering minus particle model','sr⁻¹',d.residual,d.flags,'diverging'),
            layer('actual-supported-bead-field','Measured original angular field','sr⁻¹',d.observed,d.flags)],d.document|{
               'primary_metric':metric('Conditional spherical bead diameter',d.diameter,'µm')}


def mixture(v):
    source,predicted,receipt=inversion.population(v.visit,v.state,v.options)
    return [layer('fitted-mixture-angular-power','Joint angular estimate from all bead size classes','sr⁻¹',predicted,source.flags),
            layer('population-model-residual','Original scattering minus joint mixture model','sr⁻¹',source.value-predicted,source.flags,'diverging')],receipt|{
               'primary_metric':metric('Absolute population number density',receipt['absolute_population_number_per_mm3'],'mm⁻³')}


def pupil_layers(d):
    return [layer('actual-ballistic-detector','Independently observed ballistic light per native cell','fraction',d.direct,d.flags),
            layer('received-optical-pupil','Actually received light per pupil camera cell','fraction',d.received,d.flags),
            layer('independent-nonballistic-receipt','Observed nonballistic accepted power per cell','fraction',d.glare,d.flags,'diverging')]


def stop(v):
    d=pupil.read(v.capture,v.options)
    return pupil_layers(d),d.report|{'primary_metric':metric('Observed nonballistic power ratio within measured pupil',d.report['independently_observed_assembled_excess_ratio'],'fraction')}


def extinct(v):
    d,doc=physics_checks.extinct(v.visit,v.state,v.options)
    return pupil_layers(d),doc|{'primary_metric':metric('Independent ballistic optical extinction depth',doc['independently_measured_ballistic_depth'],'OD')}


def repeat(v):
    d=physics_checks.followup(v.visit,v.state,v.alternate,v.options)
    return [layer('independent-radiance-difference','Returned absolute angular delta','sr⁻¹',d.field,d.flags,'diverging'),
            layer('returned-angular-field','Paired independently recorded scattering','sr⁻¹',d.second,d.flags),
            layer('physically-paired-angular-uncertainty','Actual independent paired uncertainty','sr⁻¹',d.uncertainty,d.flags)],d.report|{
                'primary_metric':metric('Physically changed angular detector cells',d.report['changed_independent_radiance_sites'],'px')}


def aperture_sweep(v):
    d,trace=pupil.sweep(v.capture,v.options)
    overlap=sum(row['empty_meets_minimum'] and row['bias_within_limit'] for row in trace if row['bias_within_limit'] is not None)
    return pupil_layers(d),d.report|{'actually_read_original_aperture_radii':trace,'satisfy_both_clear_instrument_criteria_at_original_radius_count':overlap,
              'primary_metric':metric('Recorded aperture radii meeting both criteria',overlap,'count')}


def phase_profile(v):
    p=radiometry.profile(v.image,v.options)
    original=v.image
    summary=[{'theta_deg':float(a),'observed_mean':float(m) if ok else None,'independent_sd':float(z) if ok else None,'native_azimuth_sites':int(n)}
             for a,m,z,ok,n in zip(p.theta_deg,p.mean,p.uncertainty,p.measured_columns,p.n)]
    projected=np.broadcast_to(p.mean,original.value.shape)
    valid=np.broadcast_to(np.where(p.measured_columns,0,int(Reason.MISSING_FRAME)),original.value.shape)
    return [layer('radially-calibrated-cuvette-profile','Azimuthally supported mean angular sample scattering','sr⁻¹',projected,valid),
            layer('mean-absolute-azimuth-dispersion','Measured azimuth intermittence around each polar angle','sr⁻¹',np.broadcast_to(p.azimuth_sd,projected.shape),valid)],p.report|{
               'original_angle_series':summary,'primary_metric':metric('Actually observed angular bins',int(p.measured_columns.sum()),'cols')}


CORE=(
    Operation('original','Native angular detector and masks','Original','Read actual pixel data, independent references and acquisition identity.',original),
    Operation('detector','Measured detector and dark references','Original','Separate native counts, supported dark and detector responsivity.',detector),
    Operation('angles','Physical angular calibration and solid angle','Angular optics','Fit independently measured angle marks and keep excluded observations.',angles),
    Operation('radiance','Absolute differential scattering image','Angular optics','Use each native state with its own empty-cell and actually measured incident light.',radiance),
    Operation('polarization','Same-wavelength s/p scattering contrast','Angular optics','Compare independently measured polarization on the actual detector.',polarization),
    Operation('bead','Lorenz–Mie bead size and index fit','Population','Recover candidate radii, refractive indices and conditional angular support.',one_bead),
    Operation('population','Absolute nonnegative bead mixture','Population','Estimate independently supported class populations and optical depth.',mixture),
    Operation('pupil','Independent ballistic and accepted pupil power','Collection pupil','Read actual manufactured pupil radius, direct optical flux and measured stray terms.',stop),
    Operation('extinction','Independent ballistic extinction closure','Collection pupil','Compare the original angular estimate with separately measured ballistic optical depth.',extinct),
    Operation('repeat','Independent angular power return','Return','Reconcile independent source angle and azimuth and compare the same physical sample.',repeat,'required'),
)

SECONDARY=(
    Operation('pupil-sweep','Native physical aperture sweep','Collection pupil','Compare the independently observed radiometric conditions of the actual aperture radii.',aperture_sweep),
    Operation('phase-profile','Azimuth-qualified optical phase function','Angular optics','List measured original phase function values and native angle support.',phase_profile),
)


def operation_set():
    from .auxiliary import OPERATIONS_EXTENDED
    return {item.id:item for item in CORE+SECONDARY+OPERATIONS_EXTENDED}


def public_operations():
    return [item.public() for item in operation_set().values()]


def measure(code,capture,options,second=None):
    function=operation_set().get(code)
    if function is None:
        raise InputError('Choose a supported optical measurement.')
    if function.independent=='required' and second is None:
        raise InputError('Choose a separately recorded raw acquisition for this comparison.')
    related=second if function.independent!='unused' else None
    current=radiometry.Visit(capture,options)
    opposite=radiometry.Visit(related,options) if related else None
    state=capture.state(options.get('state'))
    point=points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape) if code!='original' else (0,0)
    pictures,extra=function.action(View(current,opposite,state,options,point))
    inputs=(capture,related) if related else (capture,)
    summary={'measurement_title':function.title,'acquisition_provenance':[one.provenance() for one in inputs],
             'recorded_primary_state':state.public(),'native_optical_calibration':capture.optics.public()}|extra
    return Analysis(code,ENGINE,tuple(one.input_hash for one in inputs),options,summary,tuple(pictures))
