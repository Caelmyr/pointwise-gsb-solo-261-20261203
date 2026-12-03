"""Immutable, bounded native observation packages for native angular light-scattering observations."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import re
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import numpy as np
from numpy.lib import format as npformat

VERSION = "beadradiance-observation/1"
MAX_ZIP = 32 * 1024**2
MAX_EXPANDED = 64 * 1024**2
MAX_CELLS = 9_000_000
KEY = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")


class InputError(ValueError):
    """The caller can correct the input and try again."""


def object_value(value, label):
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object.")
    return value


def string_value(value, label, length=100):
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{label} is required.")
    cleaned = value.strip()
    if len(cleaned) > length or any(ord(ch) < 32 for ch in cleaned):
        raise InputError(f"{label} contains unsupported characters or is too long.")
    return cleaned


def key_value(value, label):
    text = string_value(value, label, 40)
    if not KEY.fullmatch(text):
        raise InputError(f"{label} must use lowercase letters, numbers, hyphens or underscores.")
    return text


def float_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise InputError(f"{label} needs a numeric value.")
    if not minimum <= value <= maximum or not math.isfinite(value):
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return float(value)


def int_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"{label} needs a whole number.")
    if not minimum <= value <= maximum:
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return value


def points(value, shape, label="Point"):
    if not isinstance(value, list) or len(value) != 2:
        raise InputError(f"{label} needs column and row coordinates.")
    height, width = shape
    return (int_value(value[0], f"{label} column", 0, width - 1),
            int_value(value[1], f"{label} row", 0, height - 1))


def digest(data):
    return sha256(data).hexdigest()


def _json_scalar(element):
    if isinstance(element,np.generic):
        return element.item()
    raise TypeError(f"Unsupported JSON summary value {type(element).__name__}.")


def compact_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False,default=_json_scalar).encode("utf-8")


def _reject_constant(name):
    raise InputError(f"A metadata number may not use {name}.")


def _unique_keys(items):
    record = {}
    for name, value in items:
        if name in record:
            raise InputError(f"Metadata repeats the key {name}.")
        record[name] = value
    return record


def read_json(data):
    try:
        return json.loads(data, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError("Metadata must contain valid UTF-8 JSON.") from exc


def zip_bytes(files):
    output = BytesIO()
    with ZipFile(output, mode="w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path, payload in sorted(files.items()):
            member = ZipInfo(path, date_time=(2020, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, payload, compresslevel=6)
    return output.getvalue()


MAX_FRAMES = 360
MAX_DIMENSION = 320
def npy_bytes(array):
    target=BytesIO()
    np.save(target,np.ascontiguousarray(array),allow_pickle=False)
    return target.getvalue()


def read_numerical(payload,label,cell_cap=MAX_CELLS):
    stream=BytesIO(payload)
    try:
        if npformat.read_magic(stream)!=(1,0):
            raise InputError(f"{label} needs NPY version 1.")
        shape,fortran,data_type=npformat.read_array_header_1_0(stream,max_header_size=4096)
    except InputError:
        raise
    except (ValueError,EOFError) as exc:
        raise InputError(f"{label} is not a valid numerical array.") from exc
    if not 1<=len(shape)<=3 or any(size<1 for size in shape):
        raise InputError(f"{label} uses an invalid numerical shape.")
    size=math.prod(shape)
    if data_type.kind not in "biuf" or data_type.itemsize not in (1,2,4,8) or fortran or size>cell_cap:
        raise InputError(f"{label} exceeds the supported numerical representation.")
    if size*data_type.itemsize!=len(payload)-stream.tell():
        raise InputError(f"The byte count of {label} differs from its declared extent.")
    return np.frombuffer(payload,dtype=data_type,offset=stream.tell()).reshape(shape)


def _stack(value,label,shape=None):
    if value.ndim!=3 or not 1<=len(value)<=MAX_FRAMES or any(not 16<=v<=MAX_DIMENSION for v in value.shape[1:]):
        raise InputError(f"{label} must contain 1 to {MAX_FRAMES} equally sized 16–{MAX_DIMENSION} pixel frames.")
    if shape is not None and value.shape[1:]!=shape:
        raise InputError(f"{label} is on a different physical detector grid.")
    if value.dtype.kind!="u" or value.dtype.itemsize!=2:
        raise InputError(f"{label} must contain native unsigned 16-bit counts.")



KINDS = frozenset(('Synthetic inert chamber observation','Instrument chamber observation'))
def sequence(value, label, lower=0, upper=190):
    if not isinstance(value,list) or not lower<=len(value)<=upper:
        raise InputError(f'{label} needs between {lower} and {upper} entries.')
    return value


def distinct(rows, label):
    if len(rows)!=len(set(rows)):
        raise InputError(f'{label} may not repeat.')



FAMILIES=('scatter','dark','flat','empty','incident','pupil','pupil-dark')
ANGULAR=frozenset(FAMILIES[:5])
PUPIL=frozenset(FAMILIES[5:])
RAW_ARRAYS=frozenset(key for family in FAMILIES for key in (family,family+'_mask'))|{'pupil-angle-deg'}
ORIGINS=frozenset(('Synthetic inert cuvette acquisition','Instrument optical observation'))


@dataclass(frozen=True)
class State:
    name: str
    wavelength_um: float
    polarization: str
    path_mm: float
    clock_s: float
    incident_frame: int
    empty_frame: int
    relative_exposure: float
    independent: bool

    @classmethod
    def parse(cls,value):
        row=object_value(value,'Recorded scattering state')
        polar=row.get('polarization')
        if polar not in ('s','p','unpolarized') or type(row.get('independent',False)) is not bool:
            raise InputError('Declare the linear input polarization and independent verification role.')
        return cls(key_value(row.get('id'),'Scattering state ID'),float_value(row.get('wavelength_um'),'Vacuum wavelength µm',.300,1.350),
                  polar,float_value(row.get('path_mm'),'Actual fluid path mm',.002,1200.),float_value(row.get('clock_s'),'Scattering state clock',0.,86400.),
                  int_value(row.get('incident_frame'),'Independent incident frame',0,359),int_value(row.get('empty_frame'),'Independent empty frame',0,359),
                  float_value(row.get('relative_exposure',1.),'Exposure relative to incident',.0001,500.),row.get('independent',False))

    def public(self):
        return {'id':self.name,'wavelength_um':self.wavelength_um,'polarization':self.polarization,'actual_path_mm':self.path_mm,
                'observed_clock_s':self.clock_s,'incident_frame':self.incident_frame,'empty_frame':self.empty_frame,
                'relative_exposure':self.relative_exposure,'independent_verification':self.independent}


@dataclass(frozen=True)
class Mark:
    name: str
    column: float
    angle_deg: float
    angular_sd_deg: float
    held: bool

    @classmethod
    def parse(cls,value,width):
        row=object_value(value,'Independent optical angle mark')
        if type(row.get('held')) is not bool:
            raise InputError('Declare whether a calibration angle is held out.')
        return cls(key_value(row.get('id'),'Angle mark ID'),float_value(row.get('column'),'Original fractional column',0.,width-1),
                   float_value(row.get('angle_deg'),'Observed absolute scattering angle',0.,180.),
                   float_value(row.get('angle_sd_deg'),'Independent measured angle uncertainty',.00001,18.),row['held'])

    def public(self):
        return {'id':self.name,'column':self.column,'physical_angle_deg':self.angle_deg,'standard_sd_deg':self.angular_sd_deg,'held':self.held}


@dataclass(frozen=True)
class PupilFrame:
    name: str
    role: str
    incident_adu: float
    clock_s: float
    physical_iris_deg: float|None

    @classmethod
    def parse(cls,value):
        row=object_value(value,'Pupil detector frame')
        label=row.get('role')
        if label not in ('blank','assembled','ballistic','sample-scatter','holder-glow'):
            raise InputError('Declare the independent physical role of each pupil image.')
        iris=row.get('physical_iris_deg')
        diameter=float_value(iris,'Actually installed pupil angular radius',.001,7.) if iris is not None else None
        return cls(key_value(row.get('id'),'Pupil original ID'),label,
                  float_value(row.get('incident_equivalent_adu'),'Measured incident equivalent ADU',1.,1.0e10),
                  float_value(row.get('clock_s'),'Actual pupil exposure clock',0.,86400.),diameter)

    def public(self):
        return {'id':self.name,'role':self.role,'incident_equivalent_adu':self.incident_adu,'clock_s':self.clock_s,
                'physical_iris_deg':self.physical_iris_deg}


@dataclass(frozen=True)
class PupilGeometry:
    azimuth_deg: tuple
    independent_axis_receipt: str
    clear_radius_deg: float
    slider_limits_deg: tuple
    mounted_center_deg: tuple|None
    initial_blank_frame: str
    second_blank_frame: str
    original_input_axes_deg: tuple

    @classmethod
    def parse(cls,value,shape,frames):
        document=object_value(value,'Independent physical pupil position data')
        count=shape[0]
        angles=tuple(float_value(item,'Independently recorded focal-plane azimuth',0.,360.) for item in
                     sequence(document.get('observed_polar_azimuth_deg'),'Original polar detector azimuths',count,count))
        if np.any(np.diff(angles)<=0.):
            raise InputError('Original receiving detector sectors need distinct physically ordered azimuth angles.')
        radius=float_value(document.get('actual_circular_aperture_radius_deg'),'Surveyed real pupil radius',.001,7.)
        interval=tuple(float_value(v,'Physically allowed pupil stage offset',-7.,7.) for v in sequence(
                       document.get('physically_supported_slider_centers_deg'),'Independent slider range',2,2))
        if interval[0]>=interval[1]:
            raise InputError('Record an ordered physically available mechanical slider travel.')
        center=document.get('mounted_actual_center_angle_deg')
        if center is not None:
            center=tuple(float_value(v,'Original installed angular center',-7.,7.) for v in sequence(center,'Observed pupil center',2,2))
            if not interval[0]<=center[0]<=interval[1]:
                raise InputError('The recorded real pupil center conflicts with the independent slider limits.')
        all_blank={frame.name for frame in frames if frame.role=='blank'}
        first=key_value(document.get('first_blank_monitor_separate'),'First independent blank beam')
        second=key_value(document.get('second_blank_monitor_separate'),'Second independent blank beam')
        if first==second or {first,second}-all_blank:
            raise InputError('Both independently referenced original blank beam identities must exist.')
        origin=tuple(float_value(v,'Independent source axis position',-7.,7.) for v in sequence(
                     document.get('observed_physical_input_axis_x_deg'),'Measured native source directions',2,2))
        if type(document.get('azimuth_zero_direction_is_original_positive_x')) is not bool or not document['azimuth_zero_direction_is_original_positive_x']:
            raise InputError('Declare the observed azimuth zero along positive native pupil x.')
        return cls(angles,string_value(document.get('axis_witness_report'),'Pupil survey description'),radius,interval,center,first,second,origin)

    def public(self):
        return {'original_azimuth_deg':list(self.azimuth_deg),'survey':self.independent_axis_receipt,
                'physical_clear_radius_deg':self.clear_radius_deg,'physical_slider_limits_deg':list(self.slider_limits_deg),
                'actual_mounted_center_deg':list(self.mounted_center_deg) if self.mounted_center_deg else None,
                'independently_recorded_blank_frames':[self.initial_blank_frame,self.second_blank_frame],
                'separately_observed_beam_axes_x_deg':list(self.original_input_axes_deg)}

    def grid_point(self,column,row,angle):
        phi=self.azimuth_deg[row]
        direction=np.deg2rad(phi)
        x,y=angle*np.cos(direction),angle*np.sin(direction)
        return {'column':column,'row':row,'physical_theta_deg':angle,'physical_azimuth_deg':phi,
                'actual_projected_theta_x_deg':float(x),'actual_projected_theta_y_deg':float(y),
                'observed_polar_cartesian_angle_coordinates':True}


@dataclass(frozen=True)
class Optics:
    medium_index: float
    reference_index: float
    angular_start_deg: float
    angular_end_deg: float
    pixel_solid_angle_scale: float
    emission_reference_wavelength_um: float
    azimuth_zero_deg: float
    azimuth_span_deg: float
    sample_volume_mm3: float

    @classmethod
    def parse(cls,value):
        row=object_value(value,'Independent optical reference data')
        return cls(float_value(row.get('medium_index'),'Medium index',1.0,2.9),
                   float_value(row.get('reference_particle_index'),'Reference bead index',1.001,4.9),
                   float_value(row.get('angular_start_deg'),'Surveyed extent start',0.,179.),
                   float_value(row.get('angular_end_deg'),'Surveyed extent end',1.,180.),
                   float_value(row.get('scattering_radiance_scale',1.),'Absolute detector radiance scale',.000001,1.0e4),
                   float_value(row.get('reference_wavelength_um',.532),'Reference wavelength µm',.3,1.35),
                   float_value(row.get('azimuth_zero_deg',0.),'Original azimuth zero angle',-360.,360.),
                   float_value(row.get('azimuth_span_deg',360.),'Original azimuth extent',1.,360.),
                   float_value(row.get('sample_volume_mm3',1.),'Actual cell volume mm³',.001,1.0e7))

    def public(self):
        return {'medium_index':self.medium_index,'reference_particle_index':self.reference_index,
                'surveyed_angle_extent_deg':[self.angular_start_deg,self.angular_end_deg],
                'scattering_radiance_scale':self.pixel_solid_angle_scale,
                'reference_wavelength_um':self.emission_reference_wavelength_um,
                'azimuth_zero_deg':self.azimuth_zero_deg,'azimuth_span_deg':self.azimuth_span_deg,
                'sample_volume_mm3':self.sample_volume_mm3}


@dataclass(frozen=True)
class Capture:
    title: str
    kind: str
    specimen: str
    visit: str
    source_note: str
    states: tuple[State,...]
    arrays: dict
    marks: tuple[Mark,...]
    pupil_frames: tuple[PupilFrame,...]
    pupil_geometry: PupilGeometry|None
    optics: Optics
    input_hash: str
    manifest: dict

    @property
    def shape(self):
        return self.arrays['scatter'].shape[1:]

    def state(self,name=None):
        if name is None:
            return self.states[0]
        for row in self.states:
            if row.name==name:
                return row
        raise InputError('Choose an actually recorded scattering state.')

    def index(self, state):
        return self.states.index(state)

    def frame(self,index,family='scatter'):
        if family not in FAMILIES or family not in self.arrays:
            raise InputError('The requested detector exposure family is unavailable.')
        row=int_value(index,'Original detector frame index',0,len(self.arrays[family])-1)
        return self.arrays[family][row],self.arrays[family+'_mask'][row]

    def frame_records(self,family):
        if family=='scatter':
            return [row.public()|{'index':i} for i,row in enumerate(self.states)]
        if family=='pupil':
            return [row.public()|{'index':i} for i,row in enumerate(self.pupil_frames)]
        return [{'id':f'{family}-{i+1}','index':i} for i in range(len(self.arrays[family]))]

    def provenance(self):
        return {'sha256':self.input_hash,'specimen':self.specimen,'visit':self.visit,'origin':self.kind,'source_note':self.source_note,
                'original_camera_shape':list(self.shape),'original_physical_medium_index':self.optics.medium_index}

    def public(self):
        return {'title':self.title,'kind':self.kind,'specimen':self.specimen,'visit':self.visit,'source_note':self.source_note,'sha256':self.input_hash,
                'w':self.shape[1],'h':self.shape[0],'states':[row.public() for row in self.states],
                'families':{name:self.frame_records(name) for name in FAMILIES if name in self.arrays},
                'angle_marks':[item.public() for item in self.marks],'optics':self.optics.public(),'has_pupil':'pupil' in self.arrays,
                'physical_pupil_geometry':self.pupil_geometry.public() if self.pupil_geometry else None}


def _load_fields(raw):
    if not isinstance(raw,bytes) or not raw or len(raw)>MAX_ZIP:
        raise InputError('Choose a native angular research archive up to 32 MiB.')
    try:
        with ZipFile(BytesIO(raw)) as archive:
            names=archive.namelist()
            infos=archive.infolist()
            options={'observation.json'}|{f'original/{key}.npy' for key in RAW_ARRAYS}
            if set(names)-options or len(names)!=len(set(names)) or 'observation.json' not in names:
                raise InputError('This archive does not match the independently typed original format.')
            if sum(item.file_size for item in infos)>MAX_EXPANDED or any(item.is_dir() or item.flag_bits&1 for item in infos):
                raise InputError('The native archive exceeded the expanded limits or has encrypted members.')
            if archive.getinfo('observation.json').file_size>98000:
                raise InputError('The independent original manifest is too large.')
            header=object_value(read_json(archive.read('observation.json')),'Independent original manifest')
            arrays={key[9:-4]:read_numerical(archive.read(key),key) for key in names if key!='observation.json'}
    except (BadZipFile,RuntimeError,OSError,NotImplementedError) as exc:
        raise InputError('The native optical acquisition could not be opened.') from exc
    return header,arrays


def _physical_arrays(arrays):
    available={name for name in FAMILIES if name in arrays}
    if not ANGULAR<=available or bool('pupil' in available)!=bool('pupil-dark' in available):
        raise InputError('Required scattering, incident and reference original families are incomplete.')
    expected=available|{name+'_mask' for name in available}|({'pupil-angle-deg'} if PUPIL<=available else set())
    if set(arrays)!=expected:
        raise InputError('Every native camera frame must have its separate same-shape support array.')
    _stack(arrays['scatter'],'Scattering originals')
    shape=arrays['scatter'].shape[1:]
    for family in available:
        original_value=arrays[family]
        _stack(original_value,f'Actual {family} frames',shape if family in ANGULAR else arrays['pupil'].shape[1:])
        support=arrays[family+'_mask']
        if support.shape!=original_value.shape or support.dtype.kind not in 'bu' or np.any(support>1):
            raise InputError('A separate original support array contains non-binary or mismatched coverage.')
        arrays[family+'_mask']=support.astype(bool)
    if 'pupil' in available:
        values=arrays['pupil-angle-deg']
        if values.shape!=(arrays['pupil'].shape[-1],) or values.dtype.kind!='f' or not np.isfinite(values).all():
            raise InputError('The actual pupil angle axis must link every independent physical detector column.')
        if values[0]<0 or values[-1]>8 or np.any(np.diff(values)<=0):
            raise InputError('Pupil angles must follow their physical order between 0 and 8 degrees.')
    for value in arrays.values():
        value.setflags(write=False)
    return shape


def parse_capture(raw):
    header,arrays=_load_fields(raw)
    if header.get('format')!=VERSION:
        raise InputError(f'Choose an original {VERSION} archive.')
    shape=_physical_arrays(arrays)
    states=tuple(State.parse(one) for one in sequence(header.get('scattering_states'),'Recorded scattering states',len(arrays['scatter']),len(arrays['scatter'])))
    distinct([row.name for row in states],'Actual scattering state labels')
    if any(row.incident_frame>=len(arrays['incident']) or row.empty_frame>=len(arrays['empty']) for row in states):
        raise InputError('A scattering image refers to a missing independent incident or blank observation.')
    pupil_count=len(arrays.get('pupil',()))
    pupil=tuple(PupilFrame.parse(row) for row in sequence(header.get('pupil_frames',[]),'Pupil metadata',pupil_count,pupil_count))
    distinct([row.name for row in pupil],'Recorded pupil frames')
    original_geometry=header.get('independent_receiving_polar_geometry')
    if original_geometry is not None and not pupil_count:
        raise InputError('A new pupil geometry needs its own actual detector records.')
    physical_pupil=PupilGeometry.parse(original_geometry,arrays['pupil'].shape[1:],pupil) if original_geometry is not None else None
    marks=tuple(Mark.parse(mark,shape[1]) for mark in sequence(header.get('angular_marks'),'Independent angle marks',3,32))
    distinct([m.name for m in marks],'Angle mark labels')
    distinct([m.column for m in marks],'Angle mark physical columns')
    optics=Optics.parse(header.get('optics'))
    if optics.angular_start_deg>=optics.angular_end_deg or header.get('kind') not in ORIGINS:
        raise InputError('Declare an increasing angular extent and the actual procedural or real original source type.')
    return Capture(string_value(header.get('title'),'Original observation title'),header['kind'], key_value(header.get('specimen'),'Physical specimen ID'),
                   key_value(header.get('visit'),'Recorded acquisition visit'),string_value(header.get('source_note'),'Real source description',320),
                   states,arrays,marks,pupil,physical_pupil,optics,digest(raw),header)


def build_capture(header,arrays):
    source={'observation.json':compact_json(header|{'format':VERSION})}
    values={f'original/{key}.npy':npy_bytes(data) for key,data in arrays.items()}
    raw=zip_bytes(source|values)
    parse_capture(raw)
    return raw
