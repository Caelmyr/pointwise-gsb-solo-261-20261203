"""Exchange independently encoded uint16 exposures and their measured masks."""
from io import BytesIO
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, UnidentifiedImageError

from .native import (FAMILIES, InputError, MAX_DIMENSION, MAX_EXPANDED, MAX_ZIP, build_capture, compact_json,
                     digest, int_value, npy_bytes, object_value, read_json, read_numerical, sequence, zip_bytes)

FORMAT='beadradiance-camera-frames/1'
MANIFEST='exposures.json'
MAX_MEMBERS=1210


def _png(array):
    target=BytesIO()
    if array.dtype.kind=='b':
        Image.fromarray(array.astype(np.uint8)*255).save(target,'PNG')
    else:
        Image.fromarray(array.astype(np.uint16)).save(target,'PNG')
    return target.getvalue()


def _member(path,payload):
    return {'path':path,'bytes':len(payload),'sha256':digest(payload)}


def encode(capture):
    members={}
    frames={}
    for family in FAMILIES:
        if family not in capture.arrays:
            continue
        rows=capture.frame_records(family)
        ordered=[]
        for frame in rows:
            index=frame['index']
            prefix=f'camera/{family}/{index:03d}'
            code,support=capture.frame(index,family)
            raw=prefix+'.png'
            coverage=prefix+'-mask.png'
            values=_png(code)
            observed=_png(support)
            members[raw]=values
            members[coverage]=observed
            ordered.append({'index':index,'code':frame['id'],'image':_member(raw,values),'mask':_member(coverage,observed)})
        frames[family]=ordered
    pupil_axis=None
    if 'pupil-angle-deg' in capture.arrays:
        name='independent/pupil-angle-deg.npy'
        coded=npy_bytes(capture.arrays['pupil-angle-deg'])
        members[name]=coded
        pupil_axis=_member(name,coded)
    manifest={'format':FORMAT,'source_archive_sha256':capture.input_hash,'source_header':capture.manifest,
              'detector_width':capture.shape[1],'detector_height':capture.shape[0],'exposures':frames,'independent_pupil_angle':pupil_axis,
              'pupil_dimensions':list(capture.arrays['pupil'].shape[-2:]) if 'pupil' in capture.arrays else None}
    members[MANIFEST]=compact_json(manifest)
    if len(members)>MAX_MEMBERS or sum(map(len,members.values()))>MAX_EXPANDED:
        raise InputError('Use the numerical original archive to transport a camera observation of this size.')
    result=zip_bytes(members)
    if len(result)>MAX_ZIP:
        raise InputError('This independently encoded exposure package exceeds the archive transport limit.')
    return result


def _read_verified(archive,row,path,inventory):
    note=object_value(row,'Camera file identity')
    if note.get('path')!=path or path in inventory:
        raise InputError('The encoded acquisition repeats a file or its frame path disagrees with the frame log.')
    inventory.add(path)
    try:
        declared=int_value(note.get('bytes'),'Original camera file bytes',1,MAX_EXPANDED)
        if declared!=archive.getinfo(path).file_size:
            raise InputError('An encoded camera file differs from its declared size.')
        payload=archive.read(path)
    except KeyError as exc:
        raise InputError('An annotated camera image or its independent mask is absent.') from exc
    if note.get('sha256')!=digest(payload):
        raise InputError('An encoded camera file no longer matches its original hash.')
    return payload


def _decode(image_data,shape,mask):
    try:
        with Image.open(BytesIO(image_data)) as copy:
            if copy.format!='PNG' or copy.size!=shape[::-1] or getattr(copy,'n_frames',1)!=1:
                raise InputError('Each independent original camera slot needs one matching native PNG.')
            if mask and copy.mode not in ('1','L'):
                raise InputError('A separate camera support mask must contain only binary camera pixels.')
            if not mask and copy.mode not in ('I;16','I;16L','I;16B','I'):
                raise InputError('Camera code frames must retain the original unsigned 16-bit image coding.')
            image=np.array(copy)
    except (OSError,UnidentifiedImageError,ValueError) as exc:
        raise InputError('An original PNG could not be decoded safely.') from exc
    if mask:
        if set(np.unique(image))- {0,1,255}:
            raise InputError('The original support PNG contains values other than explicitly covered or missing.')
        return image>0
    if image.ndim!=2 or np.any(image<0) or np.any(image>65535):
        raise InputError('The original image data did not fit a native unsigned 16-bit plane.')
    return image.astype(np.uint16)


def _family(archive,kind,rows,shape,inventory):
    listing=sequence(rows,'Recorded camera order',1,360)
    images=[]
    cover=[]
    for i,reception in enumerate(listing):
        item=object_value(reception,'An original frame and its coverage')
        if type(item.get('index')) is not int or item['index']!=i:
            raise InputError('Camera rows must follow the original recorded ordering without gaps or reordering.')
        prefix=f'camera/{kind}/{i:03d}'
        photo=_read_verified(archive,item.get('image'),prefix+'.png',inventory)
        mask=_read_verified(archive,item.get('mask'),prefix+'-mask.png',inventory)
        cover.append(_decode(mask,shape,True))
        images.append(_decode(photo,shape,False))
    return np.stack(images),np.stack(cover)


def _layout(archive):
    files=archive.infolist()
    names=archive.namelist()
    if len(names)>MAX_MEMBERS or len(names)!=len(set(names)) or MANIFEST not in names:
        raise InputError('This is not a supported independent image sequence archive.')
    if any(item.is_dir() or item.flag_bits&1 for item in files) or sum(item.file_size for item in files)>MAX_EXPANDED:
        raise InputError('Independent camera files exceed their unpacked limit or include unsupported entries.')
    if archive.getinfo(MANIFEST).file_size>580000:
        raise InputError('The individual camera log exceeds the allowed metadata size.')
    info=object_value(read_json(archive.read(MANIFEST)),'Independent camera archive')
    if info.get('format')!=FORMAT:
        raise InputError(f'This archive was not recorded in the {FORMAT} format.')
    return info,names


def decode(payload):
    if not isinstance(payload,bytes) or not len(payload)<=MAX_ZIP:
        raise InputError('The independent camera package exceeds its physical import limit.')
    try:
        with ZipFile(BytesIO(payload)) as archive:
            document,members=_layout(archive)
            shape=tuple(int_value(document.get('detector_'+one),'Native detector dimension',16,MAX_DIMENSION) for one in ('height','width'))
            table=object_value(document.get('exposures'),'Actual original exposure order')
            if not set(table)<=set(FAMILIES):
                raise InputError('This package contains unknown exposure families.')
            base=object_value(document.get('source_header'),'Original instrument frame log')
            inventory={MANIFEST}
            values={}
            source_log={
                'scatter':[object_value(row,'Scattering original log').get('id') for row in sequence(base.get('scattering_states',[]),'Original state log',1,360)],
                'pupil':[object_value(row,'Pupil original log').get('id') for row in sequence(base.get('pupil_frames',[]),'Original pupil log',0,360)],
            }
            second=document.get('pupil_dimensions')
            has_pupil='pupil' in table
            if has_pupil:
                second=tuple(int_value(one,'Native pupil shape',16,MAX_DIMENSION) for one in sequence(second,'Raw receiving camera size',2,2))
            for family,list_rows in table.items():
                rows=sequence(list_rows,'Actual exposure inventory',1,360)
                stored=source_log.get(family,[f'{family}-{i+1}' for i in range(len(rows))])
                if [object_value(row,'Encoded source frame').get('code') for row in rows]!=stored:
                    raise InputError('A separately encoded camera image does not match its actual original state order.')
                dims=second if has_pupil and family in ('pupil','pupil-dark') else shape
                values[family], values[family+'_mask']=_family(archive,family,rows,dims,inventory)
            if has_pupil:
                measured=_read_verified(archive,document.get('independent_pupil_angle'),'independent/pupil-angle-deg.npy',inventory)
                values['pupil-angle-deg']=read_numerical(measured,'Independent near-axis angle calibration')
            if set(members)!=inventory:
                raise InputError('Some supplied camera images do not belong to the exact recorded acquisition.')
            normalized_hash=digest(payload)
            raw=build_capture(base,values)
    except (BadZipFile,RuntimeError,OSError,NotImplementedError) as exc:
        raise InputError('The independent original camera archive is unreadable.') from exc
    return raw,normalized_hash
