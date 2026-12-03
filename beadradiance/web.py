"""Offline browser endpoints for maintained angle-resolved bead scattering."""
from io import BytesIO
import json
import os
from pathlib import Path
import re

from flask import Flask, Response, request, send_file, send_from_directory
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from beadradiance_examples import teaching
from . import camera_files, cuvette_orientation, display, exchange, operations, reporting
from .native import InputError, MAX_ZIP, compact_json, digest, int_value, key_value, npy_bytes, object_value
from .storage import Library, LibraryError, MissingRecord

STATIC=Path(__file__).resolve().parent.parent/'static'
REPO_ROOT=STATIC.parent
CAPTURE=re.compile(r'^cap-[a-f0-9]{28}$')
RESULT=re.compile(r'^run-[a-f0-9]{28}$')
O05_FINDING=re.compile(r'^o05f-[a-f0-9]{28}$')


def o05_inputs_root():
    """Locate the inert O05 originals: explicit env, CWD data dir, or repo data dir."""
    candidates=[]
    configured=os.environ.get('BEADRADIANCE_O05_INPUTS')
    if configured:
        candidates.append(Path(configured))
    candidates.append(Path.cwd()/'data'/'cuvette-orientation-inputs')
    candidates.append(REPO_ROOT/'data'/'cuvette-orientation-inputs')
    for candidate in candidates:
        try:
            if candidate.is_dir() and list(candidate.glob('c*-*.zip')):
                return candidate
        except OSError:
            continue
    return candidates[-1]


def panel(value,status=200):
    return Response(compact_json(value),status=status,mimetype='application/json')


def data():
    return object_value(request.get_json(silent=False),'Measurement input')


def identity(pattern,value):
    if not isinstance(value,str) or not pattern.fullmatch(value):
        raise InputError('Choose a valid recorded original or measured result.')
    return value


def number(key,default,maximum=320):
    value=request.args.get(key,default)
    if isinstance(value,str) and re.fullmatch(r'\d{1,7}',value):
        value=int(value)
    return int_value(value,key,0,maximum)


def upload(limit):
    item=request.files.get('file')
    if item is None or not item.filename:
        raise InputError('Choose the actual source or evidence ZIP file.')
    body=item.stream.read(limit+1)
    if len(body)>limit:
        raise InputError('This original archive exceeds the workbench size limit.')
    return body


def download(payload,name,kind):
    return send_file(BytesIO(payload),download_name=name,mimetype=kind,as_attachment=True,max_age=0)


def image(pixels):
    return Response(pixels,mimetype='image/png',headers={'Cache-Control':'no-store'})


def no_local_json(code):
    settings=object_value(code,'Measurement settings')
    try:
        length=len(compact_json(settings))
    except (TypeError,ValueError,RecursionError) as failure:
        raise InputError('Settings need a finite JSON object.') from failure
    if len(settings)>80 or length>45000:
        raise InputError('This request has too many optical settings.')
    return settings


def create_app(folder=None):
    app=Flask(__name__,static_folder=None)
    app.config['MAX_CONTENT_LENGTH']=exchange.MAX_EXCHANGE+1024**2
    lib=Library(folder or os.environ.get('BEADRADIANCE_DATA','data'))

    @app.errorhandler(InputError)
    @app.errorhandler(BadRequest)
    def bad(failure):
        return panel({'error':str(failure) if isinstance(failure,InputError) else 'This input requires a JSON object.'},400)

    @app.errorhandler(MissingRecord)
    def unavailable(failure):
        return panel({'error':failure.args[0]},404)

    @app.errorhandler(LibraryError)
    def corrupt(failure):
        return panel({'error':str(failure)},500)

    @app.errorhandler(RequestEntityTooLarge)
    def large(_):
        return panel({'error':'The archive exceeds this local limit.'},413)

    @app.get('/')
    def home():
        return send_from_directory(STATIC,'index.html')

    @app.get('/static/<path:resource>')
    def static(resource):
        return send_from_directory(STATIC,resource,max_age=0)

    @app.get('/health')
    def healthy():
        return panel({'status':lib.health_check()})

    @app.get('/api/library')
    def catalog():
        return panel(lib.catalog()|{'examples':teaching.samples(),'operations':operations.public_operations()})

    @app.post('/api/samples')
    def sample():
        raw=teaching.capture_bytes(key_value(data().get('id'),'Teaching example'))
        saved,inserted=lib.add_capture(raw)
        return panel(saved|{'newly_stored':inserted},201 if inserted else 200)

    @app.post('/api/captures')
    def import_zip():
        saved,inserted=lib.add_capture(upload(MAX_ZIP))
        return panel(saved|{'newly_stored':inserted},201 if inserted else 200)

    @app.post('/api/camera-sequence')
    def import_sequence():
        normalized,encoded_hash=camera_files.decode(upload(MAX_ZIP))
        stored,inserted=lib.add_capture(normalized)
        return panel(stored|{'original_encoded_sequence_sha256':encoded_hash,'newly_stored':inserted},201 if inserted else 200)

    @app.get('/api/captures/<key>')
    def capture(key):
        return panel(lib.capture_metadata(identity(CAPTURE,key)))

    @app.get('/api/captures/<key>/original')
    def capture_source(key):
        meta,_,raw=lib.capture(identity(CAPTURE,key))
        return download(raw,meta['id']+'-original.zip','application/zip')

    @app.get('/api/captures/<key>/camera-sequence.zip')
    def encoded_sequence(key):
        info,capture,_=lib.capture(identity(CAPTURE,key))
        proof=camera_files.encode(capture)
        return download(proof,info['id']+'-independent-camera-sequence.zip','application/zip')

    @app.get('/api/captures/<key>/preview.png')
    def preview(key):
        _,raw,_=lib.capture(identity(CAPTURE,key))
        family=key_value(request.args.get('family','scatter'),'Original detector family')
        return image(display.preview_original(raw,number('frame',0,359),family,request.args.get('show_mask','1')!='0'))

    @app.get('/api/captures/<key>/point')
    def original_point(key):
        _,raw,_=lib.capture(identity(CAPTURE,key))
        family=key_value(request.args.get('family','scatter'),'Original detector family')
        return panel(reporting.native_point(raw,family,number('frame',0,359),[number('column',0),number('row',0)]))

    @app.get('/api/captures/<key>/sequence.csv')
    def original_sequence(key):
        _,raw,_=lib.capture(identity(CAPTURE,key))
        family=key_value(request.args.get('family','scatter'),'Original detector family')
        receipt=reporting.trajectory(raw,family,[number('column',0),number('row',0)])
        return download(reporting.trajectory_csv(receipt),f'{key}-point-exposure-sequence.csv','text/csv')

    @app.get('/api/captures/<key>/region.zip')
    def original_region(key):
        _,raw,_=lib.capture(identity(CAPTURE,key))
        family=key_value(request.args.get('family','scatter'),'Original detector family')
        receipt=reporting.patch_packet(raw,family,number('frame',0,359),[number('column',0),number('row',0)],number('radius',9,48))
        return download(receipt,f'{key}-original-cutout.zip','application/zip')

    @app.post('/api/measure')
    def measure():
        choice=data()
        op=key_value(choice.get('operation'),'Measurement')
        candidate=operations.operation_set().get(op)
        if candidate is None:
            raise InputError('Choose an available measurement.')
        first=identity(CAPTURE,choice.get('capture_id'))
        inputs=[first]
        second=choice.get('repeat_capture_id')
        if second is not None and candidate.independent!='unused':
            inputs.append(identity(CAPTURE,second))
        settings=no_local_json(choice.get('options',{}))
        retained=lib.known_preview(op,inputs,settings)
        if retained:
            item,analysis,_=lib.result(retained)
            return panel(item|{'result':analysis.browser()})
        source=lib.capture(first)[1]
        reference=lib.capture(inputs[1])[1] if len(inputs)>1 else None
        result=operations.measure(op,source,settings,reference)
        returned=lib.add_preview(result,inputs)
        return panel(returned|{'result':result.browser()},201)

    @app.get('/api/results/<key>')
    def result(key):
        info,measured,_=lib.result(identity(RESULT,key))
        return panel(info|{'result':measured.browser()})

    @app.get('/api/results/<key>/image/<name>')
    def preview_result(key,name):
        _,result,_=lib.result(identity(RESULT,key))
        return image(display.png_image(display.paint(result.layer(key_value(name,'Measured native layer')))))

    @app.get('/api/results/<key>/point/<name>')
    def result_point(key,name):
        _,result,_=lib.result(identity(RESULT,key))
        values=result.layer(key_value(name,'Measured native layer'))
        x=int_value(number('column',0),'Column',0,values.values.shape[1]-1)
        y=int_value(number('row',0),'Row',0,values.values.shape[0]-1)
        return panel(values.point(x,y)|{'column':x,'row':y})

    @app.get('/api/results/<key>/analysis.zip')
    def result_analysis(key):
        _,_,raw=lib.result(identity(RESULT,key))
        return download(raw,key+'-analysis.zip','application/zip')

    @app.get('/api/results/<key>/report.csv')
    def optics_report(key):
        _,result,_=lib.result(identity(RESULT,key))
        return download(reporting.domain_csv(result),key+'-report.csv','text/csv')

    @app.get('/api/results/<key>/pixels/<name>.csv')
    def optics_values(key,name):
        _,result,_=lib.result(identity(RESULT,key))
        return download(reporting.layer_pixels(result.layer(key_value(name,'Measured native layer'))),key+'-'+name+'.csv','text/csv')

    @app.post('/api/results/<key>/save')
    def save(key):
        info=data()
        saved=lib.save(identity(RESULT,key),info.get('label'),info.get('notes'))
        return panel(saved)

    @app.post('/api/results/<key>/reproduce')
    def reproduce(key):
        info,frozen,_=lib.result(identity(RESULT,key))
        before=lib.capture(info['capture_id'])[1]
        later=lib.capture(info['repeat_capture_id'])[1] if info['repeat_capture_id'] else None
        same=operations.measure(frozen.operation,before,frozen.options,later)
        return panel(reporting.replay_check(frozen,same))

    @app.get('/api/results/<key>/evidence.zip')
    def evidence(key):
        info,result,raw=lib.result(identity(RESULT,key))
        inputs=[lib.capture(info['capture_id'])[2]]
        if info['repeat_capture_id']:
            inputs.append(lib.capture(info['repeat_capture_id'])[2])
        return download(exchange.package(info,result,raw,inputs),key+'-stored-evidence.zip','application/zip')

    @app.post('/api/exchange/restore')
    def restore():
        receipt=exchange.inspect_evidence(upload(exchange.MAX_EXCHANGE))
        saved,reused=lib.restore(receipt)
        return panel(saved|{'reused':reused},200 if reused else 201)

    @app.get('/api/o05/workcard')
    def o05_workcard():
        import zipfile
        root=o05_inputs_root()
        inventory=[]
        for path in sorted(root.glob('*.zip')):
            meta={'file':path.name,'bytes':path.stat().st_size,'sha256':digest(path.read_bytes())}
            try:
                with zipfile.ZipFile(path) as archive:
                    manifest=json.loads(archive.read('observation.json').decode('utf-8-sig'))
                meta.update({'visit':manifest.get('visit'),'specimen':manifest.get('specimen'),
                             'title':manifest.get('title'),
                             'physical_coupon_rotation_deg':manifest.get('physical_coupon_rotation_deg')})
            except (OSError, KeyError, ValueError):
                meta['manifest_error']=True
            inventory.append(meta)
        scale=root/'接液秤原码.csv'
        return panel({'inputs_directory':str(root),'work_card_present':(root/'工卡.md').exists(),
                      'scale_csv_present':scale.exists(),'scale_csv':scale.name if scale.exists() else None,
                      'windows':cuvette_orientation.WINDOW_SPECS,
                      'thresholds':{'min_azimuth_points':cuvette_orientation.MIN_AZIMUTH_POINTS,
                                    'min_common_columns':cuvette_orientation.MIN_COMMON_COLUMNS,
                                    'flow_min_mg_s':1.00},'inventory':inventory})

    @app.post('/api/o05/evaluate')
    def o05_evaluate():
        choice=request.get_json(silent=True) or {}
        root=choice.get('inputs_dir') or str(o05_inputs_root())
        if not isinstance(root,str) or not root.strip():
            raise InputError('Choose the O05 inputs directory.')
        options=choice.get('options')
        if options is not None and not isinstance(options,dict):
            raise InputError('O05 settings must be an object.')
        finding=cuvette_orientation.evaluate_workcard(
            root,select=choice.get('select') or None,
            shift_batch=choice.get('shift_batch') or None,options=options,
            scale_csv=choice.get('scale_csv') or None)
        return panel(finding,200)

    @app.post('/api/o05/save')
    def o05_save():
        choice=object_value(request.get_json(silent=False),'O05 saved finding')
        finding=choice.get('finding')
        if not isinstance(finding,dict) or finding.get('format')!='beadradiance-o05-finding/1':
            raise InputError('Provide the O05 finding document returned by /api/o05/evaluate.')
        stored=cuvette_orientation.save_finding_document(lib.path.parent,finding)
        return panel(stored,201)

    @app.get('/api/o05/findings')
    def o05_findings():
        return panel({'findings':cuvette_orientation.list_finding_documents(lib.path.parent)})

    @app.get('/api/o05/findings/<identity>')
    def o05_finding(identity):
        if not O05_FINDING.fullmatch(identity):
            raise InputError('Choose a valid O05 saved finding.')
        return panel(cuvette_orientation.load_finding_document(lib.path.parent,identity))

    return app


if __name__=='__main__':
    create_app().run(host='0.0.0.0',port=8080,threaded=True)
