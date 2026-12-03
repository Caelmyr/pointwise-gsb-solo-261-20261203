"""Native coordinates, measured results and support flags in structured exports."""

from io import StringIO
import csv
import json
import re

import numpy as np

from .geometry import Box, PixelLine, physical_point
from .native import InputError, compact_json, digest, npy_bytes, points, zip_bytes, FAMILIES

_MAX_CSV_PIXELS = 80_000


def _spreadsheet_cell(value):
    if value is None:
        return ""
    if isinstance(value,str):
        literal = value.lstrip()
        # Prevent imported labels and notes from being executed by spreadsheet
        # applications. Signed serialized numbers should remain numeric.
        if literal[:1] in {"=","@","+","-"}:
            if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?",literal):
                return "'"+value
    return value


def _write_row(writer, values):
    writer.writerow([_spreadsheet_cell(value) for value in values])


def csv_table(columns, records):
    target = StringIO(newline="")
    writer = csv.writer(target)
    _write_row(writer,columns)
    for row in records:
        _write_row(writer,row)
    return target.getvalue().encode("utf-8")


def _compact_number(number):
    return None if number is None else f"{number:.10g}"


def _scalar(value):
    if value is None or isinstance(value,(str,int,float,bool)):
        return value
    if isinstance(value,(list,dict)):
        return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"))
    return str(value)


def _key_rows(value, chain=()):
    if isinstance(value,dict):
        for name,element in value.items():
            yield from _key_rows(element,chain+(name,))
    elif not isinstance(value,list):
        yield ".".join(chain),_scalar(value)
    elif not any(isinstance(item,(dict,list)) for item in value):
        yield ".".join(chain),_scalar(value)


def domain_csv(analysis):
    """Keep the real original identifiers with each numeric or diagnostic table."""
    output=StringIO(newline="")
    writer=csv.writer(output)
    summary=analysis.summary
    _write_row(writer,["operation","column","value"])
    for name,value in _key_rows(summary):
        if name.split(".")[0]!="recipe":
            _write_row(writer,[analysis.operation,name,value])
    for group,data in summary.items():
        if not isinstance(data,list) or not data or not all(isinstance(item,dict) for item in data):
            continue
        columns=list(dict.fromkeys(column for row in data for column in row))
        writer.writerow([])
        _write_row(writer,[group,*columns])
        for row in data:
            _write_row(writer,[group,*(_scalar(row.get(key)) for key in columns)])
    return output.getvalue().encode("utf-8-sig")


def _checksum_pair(a,b):
    if a.identity != b.identity:
        return {"layer":a.identity,"pass":False,"difference":"layer identities disagree"}
    if a.values.shape != b.values.shape:
        return {"layer":a.identity,"pass":False,"difference":"image grids disagree"}
    if not np.array_equal(a.flags,b.flags):
        return {"layer":a.identity,"pass":False,"difference":"independent support flags disagree"}
    keep = a.valid
    if not np.allclose(a.values[keep],b.values[keep],rtol=0,atol=1e-12):
        return {"layer":a.identity,"pass":False,"difference":"valid result values disagree",
                "max_abs":float(np.max(np.abs(a.values[keep]-b.values[keep])))}
    return {"layer":a.identity,"pass":True,"compared_pixels":int(keep.sum()),
            "max_abs":float(np.max(np.abs(a.values[keep]-b.values[keep]))) if np.any(keep) else None}


def replay_check(frozen,current):
    same_id = (frozen.operation == current.operation and frozen.version == current.version
               and frozen.input_hashes == current.input_hashes and frozen.options == current.options)
    same_summary = compact_json(frozen.summary) == compact_json(current.summary)
    same_count = len(frozen.layers) == len(current.layers)
    layers = [_checksum_pair(prior,new) for prior,new in zip(frozen.layers,current.layers)] if same_count else []
    return {"ok":same_id and same_summary and same_count and all(row["pass"] for row in layers),
            "same_engine_recipe":same_id,"same_report":same_summary,
            "same_layer_count":same_count,"layers":layers}


def layer_pixels(layer, region=None):
    box = Box.parse(region,layer.values.shape)
    if box.pixel_count>_MAX_CSV_PIXELS:
        raise InputError("Export a selected result region with at most 80,000 numerical cells.")
    def rows():
        for row in range(box.top,box.bottom):
            for column in range(box.left,box.right):
                point = layer.point(column,row)
                yield [column,row,_compact_number(point["value"]),point["unit"],point["flags"],
                       " / ".join(point["reasons"])]
    return csv_table(["column","row","value","unit","support_code","unavailable_reasons"],rows())


def layer_profile(layer,start,end,distance_mm=None):
    line = PixelLine.from_options(start,end,layer.values.shape)
    dist = 1. if distance_mm is None else distance_mm
    coordinate_unit = "result pixels" if distance_mm is None else "mm"
    rows = []
    for point,distance in zip(line.cells(),line.distances(dist)):
        column,row = point
        value = layer.point(column,row)
        rows.append({"column":column,"row":row,"distance":float(distance),
                     "distance_unit":coordinate_unit,"reading":value})
    return {"from":list(line.start),"to":list(line.end),"length":line.length_mm(dist),
            "length_unit":coordinate_unit,"rows":rows}


def native_point(capture,family,index,coordinates):
    array,allowed=capture.frame(index,family)
    x,y=points(coordinates,array.shape,'Original detector pixel')
    row=capture.frame_records(family)[index]
    present=bool(allowed[y,x])
    if family in ('pupil','pupil-dark'):
        physical=float(capture.arrays['pupil-angle-deg'][x])
        if capture.pupil_geometry:
            point=capture.pupil_geometry.grid_point(x,y,physical)
        else:
            point={'physical_theta_deg':physical,'native_pupil_sector':y,'column':x,'row':y}
    else:
        point=physical_point(capture,x,y)
    return point|{'original_support':present,'index':index,'native_adu':int(array[y,x]) if present else None,
                  'family':family,'clock':row,'source_sha256':capture.input_hash,'coordinate_basis':'physical scattering angles'}


def trajectory(capture,family,coordinates):
    if family not in FAMILIES or family not in capture.arrays:
        raise InputError('This capture has no requested original exposure family.')
    items=[native_point(capture,family,i,coordinates) for i in range(len(capture.arrays[family]))]
    return {'family':family,'native_capture':capture.input_hash,'frames':items}


def trajectory_csv(trace):
    names=('index','id','time_s','native_adu','original_support','source_sha256','physical_theta_deg','azimuth_deg')
    rows=[]
    for item in trace['frames']:
        frame=item['clock']
        rows.append((item['index'],frame['id'],frame.get('observed_clock_s',frame.get('clock_s')),item['native_adu'],item['original_support'],
                     item['source_sha256'],item.get('physical_theta_deg'),item.get('physical_azimuth_deg')))
    return csv_table(names,rows)


def patch_packet(capture,family,index,coordinates,radius):
    raw,support=capture.frame(index,family)
    x,y=points(coordinates,raw.shape,'Centre of the original detector region')
    left=max(0,x-radius)
    top=max(0,y-radius)
    right=min(raw.shape[1],x+radius+1)
    bottom=min(raw.shape[0],y+radius+1)
    grid=np.s_[top:bottom,left:right]
    members={'counts.npy':npy_bytes(raw[grid]),'mask.npy':npy_bytes(support[grid])}
    about={'original_point':native_point(capture,family,index,[x,y]),'box_ltrb':[left,top,right,bottom],
           'scattered_optics':capture.optics.public(),'original_array_sha256':digest(npy_bytes(raw)),
           'array_members':[{'path':key,'sha256':digest(val)} for key,val in members.items()]}
    return zip_bytes(members|{'native-region.json':compact_json(about)})
