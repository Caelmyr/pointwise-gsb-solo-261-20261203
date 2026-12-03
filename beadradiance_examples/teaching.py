"""Independently generated images for sealed inert bead optical teaching cells."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from beadradiance import mie
from beadradiance.native import InputError, build_capture

H,W=30,184
Y,X=np.indices((H,W),dtype=float)
MEDIUM=1.333
INDEX=1.59
ANGLE=np.linspace(0,1,W)
THETA=3.+150.*ANGLE+5.*ANGLE**2
REFERENCE=(('s-532',.532,'s',False),('p-532',.532,'p',False),('s-633',.633,'s',True),('p-450',.450,'p',False))
APERTURE=np.linspace(.0047,2.4,256)
PUPIL_H=42


@dataclass(frozen=True)
class Scene:
    key: str
    title: str
    specimen: str
    seed: int
    classes: tuple
    path: float=1.
    glare: float=0.
    mask_shift: int=0
    anisotropy: float=0.
    multiply: float=0.
    measured_iris: float=.341
    dispersion_b_um2: float=0.


MONO=((14.,1.59,.00028615),)
SCENES={row.key:row for row in (
    Scene('mono-beads','Clear-cell bead · angular calibration','inert-a',291,MONO),
    Scene('clean-return','Same clear cell · independent clean mount','inert-a',339,MONO,mask_shift=3),
    Scene('glow-return','Same clear cell · independent holder glare','inert-a',391,MONO,glare=.009,mask_shift=6),
    Scene('hdr-beads','Bead detector · independent low and high exposure','inert-a',401,MONO,mask_shift=2),
    Scene('spread-beads','Inert beads · measured radii distribution','inert-g',433,((11.25,1.59,.000015),(12.55,1.59,.000062),(14.,1.59,.000132),(15.6,1.59,.000061),(17.45,1.59,.000015))),
    Scene('wide-pupil','Same clear cell · wide mounted pupil','inert-a',419,MONO,measured_iris=.86),
    Scene('bimodal','Two inert bead populations','inert-b',441,((2.8,1.59,.00092),(14.,1.59,.00022))),
    Scene('bimodal-dilution','Separately diluted two-population cell','inert-b',467,((2.8,1.59,.00046),(14.,1.59,.00011)),mask_shift=4),
    Scene('oriented-flakes','Angular witness · non-spherical anisotropy','inert-c',487,((9.,1.59,.00052),),anisotropy=.42),
    Scene('oriented-rotated','Independent rotated anisotropic witness','inert-c',509,((9.,1.59,.00052),),anisotropy=-.37,mask_shift=4),
    Scene('short-cell','Independent short transmission cell','inert-d',543,((8.,1.59,.00049),),path=.7,mask_shift=3),
    Scene('thick-cell','Independent longer scattering cell','inert-d',581,((8.,1.59,.00049),),path=2.1,multiply=.115,mask_shift=7),
    Scene('index-contrast','Same-size different-index optical bead','inert-e',611,((7.2,1.535,.00043),)),
    Scene('dispersive-beads','Independent dispersive reference spheres','inert-i',625,((7.,1.505,.00041),),dispersion_b_um2=.022),
    Scene('absorbing-beads','Independent absorbing bead material','inert-f',631,((5.0,1.59+.018j,.00135),)),
    Scene('offset-pupil','Measured offset pupil · two independent beam modes','inert-h',677,MONO,measured_iris=.27),
    Scene('offset-clean','Same offset pupil · independent clean receiving frame','inert-h',701,MONO,measured_iris=.27),
    Scene('offset-glare','Same offset pupil · independently moved edge luminescence','inert-h',733,MONO,measured_iris=.27),
    Scene('angle-mask','Bead original · independent angle-mask gaps','inert-a',651,MONO,mask_shift=9),
)}


def samples():
    return [{'id':one.key,'title':one.title,'specimen':one.specimen,'origin':'Synthetic inert cuvette acquisition'} for one in SCENES.values()]


def _mask(shape,holes):
    value=np.ones(shape,dtype=bool)
    for window in holes:
        value[window]=False
    return value


def _render(scene):
    rng=np.random.default_rng(scene.seed)
    monitor_rng=np.random.default_rng(1856+scene.seed)
    geometry_rng=np.random.default_rng(1322+scene.seed)
    responsivity=1.+.075*np.sin(Y/5)+.045*np.cos(X/17)
    native_dark=53.+4*np.sin(X/23)+1.6*np.cos(Y/4)
    register=18_800.*np.where(THETA<10.,.055,np.where(THETA<28.,.30,1.))
    raw={key:[] for key in ('scatter','dark','flat','empty','incident')}
    support={key:[] for key in raw}
    for sensor in range(8):
        raw['dark'].append(rng.poisson(native_dark))
        raw['flat'].append(rng.poisson(native_dark+(21200+195*sensor)*responsivity))
        support['dark'].append(_mask((H,W),[]))
        support['flat'].append(_mask((H,W),[np.s_[2:4,5:7]]))
    states=[]
    azimuth=2.*np.pi*(Y+.5)/H
    fore=.74+.26*np.cos(np.deg2rad(THETA))**2
    ray=THETA[None,:]
    source_states=REFERENCE+(('s-532-high',.532,'s',False),) if scene.key=='hdr-beads' else REFERENCE
    for i,(label,wavelength,polar,held) in enumerate(source_states):
        model=[mie.model(d,wavelength,index+scene.dispersion_b_um2/wavelength**2,MEDIUM,THETA) for d,index,_ in scene.classes]
        physical=np.sum(np.stack([p.branch(polar)*spec[2] for spec,p in zip(scene.classes,model)]),axis=0)*scene.path
        observed=physical[None,:]*(1.+scene.anisotropy*np.cos(2*azimuth+.4)*np.sin(np.deg2rad(ray))**2)
        if scene.multiply:
            active=float(np.trapezoid(physical*np.sin(np.deg2rad(THETA)),np.deg2rad(THETA)))
            observed=observed*(1.-scene.multiply)+scene.multiply*active*fore[None,:]
        incident=register[None,:]*responsivity*(1.+.018*i)*np.broadcast_to(1.+.03*np.cos(Y/7),(H,W))
        empty_relative=.00055+.0017*np.exp(-.5*((THETA-10.)/5.)**2)
        recorded=monitor_rng.poisson(native_dark+incident)
        exposure=15.5 if label.endswith('-high') else 4.5
        background=native_dark+incident*exposure*empty_relative[None,:]
        empty=monitor_rng.poisson(background)
        image=rng.poisson(background+incident*exposure*observed)
        raw['incident'].append(recorded)
        raw['empty'].append(empty)
        raw['scatter'].append(np.minimum(image,65535))
        support['incident'].append(_mask((H,W),[np.s_[0:2,90:95]]))
        support['empty'].append(_mask((H,W),[np.s_[1:4,16:19]]))
        mask=_mask((H,W),[np.s_[2+scene.mask_shift:5+scene.mask_shift,46:54],np.s_[23:25,107:115]])
        if scene.key=='angle-mask':
            mask[1:29,115:132]=False
        support['scatter'].append(mask)
        states.append({'id':label,'wavelength_um':wavelength,'polarization':polar,
                       'path_mm':scene.path,'clock_s':.030+i*.091+geometry_rng.normal(0,.003),'incident_frame':i,'empty_frame':i,
                       'relative_exposure':exposure,'independent':held})
    sources={name:np.stack(rows).astype(np.uint16) for name,rows in raw.items()}
    masks={name+'_mask':np.stack(rows) for name,rows in support.items()}
    mark=[]
    for k,col in enumerate((0,24,51,72,109,133,162,W-1)):
        held=col in (51,133)
        nudge=geometry_rng.normal(0.,.028)
        mark.append({'id':f'angle-marker-{k+1}','column':col,'angle_deg':float(THETA[col]+nudge),
                     'angle_sd_deg':.04,'held':held})
    return sources|masks,states,mark


def _pupil(scene):
    rng=np.random.default_rng(scene.seed+10000)
    witness_rng=np.random.default_rng(scene.seed+27700)
    edges=np.r_[0.,APERTURE]
    extinction=0.
    radius=[]
    for d,n,mass in scene.classes:
        p,sphere=mie.total_angular(d,.532,n+scene.dispersion_b_um2/.532**2,MEDIUM,edges)
        extinction+=mass*sphere.extinction_um2*scene.path
        radius.append(np.diff(p)*mass*scene.path*.868)
    isolated=np.sum(np.stack(radius),axis=0)
    direct=np.diff(1.-np.exp(-edges**2/(2*.22**2)))
    glow=scene.glare*np.diff(1.-np.exp(-edges**2/(2*.18**2)))
    kernel=np.stack((direct,np.exp(-extinction)*direct+isolated+glow,np.exp(-extinction)*direct,isolated,glow))
    gain=2.6e6
    noise=49.+5*np.cos(APERTURE/2)[None,:]+2*np.sin(np.arange(PUPIL_H)[:,None]/8)
    sample=np.minimum(rng.poisson(noise+gain*kernel[:,None,:]/PUPIL_H),65535).astype(np.uint16)
    dark=witness_rng.poisson(np.broadcast_to(noise,(9,*noise.shape))).astype(np.uint16)
    selected=_mask(sample.shape,[np.s_[:,4:6,211:227]])
    raw={'pupil':sample,'pupil_mask':selected,'pupil-dark':dark,'pupil-dark_mask':np.ones(dark.shape,dtype=bool),
         'pupil-angle-deg':APERTURE.copy()}
    roles=('blank','assembled','ballistic','sample-scatter','holder-glow')
    meta=[{'id':f'pupil-{role}','role':role,'incident_equivalent_adu':float(gain*(1.+witness_rng.normal(0.,.00012))),
           'clock_s':float(.85+.05*i+.01*witness_rng.uniform()),'physical_iris_deg':scene.measured_iris if role=='assembled' else None}
           for i,role in enumerate(roles)]
    return raw,meta


def _offset_pupil(scene):
    # Each original is an independently sampled polar receiving plane. Source
    # directions and bench geometry are separate from the blocked-light camera.
    rng=np.random.default_rng(scene.seed+22901)
    monitor_rng=np.random.default_rng(scene.seed+25340)
    theta=np.linspace(.0045,1.2,244)
    phi=2.*np.pi*(np.arange(48,dtype=float)+.5)/48
    u=np.cos(phi)[:,None]*theta[None,:]
    v=np.sin(phi)[:,None]*theta[None,:]
    area=theta[None,:]*np.gradient(theta)[None,:]*(2.*np.pi/len(phi))
    def isolated(x,y,s):
        image=np.exp(-.5*((u-x)**2+(v-y)**2)/s**2)*area
        return image/np.sum(image)
    beams=(isolated(-.30,0.,.062),isolated(.30,0.,.062))
    calibrated_radius=np.hypot(u-.30,v)
    curved=mie.model(14.,.532,1.59,MEDIUM,calibrated_radius).branch('unpolarized')*area
    # Global excitation depth and focal-plane clipping are independently measured.
    uncaptured=np.deg2rad(1.)**2; rates=curved*.00024*uncaptured
    glow_center=.30 if scene.key=='offset-glare' else -.30
    blocked=.0132*isolated(glow_center,0.,.045)
    power=np.stack((*beams,np.exp(-.097)*beams[1]+rates+blocked,np.exp(-.097)*beams[1],rates,blocked))
    codes=('pupil-blank-left','pupil-blank-right','pupil-assembled-right','pupil-ballistic-right','pupil-sample-scatter','pupil-holder-glow')
    roles=('blank','blank','assembled','ballistic','sample-scatter','holder-glow')
    scale=2.7e6
    dark=59.+3*np.cos(phi)[:,None]+1.2*np.sin(theta)[None,:]
    raw=rng.poisson(dark+power*scale)
    if raw.max()>=65490:
        raise RuntimeError('The independent offset pupil teaching exposure should not clip.')
    sample=raw.astype(np.uint16)
    observations=monitor_rng.poisson(np.broadcast_to(dark,(12,*dark.shape))).astype(np.uint16)
    none=np.ones(sample.shape,dtype=bool)
    none[...,225:229]=False
    log=[{'id':code,'role':role,'physical_iris_deg':.27 if role=='assembled' else None,
          'incident_equivalent_adu':float(scale*(1.+monitor_rng.normal(0.,.00009))),
          'clock_s':float(.91+.054*i+monitor_rng.normal(0.,.002))} for i,(code,role) in enumerate(zip(codes,roles))]
    geometry={'observed_polar_azimuth_deg':np.rad2deg(phi).tolist(),'axis_witness_report':'Independent original angular pin calibration',
      'physically_supported_slider_centers_deg':[-.43,.43],'actual_circular_aperture_radius_deg':.27,
      'first_blank_monitor_separate':codes[0],'second_blank_monitor_separate':codes[1],
      'observed_physical_input_axis_x_deg':[-.30,.30],'azimuth_zero_direction_is_original_positive_x':True,
      'mounted_actual_center_angle_deg':[.30,0.] if scene.key!='offset-pupil' else None}
    return {'pupil':sample,'pupil_mask':none,'pupil-dark':observations,'pupil-dark_mask':np.ones(observations.shape,dtype=bool),
            'pupil-angle-deg':theta},log,geometry


@lru_cache(maxsize=3)
def capture_bytes(key):
    if key not in SCENES:
        raise InputError('Choose an available synthetic inert optical cuvette.')
    scene=SCENES[key]
    frame,states,marks=_render(scene)
    close,monitor,position=_offset_pupil(scene) if scene.key.startswith('offset-') else (*_pupil(scene),None)
    header={'title':scene.title,'kind':'Synthetic inert cuvette acquisition','specimen':scene.specimen,'visit':scene.key,
            'source_note':'Independently drawn CCD angles, polarized optical power, incident and dark references and separate direct pupil. Procedural inert liquid-cell demonstration.',
            'scattering_states':states,'angular_marks':marks,'pupil_frames':monitor,'optics':{
              'medium_index':MEDIUM,'reference_particle_index':INDEX,'angular_start_deg':2.4,'angular_end_deg':159.,
              'scattering_radiance_scale':1.,'reference_wavelength_um':.532,'azimuth_zero_deg':0.,
              'azimuth_span_deg':360.,'sample_volume_mm3':1.25*scene.path}}
    if position is not None:
        header['independent_receiving_polar_geometry']=position
    return build_capture(header,frame|close)
