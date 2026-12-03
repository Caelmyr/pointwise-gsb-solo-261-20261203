const $ = id => document.getElementById(id);
const memo = {list:null, acquisition:null, measured:null, originalSite:null, measuredSite:null};

function status(message,invalid=false){ $('status').textContent=message; $('status').classList.toggle('invalid',invalid); }
async function api(path, options){
  const r=await fetch(path,options);
  const answer=await r.json();
  if(!r.ok) throw new Error(answer.error || `Request returned ${r.status}`);
  return answer;
}
function post(payload){return {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)};}
function upload(file){const d=new FormData(); d.append('file',file); return {method:'POST',body:d};}
function option(value,text){return new Option(text,value);}
function fill(select, options, value=select.value){
  select.replaceChildren(...options.map(item=>option(item[0],item[1])));
  if([...select.options].some(item=>item.value===value)) select.value=value;
}
function link(id,path){const e=$(id); if(path)e.href=path; else e.removeAttribute('href');}
function numerical(value){return value===null || value===undefined ? '—' : typeof value==='number' ? new Intl.NumberFormat('en',{maximumSignificantDigits:6}).format(value):String(value);}
function operation(){return memo.list.operations.find(o=>o.id===$('operation').value);}
function syncMethod(){
  const selected=operation();
  $('methodHelp').textContent=selected?.help || '';
  $('independent').disabled=selected?.independent_capture==='unused';
  $('independent').required=selected?.independent_capture==='required';
}
async function catalog(){
  memo.list=await api('/api/library');
  fill($('sample'),memo.list.examples.map(s=>[s.id,s.title]));
  fill($('operation'),memo.list.operations.map(s=>[s.id,s.title]),$('operation').value||'radiance');
  fill($('primary'),memo.list.captures.map(s=>[s.id,s.title]),memo.acquisition?.id||$('primary').value);
  fill($('independent'),[['','No independent original'],...memo.list.captures.map(s=>[s.id,s.title])]);
  fill($('saved'),memo.list.saved.length?memo.list.saved.map(s=>[s.id,s.label]):[['','No saved findings']]);
  $('reopen').disabled=!$('saved').value;
  $('measure').disabled=!memo.list.captures.length;
  syncMethod();
}
function nativePath(){return `/api/captures/${memo.acquisition.id}`;}
function resultPath(){return `/api/results/${memo.measured.id}`;}
function chooseState(){return memo.acquisition?.states.find(x=>x.id===$('state').value);}
function pointQuery(s){return s?`&column=${s.x}&row=${s.y}`:'';}
function frameQuery(){return `family=${encodeURIComponent($('family').value)}&frame=${encodeURIComponent($('frame').value||0)}`;}
function updateNativeLinks(){
  if(!memo.acquisition)return;
  const base=nativePath();
  const fallback={x:Math.floor(memo.acquisition.w/2),y:Math.floor(memo.acquisition.h/2)};
  const q=`${frameQuery()}${pointQuery(memo.originalSite||fallback)}`;
  link('originalZip',base+'/original');
  link('cameraSequence',base+'/camera-sequence.zip');
  
  link('nativeTrace',`${base}/sequence.csv?${q}`);
  link('nativeCutout',`${base}/region.zip?${q}`);
}
function selectFrame(preferred){
  const frameRows=memo.acquisition.families[$('family').value]||[];
  const target=chooseState();
  const matching=frameRows.filter(m=>m.id===target?.id);
  const list=matching.length?matching:frameRows;
  fill($('frame'),list.map(m=>[String(m.index),`${m.id}${m.observed_clock_s!==undefined?` · ${m.observed_clock_s.toFixed(3)} s`:m.clock_s!==undefined?` · ${m.clock_s.toFixed(3)} s`:``}`]),preferred);
  renderNative();
}
function renderNative(){
  if(!memo.acquisition)return;
  const f=memo.acquisition.families[$('family').value]?.find(m=>m.index===Number($('frame').value));
  if(!f)return;
  $('frameClock').textContent=`${f.id}${f.observed_clock_s!==undefined?` · ${f.observed_clock_s.toFixed(3)} s`:f.clock_s!==undefined?` · ${f.clock_s.toFixed(3)} s`:``}${f.relative_exposure!==undefined?` · ${f.relative_exposure}× exposure`:``}`;
  $('emptyNative').hidden=true;
  $('nativeImage').hidden=false;
  $('nativeImage').parentElement.classList.add('ready');
  $('nativeImage').src=`${nativePath()}/preview.png?${frameQuery()}&show_mask=${$('mask').checked?1:0}`;
  $('nativePin').hidden=true;
  $('nativePoint').textContent='Click a pixel to read the original code and sample coordinates.';
  memo.originalSite=null;
  updateNativeLinks();
}
async function source(key, preferredState){
  if(!key)return;
  const before=memo.acquisition?.id;
  memo.acquisition=await api(`/api/captures/${key}`);
  $('primary').value=key;
  $('provenance').textContent=`${memo.acquisition.title} · ${memo.acquisition.kind}`;
  fill($('state'),memo.acquisition.states.map(s=>[s.id,`${Math.round(s.wavelength_um*1000)} nm · ${s.polarization} · ${s.actual_path_mm} mm${s.independent_verification?' · held':''}`]),preferredState??(key===before?$('state').value:''));
  fill($('family'),Object.keys(memo.acquisition.families).map(name=>[name,name[0].toUpperCase()+name.slice(1)]),'scatter');
  selectFrame('');
  status('Native acquisition opened.');
}
async function loadExample(){
  $('openSample').disabled=true;
  try{const found=await api('/api/samples',post({id:$('sample').value})); await catalog(); await source(found.id);}
  finally{$('openSample').disabled=false;}
}
function renderLayer(){
  const v=memo.measured?.result.layers.find(q=>q.id===$('layer').value);
  if(!v)return;
  $('resultImage').alt=v.title;
  $('emptyResult').hidden=true;
  $('resultImage').hidden=false;
  $('resultImage').parentElement.classList.add('ready');
  $('resultImage').src=`${resultPath()}/image/${v.id}`;
  $('resultPin').hidden=true;
  $('resultPoint').textContent='Click a measured pixel to read its value and actual support.';
  $('min').textContent=numerical(v.display_min);
  $('max').textContent=`${numerical(v.display_max)} ${v.unit}`;
  const palette={phase:'#ee7c63,#e1c468,#70c698,#5aa6de,#9378df,#ee7c63',magnitude:'#101026,#3e2874,#a8457f,#f18e5e,#ffe2a2',diverging:'#0d6990,#41b9cf,#e0edf2,#ed8f6c,#a32e50',gray:'#0d131f,#454f65,#98a6be,#eff4fa'};
  $('legendTrack').style.background=`linear-gradient(90deg,${palette[v.palette]||'#101626,#293c6b,#49709b,#74babf,#d8f4da'})`;
  link('resultCSV',`${resultPath()}/pixels/${v.id}.csv`);
}
function showResult(packet){
  memo.measured=packet;
  const core=packet.result.summary;
  $('resultName').textContent=core.measurement_title;
  $('receiptName').textContent=`${core.measurement_title} · ${memo.acquisition.title}`;
  fill($('layer'),packet.result.layers.map(t=>[t.id,t.title]),'');
  const chosen=packet.result.layers[0];
  const metric=core.primary_metric;
  const data=[[metric.label,`${numerical(metric.value)} ${metric.value===null?'':metric.unit}`],['Original sites supported',`${numerical(chosen.pixels_supported)} px`],['Layer median',`${numerical(chosen.statistics.median)} ${chosen.unit}`]];
  $('metrics').replaceChildren(...data.map(([label,value])=>{const m=document.createElement('div');m.className='metric';const first=document.createElement('strong');first.textContent=value;const title=document.createElement('span');title.textContent=label;m.append(first,title);return m;}));
  $('details').textContent=JSON.stringify(core,null,2);
  $('reproduce').disabled=false;
  $('save').disabled=packet.status==='saved';
  $('evidenceZip').setAttribute('aria-disabled',String(packet.status!=='saved'));
  link('domainCSV',resultPath()+'/report.csv');
  link('analysisZip',resultPath()+'/analysis.zip');
  link('evidenceZip',packet.status==='saved'?resultPath()+'/evidence.zip':null);
  renderLayer();
}
async function measure(){
  const selected=operation();
  const witness=$('independent').value;
  if(selected.independent_capture==='required'&&!witness)throw new Error('Choose the independent original before measuring this return.');
  const settings=JSON.parse($('settings').value);
  const values={state:$('state').value};
  if(memo.originalSite&&(selected.id==='original'||($('family').value!=='pupil'&&$('family').value!=='pupil-dark'))) values.point=[memo.originalSite.x,memo.originalSite.y];
  if(selected.id==='original'){values.raw_family=$('family').value;values.raw_index=Number($('frame').value);}
  Object.assign(values,settings);
  const packet=await api('/api/measure',post({operation:selected.id,capture_id:memo.acquisition.id,repeat_capture_id:witness||null,options:values}));
  showResult(packet);status('Measurement ready.');
}
async function reopen(id){
  if(!id)return;
  const packet=await api(`/api/results/${id}`);
  $('operation').value=packet.operation;syncMethod();
  $('independent').value=packet.repeat_capture_id||'';
  await source(packet.capture_id,packet.options.state);
  const settings={...packet.options}; delete settings.state;
  $('settings').value=JSON.stringify(settings,null,2);
  showResult(packet);status('Reopened stored optical finding.');
}
function pixelAt(ev,w,h){const r=ev.currentTarget.getBoundingClientRect();return {x:Math.max(0,Math.min(w-1,Math.floor((ev.clientX-r.left)*w/r.width))),y:Math.max(0,Math.min(h-1,Math.floor((ev.clientY-r.top)*h/r.height)))};}
function pin(id,p,w,h){const dot=$(id);dot.hidden=false;dot.style.left=`${(p.x+.5)*100/w}%`;dot.style.top=`${(p.y+.5)*100/h}%`;}
async function samplePixel(ev){
  const w=$('nativeImage').naturalWidth, h=$('nativeImage').naturalHeight;
  const point=pixelAt(ev,w,h);
  const q=await api(`${nativePath()}/point?${frameQuery()}${pointQuery(point)}`);
  memo.originalSite=point;
  pin('nativePin',point,w,h);
  $('nativePoint').textContent=`(${point.x}, ${point.y}) · ${q.native_adu===null?'unobserved':`${numerical(q.native_adu)} ADU`} · θ ${numerical(q.physical_theta_deg)}° · ${q.physical_azimuth_deg===undefined?`sector ${q.native_pupil_sector}`:`φ ${numerical(q.physical_azimuth_deg)}°`}`;
  updateNativeLinks();
}
async function measuredPixel(ev){
  const layer=memo.measured.result.layers.find(x=>x.id===$('layer').value);
  const p=pixelAt(ev,layer.width,layer.height);
  const q=await api(`${resultPath()}/point/${layer.id}?column=${p.x}&row=${p.y}`);
  pin('resultPin',p,layer.width,layer.height);
  $('resultPoint').textContent=`(${p.x}, ${p.y}) · ${q.value===null?q.reasons.join(' · '):`${numerical(q.value)} ${q.unit}`}`;
}
function run(action){return async ev=>{try{await action(ev);}catch(error){status(error.message,true);}};}
$('openSample').onclick=run(loadExample);
$('primary').onchange=run(()=>source($('primary').value));
$('state').onchange=()=>selectFrame('');
$('family').onchange=()=>selectFrame('');
$('frame').onchange=renderNative;
$('operation').onchange=syncMethod;
$('mask').onchange=renderNative;
$('layer').onchange=renderLayer;
$('nativeImage').onclick=run(samplePixel);
$('resultImage').onclick=run(measuredPixel);
$('measure').onclick=run(async()=>{$('measure').disabled=true;status('Measuring the selected optical state…');try{await measure();}finally{$('measure').disabled=false;}});
$('nativeFile').onchange=run(async()=>{const result=await api('/api/captures',upload($('nativeFile').files[0]));await catalog();await source(result.id);$('nativeFile').value='';});
$('cameraFile').onchange=run(async()=>{const result=await api('/api/camera-sequence',upload($('cameraFile').files[0]));await catalog();await source(result.id);$('cameraFile').value='';});
$('reopen').onclick=run(()=>reopen($('saved').value));
$('save').onclick=run(async()=>{const label=memo.measured.result.summary.measurement_title+' · '+memo.acquisition.visit;const p=await api(resultPath()+'/save',post({label}));showResult({...memo.measured,...p});await catalog();$('saved').value=p.id;status('Saved optical finding.');});
$('reproduce').onclick=run(async()=>{const p=await api(resultPath()+'/reproduce',post({}));status(p.ok?'Reproduced the same numerical image and evidence.':'Reproduction differed from the stored result.',!p.ok);});
$('evidenceFile').onchange=()=>{$('restore').disabled=!$('evidenceFile').files.length;};
$('restore').onclick=run(async()=>{const p=await api('/api/exchange/restore',upload($('evidenceFile').files[0]));await catalog();$('saved').value=p.id;await reopen(p.id);$('evidenceFile').value='';$('restore').disabled=true;status('Verified and restored independent evidence.');});
run(async()=>{await catalog();if(memo.list.captures.length)await source(memo.list.captures[0].id);else await loadExample();})();
