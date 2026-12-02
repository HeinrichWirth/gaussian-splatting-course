import {makeLab,el,addButton,addSelect} from './shared.js';
import {projectCamera,projectWorld,residualMetrics,lmStep,calibrationResidual,matVec} from '../calibration-math.js';
import {intrinsicStudy,intrinsicObservations,estimateIntrinsics,poseStudy,poseResidual,stepSettled,heldoutCalibration} from '../calibration-experiments.js';

const f=(v,d=4)=>Number.isFinite(v)?Number(v.toFixed(d)).toString():'—';
let controlId=0;
function lab(host,lang,ru,en,subRu,subEn) {
  const t=(a,b)=>lang==='ru'?a:b,ui=makeLab(host,{lang,title:t(ru,en),subtitle:t(subRu,subEn),tag:t('ОПЫТ','EXPERIMENT')});
  if(!document.querySelector('[data-calibration-css]')) {
    const css=el('link');css.rel='stylesheet';css.href=new URL('./calibration.css',import.meta.url);
    css.dataset.calibrationCss='';document.head.append(css);
  }
  ui.root.classList.add('calibration-lab');ui.t=t;
  ui.message=el('p','calibration-message');ui.message.setAttribute('role','status');ui.footer.append(ui.message);
  return ui;
}
function number(ui,label,value,min,max,step,change) {
  const row=el('div','control'),top=el('div','control-top'),caption=el('label','',label),input=el('input'),range=el('input');
  input.id='calibration-number-'+(++controlId);caption.htmlFor=input.id;
  input.type='number';range.type='range';
  Object.assign(input,{min,max,step,value});Object.assign(range,{min,max,step:'any',value});
  input.setAttribute('aria-label',label);range.setAttribute('aria-label',label);
  let last=value;
  const set=v=>{last=v;input.value=f(v,8);range.value=v;};
  input.oninput=()=>{const v=input.valueAsNumber;if(Number.isFinite(v)&&v>=min&&v<=max){last=v;range.value=v;change(v);}};
  input.onblur=()=>{const v=input.valueAsNumber;if(!Number.isFinite(v)){set(last);return;}const next=Math.max(min,Math.min(max,v));set(next);change(next);};
  range.oninput=()=>{set(+range.value);change(last);};top.append(caption,input);row.append(top,range);ui.controls.append(row);return set;
}
function readout(ui,rows) {
  const table=el('table'),body=el('tbody');
  for(const [name,value] of rows){const tr=el('tr'),th=el('th','',name);th.scope='row';tr.append(th,el('td','',String(value)));body.append(tr);}
  table.append(body);ui.readout.replaceChildren(table);
}
function view(ui,title) {
  const fig=el('figure'),caption=el('figcaption','',title),canvas=el('canvas');canvas.width=640;canvas.height=480;
  canvas.setAttribute('role','img');canvas.setAttribute('aria-label',title);fig.append(caption,canvas);ui.view.append(fig);return canvas;
}
function overlay(canvas,observed,predicted,{image=null,poseIds=[],gain=1,ids=false}={}) {
  const c=canvas.getContext('2d');c.fillStyle='#f5f3eb';c.fillRect(0,0,640,480);
  if(image)c.drawImage(image,0,0,640,480);
  else {c.strokeStyle='#d3d4c7';c.lineWidth=1;for(let x=0;x<=640;x+=80){c.beginPath();c.moveTo(x,0);c.lineTo(x,480);c.stroke();}for(let y=0;y<=480;y+=80){c.beginPath();c.moveTo(0,y);c.lineTo(640,y);c.stroke();}}
  observed.forEach((p,i)=>{
    const q=predicted[i],end=[p[0]+gain*(q[0]-p[0]),p[1]+gain*(q[1]-p[1])];
    c.strokeStyle='#a72a43';c.lineWidth=2;c.beginPath();c.moveTo(...p);c.lineTo(...end);c.stroke();
    c.fillStyle=poseIds.includes(i)?'#f5b946':'#20c69b';c.beginPath();c.arc(...p,4,0,2*Math.PI);c.fill();
    c.strokeStyle='#7544cc';c.lineWidth=2;c.strokeRect(q[0]-4,q[1]-4,8,8);
    if(ids){c.font='18px sans-serif';c.lineWidth=4;c.strokeStyle='#fff';c.strokeText(String(i),p[0]+5,p[1]-6);c.fillStyle='#211c2a';c.fillText(String(i),p[0]+5,p[1]-6);}
  });
}
function legend(ui,extra='') {
  ui.view.append(el('p','calibration-legend',ui.t('● Измерение · □ Предсказание · линия: промах','● Measurement · □ Prediction · line: residual')+(extra?' · '+extra:'')));
}
function metricsRows(ui,metric) {
  return [[ui.t('RMS по точкам, px','Point RMS, px'),f(metric.point_rms_px)],
    [ui.t('Самый большой промах, px','Largest point error, px'),f(metric.max_point_error_px)]];
}
function download(data,name) {const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'})),a=el('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}

export function mountIntrinsics(host,lang,saved={}) {
  const ui=lab(host,lang,'Четыре числа камеры','Four camera numbers','Положения точек известны. Меняются внутренние параметры и ошибка измерений.','Point positions are known. Intrinsics and measurement error can change.');
  const state={k:[...intrinsicStudy.initial],noise:1,subset:'fit',...saved};
  const canvas=view(ui,ui.t('Точки в кадре 640 × 480','Points in a 640 × 480 frame'));legend(ui);
  const sync=state.k.map((v,i)=>number(ui,['fx, px','fy, px','cx, px','cy, px'][i],v,i<2?400:100,i<2?1100:500,.1,n=>{state.k[i]=n;draw();}));
  const noise=number(ui,ui.t('Амплитуда ошибки, px','Error amplitude, px'),state.noise,0,3,.1,n=>{state.noise=n;draw();});
  addSelect(ui.controls,{label:ui.t('Точки','Points'),value:state.subset,options:[{value:'fit',label:ui.t('Пять измерений для подбора','Five fitting measurements')},{value:'test',label:ui.t('Две новые точки','Two new points')}],onChange:v=>{state.subset=v;draw();}});
  addButton(ui.controls,ui.t('Подобрать fx, fy, cx, cy','Fit fx, fy, cx, cy'),()=>{state.k=estimateIntrinsics(state.noise);sync.forEach((s,i)=>s(state.k[i]));draw();});
  addButton(ui.controls,ui.t('Исходные параметры','Initial parameters'),()=>{state.k=[...intrinsicStudy.initial];state.noise=1;noise(1);sync.forEach((s,i)=>s(state.k[i]));draw();});
  function draw(){const test=state.subset==='test',points=test?intrinsicStudy.heldout:intrinsicStudy.points,observed=test?projectCamera(points,intrinsicStudy.truth):intrinsicObservations(state.noise),predicted=projectCamera(points,state.k);
    overlay(canvas,observed,predicted);readout(ui,[...metricsRows(ui,residualMetrics(predicted,observed)),['fx / fy, px',state.k.slice(0,2).map(v=>f(v)).join(' / ')],['cx / cy, px',state.k.slice(2).map(v=>f(v)).join(' / ')],['u₀ / v₀, px',predicted[0].map(v=>f(v)).join(' / ')]]);
    ui.message.textContent=test?ui.t('Эти две точки не участвовали в подборе. Их глубина отличается от глубины первых трёх измерений.','These two points were excluded from fitting. Their depths differ from the first three fitting measurements.'):ui.t('Шум добавляется к измерениям по фиксированной формуле. Истинные параметры используются только для их создания.','A fixed formula adds noise to measurements. True parameters are used only to create those measurements.');}
  draw();return {getState:()=>state,destroy:()=>ui.root.remove()};
}

export function mountPose(host,lang,saved={}) {
  const ui=lab(host,lang,'Положение камеры по точкам','Camera pose from points','Внутренние параметры фиксированы. Шесть чисел определяют поворот и перенос.','Intrinsics are fixed. Six numbers determine rotation and translation.');
  const state={pose:[...poseStudy.initial],damping:1,subset:'fit',...saved};let trace=[];
  const canvas=view(ui,ui.t('Объёмная мишень в кадре','A 3D target in the image'));legend(ui);
  const labels=['rx, °','ry, °','rz, °','tx, m','ty, m','tz, m'];
  const sync=state.pose.map((v,i)=>number(ui,labels[i],v,i<3?-60:i===5?.4:-.5,i<3?60:i===5?3:.5,i<3?.1:.001,n=>{state.pose[i]=n;trace=[];draw();}));
  const setLambda=number(ui,'λ',state.damping,0,1e5,.1,n=>{state.damping=n;});
  addSelect(ui.controls,{label:ui.t('Точки','Points'),value:state.subset,options:[{value:'fit',label:ui.t('Восемь точек подбора','Eight fitting points')},{value:'test',label:ui.t('Три новые точки','Three new points')}],onChange:v=>{state.subset=v;draw();}});
  function step(){try{if(Math.hypot(...poseResidual(state.pose))<1e-8){ui.message.textContent=ui.t('Промах меньше числового допуска.','The residual is below numerical tolerance.');return false;}const s=lmStep(poseResidual,state.pose,poseStudy.scales,state.damping);trace.push(s);state.pose=s.parameters;state.damping=s.next_damping;sync.forEach((set,i)=>set(state.pose[i]));setLambda(state.damping);draw();ui.message.textContent=ui.t('Шаг ','Step ')+trace.length+': '+(s.accepted?ui.t('принят','accepted'):ui.t('отклонён','rejected'))+' · L '+f(s.cost_before)+' → '+f(s.cost_candidate);return !stepSettled(s);}catch(e){ui.message.textContent=ui.t('Система не дала конечного шага. Помогает больший λ или другая начальная поза.','The system did not produce a finite step. A larger λ or another initial pose can help.');}}
  addButton(ui.controls,ui.t('Один шаг LM','One LM step'),step);
  addButton(ui.controls,ui.t('Уточнить позу','Refine pose'),()=>{for(let i=0;i<20;i++)if(!step())break;});
  addButton(ui.controls,ui.t('Исходная поза','Initial pose'),()=>{state.pose=[...poseStudy.initial];state.damping=1;trace=[];sync.forEach((set,i)=>set(state.pose[i]));setLambda(1);ui.message.textContent='';draw();});
  function draw(){const points=state.subset==='fit'?poseStudy.points:poseStudy.heldout,observed=projectWorld(points,poseStudy.intrinsics,poseStudy.truth),predicted=projectWorld(points,poseStudy.intrinsics,state.pose);overlay(canvas,observed,predicted);readout(ui,[...metricsRows(ui,residualMetrics(predicted,observed)),[ui.t('Поворот rx / ry / rz, °','Rotation rx / ry / rz, °'),state.pose.slice(0,3).map(v=>f(v)).join(' / ')],['t, m',state.pose.slice(3).map(v=>f(v)).join(' / ')],[ui.t('Принято шагов','Accepted steps'),trace.filter(s=>s.accepted).length]]);}
  draw();return {getState:()=>state,destroy:()=>ui.root.remove()};
}

export function mountMultiview(host,lang,saved={}) {
  const ui=lab(host,lang,'Четыре кадра определяют камеру','Four views determine a camera','Общие внутренние параметры, дисторсия и отдельная поза каждого снимка уточняются вместе.','Shared intrinsics, distortion and one pose per image are refined together.');
  let study=null,dead=false,running=false,frame=0;const state={view:0,gain:20,parameters:null,damping:1,...saved},trace=[];
  const canvas=view(ui,ui.t('Измерения и проекция модели','Measurements and model projection'));legend(ui,ui.t('жёлтые точки: подбор позы нового кадра','yellow: pose fitting in the new view'));
  ui.message.textContent=ui.t('Загружаются измерения…','Loading measurements…');
  function draw(){if(!study||dead)return;const p=state.parameters;let observed,predicted,metric,poseIds=[];
    if(state.view===4){const test=heldoutCalibration(study,p);observed=study.test_observations;predicted=test.predicted;metric=test.metrics;poseIds=study.test_pose_indices;}
    else {observed=study.observations[state.view];predicted=projectWorld(study.board,p.slice(0,4),p.slice(8+6*state.view,14+6*state.view),p.slice(4,8));metric=residualMetrics(predicted,observed);}
    overlay(canvas,observed,predicted,{poseIds,gain:state.gain});const all=calibrationResidual(p,study.board,study.observations);readout(ui,[...metricsRows(ui,metric),[ui.t('RMS всех 80 обучающих точек, px','RMS of all 80 fitting points, px'),f(Math.hypot(...all)/Math.sqrt(80))],['fx / fy, px',p.slice(0,2).map(v=>f(v)).join(' / ')],['cx / cy, px',p.slice(2,4).map(v=>f(v)).join(' / ')],['k₁ / k₂ / p₁ / p₂',p.slice(4,8).map(v=>f(v,6)).join(' / ')],[ui.t('Увеличение линии промаха','Residual line magnification'),state.gain+'×'],[ui.t('Шагов / принятых','Steps / accepted'),trace.length+' / '+trace.filter(s=>s.accepted).length]]);}
  let updateFields=()=>{};
  function oneStep(){if(!study)return;try{const s=lmStep(p=>calibrationResidual(p,study.board,study.observations),state.parameters,study.scales,state.damping);state.parameters=s.parameters;state.damping=s.next_damping;trace.push(s);updateFields();draw();ui.message.textContent=ui.t('Последний шаг: ','Last step: ')+(s.accepted?ui.t('принят','accepted'):ui.t('отклонён','rejected'))+' · L '+f(s.cost_before)+' → '+f(s.cost_candidate)+' · λ '+f(s.damping,8);if(stepSettled(s)){running=false;ui.message.textContent+=ui.t(' · изменение меньше допуска',' · change below tolerance');}}catch{running=false;ui.message.textContent=ui.t('Шаг не вычислен: начальная камера вырождена. Возврат к исходным параметрам восстанавливает опыт.','No step was computed: the starting camera is degenerate. Initial parameters restore the experiment.');}}
  fetch(new URL('../data/calibration-study.json',import.meta.url)).then(r=>{if(!r.ok)throw Error();return r.json();}).then(data=>{if(dead)return;study=data;if(!Array.isArray(state.parameters)||state.parameters.length!==study.initial.length)state.parameters=[...study.initial];
    addSelect(ui.controls,{label:ui.t('Кадр','View'),value:String(state.view),options:[0,1,2,3,4].map(i=>({value:String(i),label:i===4?ui.t('Пятый: независимая проверка','Fifth: held-out evaluation'):ui.t('Подбор · кадр ','Fit · view ')+(i+1)})),onChange:v=>{state.view=+v;draw();}});
    number(ui,ui.t('Увеличение линии промаха','Residual line magnification'),state.gain,1,100,1,v=>{state.gain=v;draw();});
    const fx=number(ui,'fx, px',state.parameters[0],300,1000,.1,v=>{state.parameters[0]=v;running=false;trace.length=0;draw();});
    const k1=number(ui,'k₁',state.parameters[4],-.5,.3,.001,v=>{state.parameters[4]=v;running=false;trace.length=0;draw();});
    const lam=number(ui,'λ',state.damping,0,1e5,.1,v=>{state.damping=v;});updateFields=()=>{fx(state.parameters[0]);k1(state.parameters[4]);lam(state.damping);};
    addButton(ui.controls,ui.t('Один шаг LM','One LM step'),()=>{running=false;oneStep();});
    addButton(ui.controls,ui.t('35 шагов','35 steps'),()=>{if(running)return;running=true;let remaining=35;const advance=()=>{if(dead||!running)return;oneStep();if(--remaining>0)frame=requestAnimationFrame(advance);else running=false;};frame=requestAnimationFrame(advance);});
    addButton(ui.controls,ui.t('Пауза','Pause'),()=>{running=false;});
    addButton(ui.controls,ui.t('Исходная калибровка','Initial calibration'),()=>{running=false;state.parameters=[...study.initial];state.damping=1;trace.length=0;updateFields();draw();ui.message.textContent=ui.t('Начальная камера вычислена из гомографий без дисторсии.','The initial camera was computed from homographies without distortion.');});
    ui.message.textContent=ui.t('Начальные гомографии вычислены Python из измерений. Каждый шаг уточнения выполняется здесь. Пятый кадр не меняет внутренние параметры: восемь точек определяют только позу, двенадцать других оценивают промах.','Initial homographies were computed from measurements in Python. Every refinement step runs here. The fifth view never changes intrinsics: eight points fit only its pose, twelve other points measure the error.');draw();
  }).catch(()=>{if(!dead)ui.message.textContent=ui.t('Измерения не загрузились.','The measurements could not be loaded.');});
  return {getState:()=>state,destroy:()=>{dead=true;running=false;cancelAnimationFrame(frame);ui.root.remove();}};
}

export function mountPhotographs(host,lang,saved={}) {
  const ui=lab(host,lang,'Проверка на настоящих снимках','Testing on real photographs','Оригинальная серия OpenCV: девять снимков для подбора, два для выбора модели, два для итоговой оценки.','Original OpenCV series: nine fitting images, two model-selection views and two final test views.');
  const state={id:'left13',gain:20,distortion:true,...saved};let report,observations,photo,dead=false,imageSerial=0;
  const canvas=view(ui,ui.t('Измеренные углы и предсказание','Measured corners and prediction'));legend(ui,ui.t('жёлтые: 12 точек для позы','yellow: 12 pose points'));
  function draw(){if(!report||!photo||dead)return;const o=observations.views.find(v=>v.id===state.id),all=[...report.fit_views,...report.selection.views,...report.test.views],v=all.find(v=>v.id===state.id),camera=report.camera,k=[camera.K[0][0],camera.K[1][1],camera.K[0][2],camera.K[1][2]],d=state.distortion?['k1','k2','p1','p2','k3'].map(n=>camera.distortion[n]):[0,0,0,0,0],pose=v.pose.world_to_camera;
    const object=Array.from({length:54},(_,i)=>[i%9,Math.floor(i/9),0]),predicted=projectCamera(object.map(p=>matVec(pose.R,p).map((x,j)=>x+pose.t[j])),k,d),ids=o.role==='fit'?Array.from({length:54},(_,i)=>i):report.score_indices;
    overlay(canvas,o.corners_px,predicted,{image:photo,poseIds:o.role==='fit'?[]:report.pose_indices,gain:state.gain});
    const metric=residualMetrics(ids.map(i=>predicted[i]),ids.map(i=>o.corners_px[i]));
    readout(ui,[[ui.t('Кадр / роль','Image / role'),state.id+' / '+({fit:ui.t('подбор','fit'),selection:ui.t('выбор модели','model selection'),test:ui.t('итоговая оценка','final test')}[o.role])],[ui.t('Точек в оценке','Scored points'),ids.length],...metricsRows(ui,metric),['fx / fy, px',k.slice(0,2).map(v=>f(v)).join(' / ')],['k₁ / k₂ / p₁ / p₂ / k₃',d.map(v=>f(v,6)).join(' / ')],[ui.t('Выбор: pinhole / Brown, px','Selection: pinhole / Brown, px'),report.candidates.map(c=>f(c.selection.metrics.rms_px)).join(' / ')],[ui.t('Итоговые два кадра Brown, px','Final two Brown views, px'),f(report.test.metrics.rms_px)]]);
    ui.message.textContent=state.distortion?ui.t('Линии промаха увеличены в '+state.gain+' раз; сами точки стоят в настоящих пикселях. Итоговые кадры не участвовали ни в подборе внутренних параметров, ни в выборе модели.','Residual lines are enlarged '+state.gain+' times; the points remain at their actual pixels. Final views were excluded from both intrinsic fitting and model selection.'):ui.t('Дисторсия выключена только для диагностики, поза и остальные числа сохранены. Это не заново обученная pinhole-модель.','Distortion is disabled only for diagnosis; pose and all other values remain fixed. This is not a refitted pinhole model.');}
  function loadImage(){const serial=++imageSerial;photo=null;const o=observations.views.find(v=>v.id===state.id),image=new Image();image.onload=()=>{if(serial!==imageSerial||dead)return;photo=image;draw();};image.onerror=()=>{if(!dead)ui.message.textContent=ui.t('Фотография не загрузилась.','The photograph could not be loaded.');};image.src=new URL('../data/calibration-example/'+o.image,import.meta.url);}
  Promise.all(['calibration','observations'].map(name=>fetch(new URL('../data/calibration-example/'+name+'.json',import.meta.url)).then(r=>{if(!r.ok)throw Error();return r.json();}))).then(([r,o])=>{if(dead)return;report=r;observations=o;
    addSelect(ui.controls,{label:ui.t('Снимок','Photograph'),value:state.id,options:o.views.map(v=>({value:v.id,label:v.id+' · '+({fit:ui.t('подбор','fit'),selection:ui.t('выбор','selection'),test:ui.t('проверка','test')}[v.role])})),onChange:v=>{state.id=v;loadImage();}});
    number(ui,ui.t('Увеличение линии промаха','Residual line magnification'),state.gain,1,100,1,v=>{state.gain=v;draw();});
    addSelect(ui.controls,{label:ui.t('Дисторсия','Distortion'),value:String(state.distortion),options:[{value:'true',label:ui.t('Оценённая Brown5','Fitted Brown5')},{value:'false',label:ui.t('Выключена при той же позе','Disabled at the same pose')}],onChange:v=>{state.distortion=v==='true';draw();}});
    addButton(ui.controls,ui.t('Сохранить калибровку JSON','Save calibration JSON'),()=>download(report,'camera-calibration.json'));
    ui.footer.append(el('p','',ui.t('Размер клетки в исходной серии неизвестен: перенос записан в клетках доски. Слева в кадре мало измерений; хорошая средняя ошибка не гарантирует точность на всём сенсоре.','The source square size is unknown: translation is recorded in board squares. Few measurements cover the left side; a small average error does not guarantee accuracy across the sensor.')));loadImage();
  }).catch(()=>{if(!dead)ui.message.textContent=ui.t('Результат калибровки не загрузился.','The calibration result could not be loaded.');});
  return {getState:()=>state,destroy:()=>{dead=true;imageSerial++;ui.root.remove();}};
}
