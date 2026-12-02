import {makeLab,el,addSelect} from './shared.js';
import * as g from '../render-geometry.js';
const colors=['#d97c42','#278c74','#7653bd'],blue='#4664d9',ink='#283e53';
const f=(x,n=4)=>Number.isFinite(x)?Number(x.toFixed(n)).toString():'—';
const mv=(a,v)=>a.map(row=>row.reduce((sum,x,i)=>sum+x*v[i],0));
const transpose=a=>a[0].map((_,i)=>a.map(row=>row[i]));
let serial=0;
function setup(host,lang,title,subtitle){
  const t=(ru,en)=>lang==='en'?en:ru,ui=makeLab(host,{lang,title:t(...title),subtitle:t(...subtitle),tag:t('ОПЫТ','EXPERIMENT')});
  if(!document.querySelector('[data-render-geometry-css]')){const css=el('link');css.rel='stylesheet';css.href=new URL('./render-geometry.css',import.meta.url);css.dataset.renderGeometryCss='';document.head.append(css);}
  ui.root.classList.add('render-geometry-lab');ui.t=t;ui.message=el('p','render-geometry-message');ui.message.setAttribute('role','status');ui.footer.append(ui.message);return ui;
}
function control(ui,label,value,min,max,step,changed){
  const row=el('div','control'),top=el('div','control-top'),caption=el('label','',label),input=el('input'),slider=el('input');
  caption.htmlFor=input.id='render-geometry-field-'+(++serial);input.type='number';slider.type='range';
  Object.assign(input,{min,max,step,value});Object.assign(slider,{min,max,step:'any',value});
  input.setAttribute('aria-label',label);slider.setAttribute('aria-label',label);let last=value;
  const sync=v=>{last=v;input.value=f(v,9);slider.value=v;};
  input.oninput=()=>{const v=input.valueAsNumber;if(Number.isFinite(v)&&v>=min&&v<=max){last=v;slider.value=v;changed(v);}};
  const normalize=()=>{const v=input.valueAsNumber;sync(Number.isFinite(v)?Math.max(min,Math.min(max,v)):last);changed(last);};
  input.onblur=normalize;input.onchange=normalize;slider.oninput=()=>{sync(+slider.value);changed(last);};
  top.append(caption,input);row.append(top,slider);ui.controls.append(row);
}
function choice(ui,label,options,value,changed){addSelect(ui.controls,{label,options:options.map(([value,label])=>({value,label})),value,onChange:changed});}
function panel(ui,label,width=760,height=420){const figure=el('figure'),canvas=el('canvas');canvas.width=width;canvas.height=height;canvas.setAttribute('role','img');canvas.setAttribute('aria-label',label);figure.append(el('figcaption','',label),canvas);ui.view.append(figure);return canvas;}
function begin(canvas){const c=canvas.getContext('2d');c.fillStyle='#f7f9fb';c.fillRect(0,0,canvas.width,canvas.height);c.font='17px system-ui';c.fillStyle=ink;c.lineWidth=1.5;return c;}
function line(c,a,b,color=blue,width=1.5){c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();}
function dot(c,a,color=ink,r=4){c.fillStyle=color;c.beginPath();c.arc(...a,r,0,2*Math.PI);c.fill();}
function rows(ui,values){const table=el('table'),body=el('tbody');for(const [name,value]of values){const tr=el('tr'),th=el('th','',name);th.scope='row';tr.append(th,el('td','',String(value)));body.append(tr);}table.append(body);ui.readout.replaceChildren(table);}
const mat=a=>a.map(row=>row.map(v=>f(v,5)).join('  ')).join('\n');
const finish=(ui,s)=>({getState:()=>structuredClone(s),destroy:()=>ui.root.remove()});

export function mountVolume(host,lang='ru',saved={}){
  const ui=setup(host,lang,['Три ширины и один поворот','Three widths and one rotation'],['Проволока соединяет точки G = exp(−1/2). Срез измеряет вес внутри объёма.','The wire connects points at G = exp(−1/2). The slice measures weight inside the volume.']),t=ui.t;
  const s={sx:2,sy:.75,sz:1,angle:0,axis:'z',slice:0,probe:1.5,...saved},canvas=panel(ui,t('Эллипсоид, собственные оси и срез xy','Ellipsoid, principal axes and xy slice'));
  for(const [key,label,min,max,step]of [['sx','sₓ · m',.1,2.5,.05],['sy','sᵧ · m',.1,2.5,.05],['sz','s𝓏 · m',.1,2.5,.05],['angle',t('Угол, °','Angle, °'),-180,180,1],['slice',t('Глубина среза z, m','Slice depth z, m'),-2.5,2.5,.05],['probe',t('Метка на мировой x, m','Probe on world x, m'),-3,3,.05]])control(ui,label,s[key],min,max,step,v=>{s[key]=v;draw();});
  choice(ui,t('Ось поворота','Rotation axis'),[['z','z = (0, 0, 1)'],['y','y = (0, 1, 0)'],['diagonal','(1, 1, 1)']],s.axis,v=>{s.axis=v;draw();});
  function draw(){
    const q=g.axisAngleQuaternion(s.axis==='z'?[0,0,1]:s.axis==='y'?[0,1,0]:[1,1,1],s.angle),r=g.quaternionMatrix(q),scales=[s.sx,s.sy,s.sz],cov=g.covarianceFromScaleRotation(scales,q),c=begin(canvas);
    const view=p=>[190+58*(p[0]+.45*p[2]),205+58*(p[1]-.3*p[2])];
    c.fillStyle=ink;c.fillText(t('Объём · без перспективы','Volume · schematic view'),20,25);
    for(const [i,label]of ['x','y','z'].entries()){const p=[0,0,0];p[i]=2.8;line(c,view([0,0,0]),view(p),'#bac5d2');c.fillText(label,...view(p));}
    for(let latitude=1;latitude<12;latitude++){
      const phi=latitude*Math.PI/12;let previous=null;
      for(let longitude=0;longitude<=64;longitude++){
        const a=longitude*2*Math.PI/64,p=mv(r,[s.sx*Math.sin(phi)*Math.cos(a),s.sy*Math.sin(phi)*Math.sin(a),s.sz*Math.cos(phi)]),screen=view(p);
        if(previous)line(c,previous,screen,blue+'70',1);previous=screen;
      }
    }
    for(let longitude=0;longitude<12;longitude++){
      const a=longitude*2*Math.PI/12;let previous=null;
      for(let latitude=0;latitude<=32;latitude++){
        const phi=latitude*Math.PI/32,p=mv(r,[s.sx*Math.sin(phi)*Math.cos(a),s.sy*Math.sin(phi)*Math.sin(a),s.sz*Math.cos(phi)]),screen=view(p);
        if(previous)line(c,previous,screen,blue+'70',1);previous=screen;
      }
    }
    for(let i=0;i<3;i++){const p=[0,0,0];p[i]=scales[i];const a=view(mv(r,p));line(c,view([0,0,0]),a,colors[i],4);dot(c,a,colors[i]);}
    dot(c,view([s.probe,0,0]),ink,6);
    c.fillStyle=ink;c.fillText(`xy: z = ${f(s.slice)} m`,430,25);
    const rt=transpose(r),n=90,side=300,left=420,top=45;
    for(let iy=0;iy<n;iy++)for(let ix=0;ix<n;ix++){
      const p=[-3+6*(ix+.5)/n,-3+6*(iy+.5)/n,s.slice],h=mv(rt,p).map((v,i)=>v/scales[i]),weight=Math.exp(-.5*h.reduce((sum,x)=>sum+x*x,0));
      c.fillStyle=`rgb(${Math.round(247-177*weight)},${Math.round(249-149*weight)},${Math.round(251-34*weight)})`;c.fillRect(left+ix*side/n,top+iy*side/n,side/n+.4,side/n+.4);
    }
    c.strokeStyle='#aab8c7';c.strokeRect(left,top,side,side);line(c,[left,top+side/2],[left+side,top+side/2],'#bec9d9',1);line(c,[left+side/2,top],[left+side/2,top+side],'#bec9d9',1);
    c.fillStyle=ink;c.fillText('−3 m',left,top+side+24);c.fillText('+3 m',left+side-45,top+side+24);c.fillText(t('Единая шкала веса: 0 → 1','Fixed weight scale: 0 → 1'),430,400);
    rows(ui,[['q · wxyz',q.map(v=>f(v,6)).join(', ')],['Σ · m²',mat(cov)],[t('Вес мировой метки','Weight at world probe'),f(g.gaussianShape([s.probe,0,0],[0,0,0],cov),6)],[t('Вес в центре среза','Weight at slice center'),f(g.gaussianShape([0,0,s.slice],[0,0,0],cov),6)],[t('Собственные масштабы, m','Principal scales, m'),g.principalAxes(cov).scales.map(v=>f(v)).join(', ')]]);
    ui.message.textContent=t('Поворот сохраняет длины цветных осей. Чёрная метка остаётся на мировой оси x: её вес меняется вместе с ориентацией формы. Проволока не является жёсткой границей.','Rotation preserves the colored axis lengths. The dark probe stays on world x: its weight changes with shape orientation. The wire is not a hard boundary.');
  }draw();return finish(ui,s);
}

export function mountProjection(host,lang='ru',saved={}){
  const ui=setup(host,lang,['Точная перспектива и местная линейка','Exact perspective and a local ruler'],['Оранжевая сетка делит каждую точку на её глубину. Синий контур использует JΣJᵀ в центре.','The orange mesh divides each point by its own depth. The blue curve uses JΣJᵀ at the center.']),t=ui.t;
  const s={depth:4,sx:.5,sy:.3,sz:1,angle:0,cameraX:0,yaw:0,near:.2,...saved},canvas=panel(ui,t('Проекция оболочки одного масштаба в кадр 201 × 121','One-scale shell projected into a 201 × 121 image'),760,440);
  for(const [key,label,min,max,step]of [['depth',t('Глубина центра, m','Center depth, m'),.1,8,.1],['sx','sₓ · m',.05,2,.05],['sy','sᵧ · m',.05,2,.05],['sz','s𝓏 · m',.05,2,.05],['angle',t('Поворот формы вокруг z, °','Shape turn about z, °'),-180,180,1],['cameraX',t('Камера по x, m','Camera x, m'),-4,4,.05],['yaw',t('Поворот камеры вокруг y, °','Camera turn about y, °'),-40,40,1],['near',t('Ближняя плоскость, m','Near plane, m'),.02,1,.01]])control(ui,label,s[key],min,max,step,v=>{s[key]=v;draw();});
  function draw(){
    const shape=g.quaternionMatrix(g.axisAngleQuaternion([0,0,1],s.angle)),w=g.quaternionMatrix(g.axisAngleQuaternion([0,1,0],-s.yaw)),cov=g.covarianceFromScaleRotation([s.sx,s.sy,s.sz],g.axisAngleQuaternion([0,0,1],s.angle));
    const result=g.projectGaussian([1,0,s.depth],cov,{worldToCamera:w,cameraCenter:[s.cameraX,0,0],intrinsics:[80,80,100,60],near:s.near,imageSize:[201,121]}),c=begin(canvas),map=p=>[50+3.3*(p[0]+.5),20+3.3*(p[1]+.5)];
    c.strokeStyle='#acbacb';c.strokeRect(50,20,663.3,399.3);line(c,map([100,-.5]),map([100,120.5]),'#d8e0e8');line(c,map([-.5,60]),map([200.5,60]),'#d8e0e8');
    if(!result.valid){rows(ui,[[t('Глубина в камере, m','Camera-space depth, m'),f(result.depth)],[t('Решение','Decision'),t('Центр отсечён','Center clipped')]]);ui.message.textContent=t('Деление не выполняется: центр на ближней плоскости или позади неё.','Division is skipped: the center is on or behind the near plane.');return;}
    const center=result.center,errors=[];let clipped=0;
    function sample(phi,a){const d=mv(shape,[s.sx*Math.sin(phi)*Math.cos(a),s.sy*Math.sin(phi)*Math.sin(a),s.sz*Math.cos(phi)]),dc=mv(w,d),p=result.cameraMean.map((x,i)=>x+dc[i]);
      if(p[2]<=s.near){clipped++;return null;}const exact=[100+80*p[0]/p[2],60+80*p[1]/p[2]],linear=center.map((x,i)=>x+mv(result.jacobian,dc)[i]);errors.push(Math.hypot(exact[0]-linear[0],exact[1]-linear[1]));return exact;}
    c.save();c.beginPath();c.rect(50,20,663.3,399.3);c.clip();
    for(let latitude=1;latitude<12;latitude++){let previous=null;for(let longitude=0;longitude<=64;longitude++){const exact=sample(latitude*Math.PI/12,longitude*2*Math.PI/64);if(exact&&previous)line(c,map(previous),map(exact),colors[0]+'80',1);previous=exact;}}
    const [[a,b],[,d]]=result.covariance,l00=Math.sqrt(a),l10=b/l00,l11=Math.sqrt(Math.max(0,d-l10*l10));let previous=null;
    for(let i=0;i<=160;i++){const angle=i*2*Math.PI/160,p=[center[0]+l00*Math.cos(angle),center[1]+l10*Math.cos(angle)+l11*Math.sin(angle)];if(previous)line(c,map(previous),map(p),blue,3);previous=p;}
    dot(c,map(center),blue,5);c.restore();
    const rms=errors.length?Math.sqrt(errors.reduce((sum,x)=>sum+x*x,0)/errors.length):NaN;
    rows(ui,[[t('Центр, px','Center, px'),center.map(v=>f(v)).join(', ')],['J · px/m',mat(result.jacobian)],['Σ₂ · px²',mat(result.covariance)],[t('RMS различия тех же точек, px','RMS difference of corresponding points, px'),f(rms)],[t('Пропущенных точек за near','Sample points behind near'),clipped],[t('Оболочка 3σ пересекает кадр','3σ support intersects image'),result.intersectsImage?t('Да','Yes'):t('Нет','No')]]);
    ui.message.textContent=(result.supportCrossesNear?t('Оболочка 3σ пересекает near. ','The 3σ shell crosses near. '):'')+t('Сравниваются соответствующие точки оболочки G = exp(−1/2), а не точная проекция плотности или интеграл вдоль луча. RMS относится к выбранной сетке.','The comparison uses corresponding points on the G = exp(−1/2) shell, not an exact projected density or ray integral. RMS belongs to the chosen mesh.');
  }draw();return finish(ui,s);
}
