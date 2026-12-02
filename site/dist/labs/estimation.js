import {makeLab,el,addSelect,addButton} from './shared.js';
import {number,stats} from './reconstruction.js';
import {residualMetrics,fitLine,finiteJacobian,lmStep} from '../calibration-math.js';

const blue='#345cbb',orange='#cf7345',green='#2d8170',ink='#283e53',gray='#b6c6d3';
const fmt=(x,n=4)=>Number.isFinite(x)?Number(x.toFixed(n)).toString():'∞';
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const norm=a=>Math.hypot(...a);
function setup(host,lang,ru,en,subRu,subEn) {
  const t=(a,b)=>lang==='en'?b:a,ui=makeLab(host,{lang,title:t(ru,en),subtitle:t(subRu,subEn),tag:t('ОПЫТ','EXPERIMENT')});
  if(!document.querySelector('[data-estimation-css]')) {
    const link=el('link');link.rel='stylesheet';link.href=new URL('./estimation.css',import.meta.url);
    link.dataset.estimationCss='';document.head.append(link);
  }
  ui.root.classList.add('estimation-lab');ui.t=t;
  ui.images=el('div','estimation-images');ui.view.append(ui.images);
  return ui;
}
function panel(ui,title,width=600,height=360) {
  const figure=el('figure'),caption=el('figcaption','',title),canvas=el('canvas');
  canvas.width=width;canvas.height=height;canvas.setAttribute('role','img');canvas.setAttribute('aria-label',title);
  figure.append(caption,canvas);ui.images.append(figure);canvas.figure=figure;return canvas;
}
function begin(canvas) {
  const c=canvas.getContext('2d');c.fillStyle='#f7f9fb';c.fillRect(0,0,canvas.width,canvas.height);
  c.font='22px system-ui';c.fillStyle=ink;c.lineWidth=2;c.textAlign='left';return c;
}
function line(c,x,y,xx,yy,color=ink,width=2) {
  c.beginPath();c.strokeStyle=color;c.lineWidth=width;c.moveTo(x,y);c.lineTo(xx,yy);c.stroke();
}
function point(c,x,y,color=orange,r=6,cross=false) {
  if(cross){line(c,x-r,y-r,x+r,y+r,color,3);line(c,x-r,y+r,x+r,y-r,color,3);}
  else {c.fillStyle=color;c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fill();}
}
function arrow(c,x,y,xx,yy,color=orange) {
  line(c,x,y,xx,yy,color,3);const length=Math.hypot(xx-x,yy-y);
  if(length<5)return;const a=Math.atan2(yy-y,xx-x),size=Math.min(10,length*.5);
  line(c,xx,yy,xx-size*Math.cos(a-.5),yy-size*Math.sin(a-.5),color,3);
  line(c,xx,yy,xx-size*Math.cos(a+.5),yy-size*Math.sin(a+.5),color,3);
}
function axes(canvas,{xmin,xmax,ymin,ymax,xlabel,ylabel,down=false}) {
  const c=begin(canvas),left=78,right=canvas.width-26,top=36,bottom=canvas.height-62;
  const X=x=>left+(x-xmin)/(xmax-xmin)*(right-left);
  const Y=y=>down?top+(y-ymin)/(ymax-ymin)*(bottom-top):bottom-(y-ymin)/(ymax-ymin)*(bottom-top);
  c.font='20px system-ui';
  for(let i=0;i<=4;i++) {
    const x=xmin+(xmax-xmin)*i/4,y=ymin+(ymax-ymin)*i/4;
    line(c,X(x),top,X(x),bottom,'#e0e7ec',1);line(c,left,Y(y),right,Y(y),'#e0e7ec',1);
    c.fillStyle=ink;c.textAlign='center';c.fillText(fmt(x,2),X(x),bottom+26);
    c.textAlign='right';c.fillText(fmt(y,2),left-9,Y(y)+7);
  }
  line(c,left,top,left,bottom,gray);line(c,left,bottom,right,bottom,gray);
  c.textAlign='right';c.fillStyle=ink;c.fillText(xlabel,right,canvas.height-8);
  c.textAlign='left';c.fillText(ylabel,10,25);
  return {c,X,Y,left,right,top,bottom};
}
function table(parent,head,rows) {
  parent.replaceChildren();const tab=el('table','estimation-matrix'),thead=el('thead'),tr=el('tr'),body=el('tbody');
  for(const name of head){const th=el('th','',name);th.scope='col';tr.append(th);}thead.append(tr);
  for(const row of rows){const r=el('tr');for(const v of row)r.append(el('td','',String(v)));body.append(r);}
  tab.append(thead,body);parent.append(tab);
}
function choose(ui,label,options,value,change) {
  return addSelect(ui.controls,{label,value:String(value),options:options.map(([value,label])=>({value:String(value),label})),onChange:change});
}
function finish(ui,state) {return {getState:()=>structuredClone(state),destroy:()=>ui.root.remove()};}

export function mountResiduals(host,lang='ru',saved={}) {
  const ui=setup(host,lang,'Четыре промаха камеры','Four camera misses',
    'Стрелка идёт от измерения к прогнозу. Красная составляющая последней метки растёт вместе с ошибочным наблюдением.',
    'Each arrow runs from observation to prediction. The last marker’s residual grows when its observation is displaced.');
  const t=ui.t,s={dx:0,dy:0,outlier:0,...saved};
  const frame=panel(ui,t('Координаты пикселей: v направлена вниз','Pixel coordinates: v points down'));
  const bars=panel(ui,t('Восемь подписанных составляющих остатка','Eight signed residual components'),600,300);
  const detail=el('div','estimation-table-wrap');ui.images.append(detail);
  number(ui,t('Общий сдвиг прогноза u, px','Common prediction shift u, px'),s.dx,-20,20,.1,v=>{s.dx=v;draw();});
  number(ui,t('Общий сдвиг прогноза v, px','Common prediction shift v, px'),s.dy,-20,20,.1,v=>{s.dy=v;draw();});
  number(ui,t('Ошибка наблюдения 4 по v, px','Observation 4 error in v, px'),s.outlier,-80,80,.1,v=>{s.outlier=v;draw();});
  ui.footer.textContent=t('Синие кресты — измерения, оранжевые точки — прогноз. MAE и MSE усредняются по восьми координатам; RMS точки — по четырём двумерным ошибкам. Наблюдения искусственные.',
    'Blue crosses are observations; orange dots are predictions. MAE and MSE average eight coordinates; point RMS averages four two-dimensional errors. These are synthetic observations.');
  function draw() {
    const observed=[[100,80],[200,80],[100,180],[200,180+s.outlier]],base=[[103,84],[198,81],[100,177],[201,182]];
    const predicted=base.map(p=>[p[0]+s.dx,p[1]+s.dy]),m=residualMetrics(predicted,observed);
    const {c,X,Y}=axes(frame,{xmin:70,xmax:230,ymin:50,ymax:280,xlabel:'u [px]',ylabel:'v [px]',down:true});
    observed.forEach((p,i)=>{const v=predicted[i];arrow(c,X(p[0]),Y(p[1]),X(v[0]),Y(v[1]));point(c,X(p[0]),Y(p[1]),blue,7,true);point(c,X(v[0]),Y(v[1]));c.fillStyle=ink;c.fillText(String(i+1),X(v[0])+9,Y(v[1])-10);});
    const flat=m.residual.flat(),limit=Math.max(6,...flat.map(Math.abs))*1.15;
    const p=axes(bars,{xmin:.5,xmax:8.5,ymin:-limit,ymax:limit,xlabel:t('Координата остатка','Residual coordinate'),ylabel:'r [px]'});
    line(p.c,p.left,p.Y(0),p.right,p.Y(0),ink,2);
    flat.forEach((r,i)=>{p.c.fillStyle=i===7?orange:blue;const x=p.X(i+1),zero=p.Y(0),end=p.Y(r);p.c.fillRect(x-14,Math.min(zero,end),28,Math.max(1,Math.abs(end-zero)));});
    table(detail,[t('Метка','Marker'),'rᵤ [px]','rᵥ [px]','‖r‖ [px]'],m.residual.map((r,i)=>[i+1,...r.map(v=>fmt(v)),fmt(norm(r))]));
    stats(ui,[['Σr²',fmt(m.sse)+' px²'],['MAE',fmt(m.component_mae_px)+' px'],['MSE',fmt(m.component_mse_px2)+' px²'],
      [t('RMSE составляющей','Component RMSE'),fmt(Math.sqrt(m.component_mse_px2))+' px'],
      [t('RMS точки','Point RMS'),fmt(m.point_rms_px)+' px'],[t('Средняя длина стрелки','Mean arrow length'),fmt(m.residual.reduce((sum,r)=>sum+norm(r),0)/4)+' px'],
      [t('Подписанный средний остаток','Signed mean residual'),`(${fmt(m.residual.reduce((sum,r)=>sum+r[0],0)/4)}, ${fmt(m.residual.reduce((sum,r)=>sum+r[1],0)/4)}) px`]]);
    frame.setAttribute('aria-label',t('Остатки: ','Residuals: ')+m.residual.map(r=>r.map(v=>fmt(v)).join(', ')).join('; '));
  }
  draw();return finish(ui,s);
}

const q=[-.2,-.1,0,.1,.2],target=q.map(v=>800*v+320);
function focalResidual(f,c) {return q.map((v,i)=>f*v+c-target[i]);}
function focalLoss(f,c) {const r=focalResidual(f,c);return dot(r,r)/r.length;}
function focalGradient(f,c) {const r=focalResidual(f,c);return [2*dot(r,q)/r.length,2*r.reduce((a,b)=>a+b,0)/r.length];}
export function mountGradient(host,lang='ru',saved={}) {
  const ui=setup(host,lang,'Шаг фокуса и главного пикселя','A focal-length and principal-point step',
    'Один градиент меняет два параметра. Контуры показывают одинаковую MSE, ломаная сохраняет уже сделанные шаги.',
    'One gradient changes two parameters. Contours mark equal MSE; the path keeps the steps already taken.');
  const t=ui.t,s={f:760,c:325,eta:.25,path:[[760,325]],...saved};
  if(!Array.isArray(s.path)||!s.path.length)s.path=[[s.f,s.c]];
  const plot=panel(ui,t('Измеренные и предсказанные пиксели','Observed and predicted pixels'));
  const landscape=panel(ui,t('Ошибка в пространстве двух параметров','Error over the two parameters'));
  const note=el('p','estimation-status');ui.images.append(note);
  let message='';
  const resetPath=()=>{s.path=[[s.f,s.c]];message='';draw();};
  const setF=number(ui,'f [px]',s.f,1,5000,.000001,v=>{s.f=v;resetPath();});
  const setC=number(ui,'c [px]',s.c,-10000,10000,.000001,v=>{s.c=v;resetPath();});
  const setEta=number(ui,'η',s.eta,0,1.5,.01,v=>{s.eta=v;draw();});
  addButton(ui.controls,t('Один шаг','One step'),()=>{
    const gradient=focalGradient(s.f,s.c),next=[s.f-s.eta*gradient[0],s.c-s.eta*gradient[1]].map(v=>Math.round(v*1e6)/1e6);
    if(next[0]<1||next[0]>5000||Math.abs(next[1])>10000) {
      message=t('Следующий шаг вышел за диапазон опыта; параметры сохранены.','The next step exceeds the experiment’s range; parameters were kept.');draw();return;
    }
    s.f=next[0];s.c=next[1];s.path.push(next);if(s.path.length>80)s.path.shift();setF(s.f);setC(s.c);message='';draw();
  });
  addButton(ui.controls,t('Начальные 760 / 325','Initial 760 / 325'),()=>{s.f=760;s.c=325;s.eta=.25;setF(s.f);setC(s.c);setEta(s.eta);resetPath();});
  ui.footer.textContent=t('L = mean(r²) для пяти горизонтальных координат. Здесь η безразмерна. При η = 1 ошибка c меняет знак без уменьшения; при η = 1.5 её модуль удваивается. Ручной шаг здесь применяется даже при росте ошибки.',
    'L = mean(r²) for five horizontal coordinates. Here η is dimensionless. At η = 1, the c error flips sign without shrinking; at η = 1.5, its magnitude doubles. This manual step is applied even when the objective grows.');
  function draw() {
    const predictions=q.map(v=>s.f*v+s.c),all=[...target,...predictions],lo=Math.min(...all),hi=Math.max(...all),pad=Math.max(20,(hi-lo)*.1);
    const a=axes(plot,{xmin:-.25,xmax:.25,ymin:lo-pad,ymax:hi+pad,xlabel:'q = X/Z',ylabel:'u [px]'});
    line(a.c,a.X(q[0]),a.Y(predictions[0]),a.X(q[4]),a.Y(predictions[4]),orange,3);
    q.forEach((x,i)=>{line(a.c,a.X(x),a.Y(target[i]),a.X(x),a.Y(predictions[i]),gray,2);point(a.c,a.X(x),a.Y(target[i]),blue,7,true);point(a.c,a.X(x),a.Y(predictions[i]));});
    const fs=s.path.map(p=>p[0]),cs=s.path.map(p=>p[1]),fmin=Math.min(680,...fs)-5,fmax=Math.max(920,...fs)+5,cmin=Math.min(290,...cs)-3,cmax=Math.max(350,...cs)+3;
    const p=axes(landscape,{xmin:fmin,xmax:fmax,ymin:cmin,ymax:cmax,xlabel:'f [px]',ylabel:'c [px]'});
    p.c.save();p.c.beginPath();p.c.rect(p.left,p.top,p.right-p.left,p.bottom-p.top);p.c.clip();
    const maximum=Math.max(1000,...s.path.map(v=>focalLoss(...v)));
    for(const fraction of [.0001,.001,.01,.05,.15,.4,1]) {
      const loss=maximum*fraction,rx=Math.sqrt(loss/.02),ry=Math.sqrt(loss);
      p.c.beginPath();p.c.strokeStyle='#8eacd5';p.c.lineWidth=2;
      for(let i=0;i<=120;i++){const angle=i*2*Math.PI/120,x=p.X(800+rx*Math.cos(angle)),y=p.Y(320+ry*Math.sin(angle));i?p.c.lineTo(x,y):p.c.moveTo(x,y);}p.c.stroke();
    }
    s.path.forEach((v,i)=>{if(i)line(p.c,p.X(s.path[i-1][0]),p.Y(s.path[i-1][1]),p.X(v[0]),p.Y(v[1]),orange,3);point(p.c,p.X(v[0]),p.Y(v[1]),orange,4);});
    point(p.c,p.X(800),p.Y(320),green,8,true);point(p.c,p.X(s.f),p.Y(s.c),orange,7);p.c.restore();
    const gradient=focalGradient(s.f,s.c),h=.01,finite=[(focalLoss(s.f+h,s.c)-focalLoss(s.f-h,s.c))/(2*h),(focalLoss(s.f,s.c+h)-focalLoss(s.f,s.c-h))/(2*h)];
    stats(ui,[['(f, c)',`(${fmt(s.f,6)}, ${fmt(s.c,6)}) px`],['L = mean(r²)',fmt(focalLoss(s.f,s.c),6)+' px²'],
      [t('Градиент ∂L/∂f, ∂L/∂c','Gradient ∂L/∂f, ∂L/∂c'),`(${gradient.map(v=>fmt(v,6)).join(', ')}) px`],
      [t('Центральная разность, h = 0.01 px','Central difference, h = 0.01 px'),finite.map(v=>fmt(v,6)).join(', ')+' px'],
      [t('Следующий шаг −η∇L','Next step −η∇L'),gradient.map(v=>fmt(-s.eta*v,6)).join(', ')+' px'],
      [t('Сделано шагов в ломаной','Steps in the path'),s.path.length-1]]);
    note.textContent=message;note.hidden=!message;
    landscape.setAttribute('aria-label',t('Текущая MSE: ','Current MSE: ')+fmt(focalLoss(s.f,s.c),6)+' px²');
  }
  draw();return finish(ui,s);
}

function projection(p) {
  const [X,Y,Z,fx,fy,cx,cy]=p;
  if(Z<=0)throw new RangeError('Positive depth required');
  return [fx*X/Z+cx,fy*Y/Z+cy];
}
function projectionJ([X,Y,Z,fx,fy]) {
  return [[fx/Z,0,-fx*X/(Z*Z),X/Z,0,1,0],[0,fy/Z,-fy*Y/(Z*Z),0,Y/Z,0,1]];
}
export function mountChain(host,lang='ru',saved={}) {
  const ui=setup(host,lang,'От пикселя обратно к семи числам','From a pixel back to seven numbers',
    'Проекция и каждая производная пересчитываются вместе. Два пути через глубину складываются в одном градиенте.',
    'Projection and every derivative update together. The two depth paths add into one gradient.');
  const t=ui.t,s={X:.2,Y:.1,Z:2,fx:800,fy:800,cx:320,cy:240,...saved};
  const frame=panel(ui,t('Локальное окно вокруг измерения и прогноза','Local window around observation and prediction'));
  const graph=panel(ui,t('Два пути обратного расчёта','Two reverse-pass paths'),600,300);
  const matrix=el('div','estimation-table-wrap');ui.images.append(matrix);
  for(const [key,label,min,max,step] of [['X','X [m]',-1,1,.001],['Y','Y [m]',-1,1,.001],['Z','Z [m]',.3,8,.01],['fx','fₓ [px]',100,1500,1],['fy','fᵧ [px]',100,1500,1],['cx','cₓ [px]',0,640,1],['cy','cᵧ [px]',0,480,1]]) {
    number(ui,label,s[key],min,max,step,v=>{s[key]=v;draw();});
  }
  ui.footer.textContent=t('Измеренный пиксель фиксирован: (398, 282). L = ½(rᵤ² + rᵥ²). Оси камеры направлены вправо, вниз и вперёд; дисторсия отсутствует. В браузере сравниваются ручные производные и конечные разности; PyTorch-проверка находится в коде урока.',
    'The observed pixel is fixed at (398, 282). L = ½(rᵤ² + rᵥ²). Camera axes point right, down, forward; distortion is absent. The browser compares manual derivatives with finite differences; the lesson code includes the PyTorch check.');
  function draw() {
    const p=[s.X,s.Y,s.Z,s.fx,s.fy,s.cx,s.cy],uv=projection(p),r=[uv[0]-398,uv[1]-282],J=projectionJ(p),g=J[0].map((_,i)=>J[0][i]*r[0]+J[1][i]*r[1]);
    const Jfd=finiteJacobian(projection,p,p.map(()=>1),1e-5),gfd=finiteJacobian(v=>{const z=projection(v),rr=[z[0]-398,z[1]-282];return [.5*dot(rr,rr)];},p,p.map(()=>1),1e-5)[0];
    const dx=Math.max(10,Math.abs(r[0])*.2),dy=Math.max(10,Math.abs(r[1])*.2);
    const a=axes(frame,{xmin:Math.min(398,uv[0])-dx,xmax:Math.max(398,uv[0])+dx,ymin:Math.min(282,uv[1])-dy,ymax:Math.max(282,uv[1])+dy,xlabel:'u [px]',ylabel:'v [px]',down:true});
    arrow(a.c,a.X(398),a.Y(282),a.X(uv[0]),a.Y(uv[1]));point(a.c,a.X(398),a.Y(282),blue,8,true);point(a.c,a.X(uv[0]),a.Y(uv[1]));
    const c=begin(graph),zu=J[0][2]*r[0],zv=J[1][2]*r[1];
    c.fillStyle=blue;c.fillText(`rᵤ = ${fmt(r[0])}`,24,42);c.fillStyle=orange;c.fillText(`rᵥ = ${fmt(r[1])}`,24,142);
    arrow(c,190,35,260,35,blue);arrow(c,190,135,260,135,orange);
    c.fillStyle=ink;c.fillText(`∂u/∂Z = ${fmt(J[0][2])}`,280,42);c.fillText(`∂v/∂Z = ${fmt(J[1][2])}`,280,142);
    c.fillStyle=blue;c.fillText(`${fmt(r[0])} × ${fmt(J[0][2])} = ${fmt(zu)}`,24,87);
    c.fillStyle=orange;c.fillText(`${fmt(r[1])} × ${fmt(J[1][2])} = ${fmt(zv)}`,24,187);
    line(c,24,210,570,210,gray);c.fillStyle=ink;c.fillText(`∂L/∂Z = ${fmt(zu)} + (${fmt(zv)}) = ${fmt(g[2])}`,24,252);c.fillText('px²/m',450,286);
    const names=['X','Y','Z','fₓ','fᵧ','cₓ','cᵧ'];
    table(matrix,[t('Параметр','Parameter'),'∂u/∂θ','∂v/∂θ','Jᵀr',t('Разность ∂L','Finite ∂L'),t('Единицы градиента','Gradient units')],names.map((name,i)=>[name,fmt(J[0][i],5),fmt(J[1][i],5),fmt(g[i],5),fmt(gfd[i],5),i<3?'px²/m':'px']));
    stats(ui,[['(u, v)',`(${uv.map(v=>fmt(v)).join(', ')}) px`],['(rᵤ, rᵥ)',`(${r.map(v=>fmt(v)).join(', ')}) px`],['L',fmt(.5*dot(r,r))+' px²'],
      [t('Нормализованные X/Z, Y/Z','Normalized X/Z, Y/Z'),`${fmt(s.X/s.Z,6)}, ${fmt(s.Y/s.Z,6)}`],
      [t('Размер якобиана','Jacobian shape'),'2 × 7'],[t('Макс. расхождение J и конечной разности','Max difference between J and finite differences'),fmt(Math.max(...J.flatMap((row,i)=>row.map((v,k)=>Math.abs(v-Jfd[i][k])))),9)]]);
    frame.setAttribute('aria-label',`u=${fmt(uv[0])}, v=${fmt(uv[1])}, L=${fmt(.5*dot(r,r))}`);
  }
  draw();return finish(ui,s);
}

const depthX=[-.2,0,.2],depthObserved=[240,320,400],depthScales=[2,100];
function depthResidual([z,c]) {
  if(!Number.isFinite(z)||!Number.isFinite(c)||z<=0)throw new RangeError('Positive depth required');
  return depthX.map((x,i)=>800*x/z+c-depthObserved[i]);
}
export function mountSystem(host,lang='ru',saved={}) {
  const ui=setup(host,lang,'Общие параметры из нескольких строк','Shared parameters from several rows',
    'Прямая показывает компромисс между наблюдениями, SVD — слабое направление, шаг камеры — пользу проверки настоящей ошибки.',
    'The line shows a compromise between observations, SVD reveals a weak direction, and the camera step checks the actual objective.');
  const t=ui.t,s={mode:'line',middle:3,repeated:false,small:1,z:1.5,c:325,damping:0,attempts:[],...saved};
  const plot=panel(ui,t('Наблюдения и общая модель','Observations and the shared model'));
  const svd=panel(ui,t('Единичный круг и его образ','A unit circle and its image'),600,594);
  const details=el('div','estimation-table-wrap');ui.images.append(details);
  const message=el('p','estimation-status');ui.images.append(message);
  const mode=choose(ui,t('Расчёт','Calculation'),[['line',t('Прямая и ранг','Line and rank')],['svd',t('Сингулярные направления','Singular directions')],['camera',t('Шаг глубины и сдвига','Depth and offset step')]],s.mode,v=>{s.mode=v;draw();});
  const groups={};
  function group(key,title) {const div=el('div','estimation-controls-group'),heading=el('h4','',title);div.append(heading);ui.controls.append(div);groups[key]=div;return {...ui,controls:div};}
  const linearUI=group('line',t('Три измерения','Three observations'));
  number(linearUI,t('Центральное наблюдение, px','Middle observation, px'),s.middle,0,6,.05,v=>{s.middle=v;draw();});
  choose(linearUI,t('Положения меток q','Marker positions q'),[['spread','−1, 0, 1'],['repeated','1, 1, 1']],s.repeated?'repeated':'spread',v=>{s.repeated=v==='repeated';draw();});
  const singularUI=group('svd',t('Два растяжения','Two stretches'));
  number(singularUI,t('Малое растяжение s₂','Small stretch s₂'),s.small,0,3,.01,v=>{s.small=v;draw();});
  const cameraUI=group('camera',t('Камера с известным f = 800 px','Camera with known f = 800 px'));
  const setZ=number(cameraUI,'Z [m]',s.z,.3,6,.00000001,v=>{s.z=v;s.attempts=[];draw();});
  const setC=number(cameraUI,'c [px]',s.c,280,360,.00000001,v=>{s.c=v;s.attempts=[];draw();});
  const damping=choose(cameraUI,'λ [px²]',[0,100,1000,10000,100000].map(v=>[v,String(v)]),s.damping,v=>{s.damping=Number(v);draw();});
  addButton(cameraUI.controls,t('Шаг с проверкой','Step with acceptance check'),()=>{
    const trial=lmStep(depthResidual,[s.z,s.c],depthScales,s.damping);
    s.attempts.push({z:trial.candidate[0],c:trial.candidate[1],before:trial.cost_before,after:trial.cost_candidate,accepted:trial.accepted});
    if(s.attempts.length>8)s.attempts.shift();
    if(trial.accepted){s.z=Math.round(trial.parameters[0]*1e8)/1e8;s.c=Math.round(trial.parameters[1]*1e8)/1e8;setZ(s.z);setC(s.c);}draw();
  });
  function preset(z,c) {s.z=z;s.c=c;s.damping=0;s.attempts=[];setZ(z);setC(c);damping.value='0';draw();}
  addButton(cameraUI.controls,t('Старт 1.5 м / 325 px','Start at 1.5 m / 325 px'),()=>preset(1.5,325));
  addButton(cameraUI.controls,t('Дальний старт 5 м','Distant start: 5 m'),()=>preset(5,325));
  function drawLine() {
    const x=s.repeated?[1,1,1]:[-1,0,1],y=[2,s.middle,5],mean=y.reduce((a,b)=>a+b,0)/3;
    const theta=s.repeated?[mean/2,mean/2]:fitLine(x,y),r=x.map((v,i)=>theta[0]*v+theta[1]-y[i]);
    const a=axes(plot,{xmin:-1.3,xmax:1.3,ymin:0,ymax:7,xlabel:'q',ylabel:'u [px]'});
    line(a.c,a.X(-1.3),a.Y(theta[0]*-1.3+theta[1]),a.X(1.3),a.Y(theta[0]*1.3+theta[1]),orange,3);
    x.forEach((v,i)=>{line(a.c,a.X(v),a.Y(y[i]),a.X(v),a.Y(y[i]+r[i]),orange,3);point(a.c,a.X(v),a.Y(y[i]),blue,7,true);point(a.c,a.X(v),a.Y(y[i]+r[i]),orange,5);});
    stats(ui,[['(a, c)',theta.map(v=>fmt(v,6)).join(', ')+' px'],['Σr²',fmt(dot(r,r),6)+' px²'],
      [t('Ранг','Rank'),s.repeated?'1 / 2':'2 / 2'],[t('Сингулярные значения A','Singular values of A'),s.repeated?`${fmt(Math.sqrt(6))}, 0`:`${fmt(Math.sqrt(3))}, ${fmt(Math.sqrt(2))}`],
      [t('Нулевое направление','Null direction'),s.repeated?'(1, −1)':t('Нет','None')]]);
    table(details,['q',t('Наблюдение','Observed'),t('Прогноз','Predicted'),'r [px]'],x.map((v,i)=>[v,fmt(y[i]),fmt(y[i]+r[i],6),fmt(r[i],6)]));
    message.textContent=s.repeated?t('Все строки сообщают только a + c. Показана пара минимальной длины; другие пары с той же суммой дают ту же ошибку.','Every row constrains only a + c. The displayed pair has minimum length; other pairs with the same sum have the same error.'):t('Одна прямая делит ошибку между тремя наблюдениями.','One line distributes error among three observations.');
    ui.footer.textContent=t('Кресты — измерения; оранжевые точки — общий прогноз. Повторение одного положения не добавляет независимого геометрического направления.',
      'Crosses are observations; orange dots are a shared prediction. Repeating one position does not add an independent geometric direction.');
  }
  function drawSVD() {
    const a=axes(svd,{xmin:-3.4,xmax:3.4,ymin:-3.4,ymax:3.4,xlabel:'h₁ / (Bh)₁',ylabel:'h₂ / (Bh)₂'}),diag=(3+s.small)/2,off=(3-s.small)/2;
    for(const transformed of [false,true]) {
      a.c.beginPath();a.c.strokeStyle=transformed?orange:blue;a.c.lineWidth=3;
      for(let k=0;k<=150;k++){const angle=k*2*Math.PI/150,x=Math.cos(angle),y=Math.sin(angle),xx=transformed?diag*x+off*y:x,yy=transformed?off*x+diag*y:y;k?a.c.lineTo(a.X(xx),a.Y(yy)):a.c.moveTo(a.X(xx),a.Y(yy));}a.c.stroke();
    }
    for(const [length,sign,color] of [[3,1,green],[s.small,-1,orange]])arrow(a.c,a.X(0),a.Y(0),a.X(length/Math.sqrt(2)),a.Y(sign*length/Math.sqrt(2)),color);
    table(details,['B','h₁','h₂'],[['row 1',fmt(diag),fmt(off)],['row 2',fmt(off),fmt(diag)]]);
    stats(ui,[[t('Растяжения s₁, s₂','Stretches s₁, s₂'),`3, ${fmt(s.small)}`],[t('Ранг','Rank'),s.small===0?'1':'2'],['κ = s₁/s₂',s.small===0?'∞':fmt(3/s.small)],
      [t('Минимум ‖Bh‖ при ‖h‖ = 1','Minimum ‖Bh‖ with ‖h‖ = 1'),fmt(s.small)],['h',s.small===3?t('Любое единичное направление','Any unit direction'):'±(1, −1) / √2']]);
    message.textContent=s.small===0?t('Оранжевый эллипс схлопнулся в отрезок. Направление (1, −1) исчезает целиком.','The orange ellipse has collapsed to a segment. Direction (1, −1) disappears completely.'):t('Оранжевый образ круга показывает растяжение в каждом направлении.','The orange image of the circle shows the stretch along every direction.');
    ui.footer.textContent=t('Здесь V фиксирована, s₁ = 3. При s₂ = 1 матрица равна [[2, 1], [1, 2]] из текста. При s₂ = 0 теряется одно направление; при s₂ = 3 оба направления равноправны.',
      'V is fixed here and s₁ = 3. At s₂ = 1, the matrix is [[2, 1], [1, 2]] from the text. At s₂ = 0, a direction disappears; at s₂ = 3, every direction is equivalent.');
  }
  function drawCamera() {
    const trial=lmStep(depthResidual,[s.z,s.c],depthScales,s.damping),candidate=trial.candidate,valid=candidate.every(Number.isFinite)&&candidate[0]>0;
    const predictions=depthX.map(x=>800*x/s.z+s.c),next=valid?depthX.map(x=>800*x/candidate[0]+candidate[1]):[];
    const data=[...depthObserved,...predictions,...next],min=Math.min(...data),max=Math.max(...data),pad=Math.max(20,.1*(max-min));
    const a=axes(plot,{xmin:-.25,xmax:.25,ymin:min-pad,ymax:max+pad,xlabel:'X [m]',ylabel:'u [px]'});
    line(a.c,a.X(-.2),a.Y(predictions[0]),a.X(.2),a.Y(predictions[2]),orange,3);
    if(valid){a.c.setLineDash([9,6]);line(a.c,a.X(-.2),a.Y(next[0]),a.X(.2),a.Y(next[2]),green,3);a.c.setLineDash([]);}
    depthX.forEach((v,i)=>{point(a.c,a.X(v),a.Y(depthObserved[i]),blue,7,true);point(a.c,a.X(v),a.Y(predictions[i]),orange,6);if(valid)point(a.c,a.X(v),a.Y(next[i]),green,4);});
    const reason=trial.accepted?t('Ошибка уменьшается: кандидат допустим','Error decreases: candidate is valid'):valid?t('Ошибка не уменьшается: параметры сохранятся','Error does not decrease: parameters will be kept'):t('Глубина неположительна: параметры сохранятся','Depth is nonpositive: parameters will be kept');
    stats(ui,[[t('Текущие Z, c','Current Z, c'),`${fmt(s.z,8)} m, ${fmt(s.c,8)} px`],[t('F текущей камеры','Current camera F'),fmt(trial.cost_before,6)+' px²'],
      [t('Масштабы шага S','Step scales S'),'2 m, 100 px'],['d',trial.delta_scaled.map(v=>fmt(v,7)).join(', ')],
      [t('Следующий кандидат Z, c','Next candidate Z, c'),`${fmt(candidate[0],8)} m, ${fmt(candidate[1],8)} px`],
      [t('F следующего кандидата','Next candidate F'),valid?fmt(trial.cost_candidate,6)+' px²':t('Проекция недопустима','Invalid projection')],
      [t('Проверка кандидата','Candidate check'),reason]]);
    table(details,[t('Попытка','Attempt'),'Z [m]','c [px]','F [px²]',t('Принят','Accepted')],s.attempts.map((v,i)=>[i+1,fmt(v.z,6),fmt(v.c,6),fmt(v.after,6),v.accepted?t('Да','Yes'):t('Нет','No')]));
    message.textContent=s.attempts.length?(s.attempts.at(-1).accepted?t('Последний шаг принят. Поля показывают новую камеру, пунктир — следующий кандидат.','The last step was accepted. Fields show the new camera; the dashed line is the next candidate.'):t('Последний шаг отклонён. Камера не изменилась; другое λ меняет пробный шаг.','The last step was rejected. The camera stayed unchanged; a different λ changes the trial step.')):reason;
    ui.footer.textContent=t('Кресты — наблюдения при Z = 2 м и c = 320 px. Оранжевая линия — текущая камера, зелёный пунктир — кандидат. Кнопка принимает только допустимое уменьшение настоящей F. Значение λ здесь меняется отдельно, чтобы сравнивать шаги.',
      'Crosses are observations at Z = 2 m and c = 320 px. Orange is the current camera; green dashes mark the candidate. The button accepts only a valid decrease of actual F. Here λ is changed separately to compare steps.');
  }
  function draw() {
    for(const [name,group] of Object.entries(groups))group.hidden=name!==s.mode;
    plot.figure.hidden=s.mode==='svd';svd.figure.hidden=s.mode!=='svd';mode.value=s.mode;
    if(s.mode==='line')drawLine();else if(s.mode==='svd')drawSVD();else drawCamera();
  }
  draw();return finish(ui,s);
}
