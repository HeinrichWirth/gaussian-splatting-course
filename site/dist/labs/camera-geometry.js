import {el,makeLab,addButton,addSelect,createCanvas} from './shared.js';
import {number,stats} from './reconstruction.js';
import {dot,transpose,matVec,norm,distortNormalized,cropResizeIntrinsics} from '../calibration-math.js';

const palette={ink:'#21384d',grid:'#dce5ef',blue:'#4268b0',orange:'#d47b38',green:'#168c7a',violet:'#8960ae'};
const fmt=(value,places=5)=>Number.isFinite(value)?Number(value.toFixed(places)).toString():'—';
const tuple=(values,places=4)=>'('+values.map(x=>fmt(x,places)).join(', ')+')';
const matrix=rows=>rows.map(r=>'['+r.map(x=>fmt(x,4)).join(', ')+']').join('\n');
const add=(a,b)=>a.map((x,i)=>x+b[i]);
const sub=(a,b)=>a.map((x,i)=>x-b[i]);
const scale=(a,k)=>a.map(x=>x*k);
const yaw=degrees=>{const angle=degrees*Math.PI/180,c=Math.cos(angle),s=Math.sin(angle);return [[c,0,s],[0,1,0],[-s,0,c]];};
function setup(host,lang,ru,en,subRu,subEn){
  const t=(a,b)=>lang==='en'?b:a,ui=makeLab(host,{lang,title:t(ru,en),subtitle:t(subRu,subEn)});
  if(!document.querySelector('[data-camera-geometry-css]')){
    const link=el('link');link.rel='stylesheet';link.href=new URL('./camera-geometry.css',import.meta.url);
    link.dataset.cameraGeometryCss='';document.head.append(link);
  }
  ui.root.classList.add('camera-geometry-lab');ui.t=t;ui.setters={};return ui;
}
function state(defaults,saved,bounds={}){
  const s={...defaults,...saved};
  for(const [key,value] of Object.entries(defaults)){
    if(typeof value==='number'){
      if(!Number.isFinite(s[key]))s[key]=value;
      if(bounds[key])s[key]=Math.max(bounds[key][0],Math.min(bounds[key][1],s[key]));
    }else if(typeof s[key]!==typeof value)s[key]=value;
  }
  return s;
}
function control(ui,s,key,ru,en,min,max,step,draw){
  ui.setters[key]=number(ui,ui.t(ru,en),s[key],min,max,step,value=>{s[key]=value;draw();});
  ui.controls.lastElementChild.dataset.parameter=key;
}
function reset(ui,s,defaults,draw){
  addButton(ui.controls,ui.t('Исходный опыт','Original experiment'),()=>{
    Object.assign(s,defaults);for(const key of Object.keys(ui.setters))ui.setters[key](s[key]);draw();
  });
}
function end(ui,s){return {getState:()=>({...s}),destroy:()=>ui.root.remove()};}
function canvas(ui,w=720,h=500,title=''){
  const c=createCanvas(ui.view,w,h);c.setAttribute('role','img');c.setAttribute('aria-label',title);return c;
}
function text(ctx,value,x,y,size=23,color=palette.ink){
  ctx.font=size+'px sans-serif';ctx.fillStyle=color;ctx.textAlign='left';ctx.fillText(value,x,y);
}
function line(ctx,a,b,color=palette.ink,width=2,dash=[]){
  ctx.beginPath();ctx.lineWidth=width;ctx.strokeStyle=color;ctx.setLineDash(dash);ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();ctx.setLineDash([]);
}
function arrow(ctx,a,b,color=palette.orange,width=3){
  line(ctx,a,b,color,width);const dx=b[0]-a[0],dy=b[1]-a[1],length=Math.hypot(dx,dy);
  if(length<1)return;const angle=Math.atan2(dy,dx),head=Math.min(12,length*.35);
  line(ctx,b,[b[0]-head*Math.cos(angle-.5),b[1]-head*Math.sin(angle-.5)],color,width);
  line(ctx,b,[b[0]-head*Math.cos(angle+.5),b[1]-head*Math.sin(angle+.5)],color,width);
}
function point(ctx,p,label,color=palette.orange){
  ctx.fillStyle=color;ctx.beginPath();ctx.arc(...p,6,0,2*Math.PI);ctx.fill();if(label)text(ctx,label,p[0]+9,p[1]-9,23,color);
}
function blank(c){const ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);ctx.fillStyle='#fbfdff';ctx.fillRect(0,0,c.width,c.height);return ctx;}
function plot(ctx,rect,points,down=false){
  const {x,y,w,h}=rect;
  let minX=Math.min(-1,...points.map(p=>p[0])),maxX=Math.max(1,...points.map(p=>p[0]));
  let minY=Math.min(-1,...points.map(p=>p[1])),maxY=Math.max(1,...points.map(p=>p[1]));
  const pad=.3;minX-=pad;maxX+=pad;minY-=pad;maxY+=pad;
  const unit=Math.min(w/(maxX-minX),h/(maxY-minY));
  const ox=x+(w-unit*(maxX-minX))/2-minX*unit;
  const oy=down?y+(h-unit*(maxY-minY))/2-minY*unit:y+(h+unit*(maxY-minY))/2+minY*unit;
  const map=p=>[ox+p[0]*unit,oy+(down?1:-1)*p[1]*unit];
  const gridStep=Math.max(1,Math.ceil(Math.max(maxX-minX,maxY-minY)/10));
  for(let v=Math.ceil(minX/gridStep)*gridStep;v<=maxX;v+=gridStep)line(ctx,map([v,minY]),map([v,maxY]),palette.grid,1);
  for(let v=Math.ceil(minY/gridStep)*gridStep;v<=maxY;v+=gridStep)line(ctx,map([minX,v]),map([maxX,v]),palette.grid,1);
  arrow(ctx,map([minX,0]),map([maxX,0]),'#91a0b2',1.5);arrow(ctx,map([0,minY]),map([0,maxY]),'#91a0b2',1.5);
  text(ctx,'0',ox+4,oy+25,20,'#63768b');return map;
}
function coordinateRows(ui,name,v,unit='m'){return [name,tuple(v)+' '+unit];}

export function mountFrames(host,lang='ru',saved={}){
  const ui=setup(host,lang,'Точка и три начала отсчёта','A point and three origins',
    'Синий центр — камера. Зелёный — начало предмета. Оранжевая стрелка соединяет камеру с точкой.',
    'Blue marks the camera; green marks the object origin. The orange arrow connects camera and point.');
  const defaults={px:2,py:1,pz:4,cx:1,cy:0,cz:0,ox:1,oy:0,oz:0};
  const bounds=Object.fromEntries(Object.keys(defaults).map(k=>[k,[-6,8]])),s=state(defaults,saved,bounds);
  const c=canvas(ui,720,660,ui.t('Одна точка сверху и спереди','One point from above and from the front'));
  function draw(){
    const p=[s.px,s.py,s.pz],centre=[s.cx,s.cy,s.cz],origin=[s.ox,s.oy,s.oz],d=sub(p,centre),local=sub(p,origin),length=norm(d);
    const ctx=blank(c);
    for(const [j,k,title,down] of [[0,2,ui.t('Сверху: x вправо, z вверх','Top: x right, z up'),false],[1,1,ui.t('Спереди: x вправо, y вниз','Front: x right, y down'),true]]){
      text(ctx,title,25,30+j*325,24);
      const pts=[p,centre,origin].map(v=>[v[0],v[k]]),map=plot(ctx,{x:55,y:55+j*325,w:605,h:240},pts,down);
      const overlap=norm(sub(pts[1],pts[2]))<1e-10;
      point(ctx,map(pts[2]),overlap?'':'O',palette.green);arrow(ctx,map(pts[1]),map(pts[0]));point(ctx,map(pts[1]),overlap?'C / O':'C',palette.blue);point(ctx,map(pts[0]),'P');
    }
    stats(ui,[coordinateRows(ui,'P',p),coordinateRows(ui,'C',centre),coordinateRows(ui,'P − C',d),
      coordinateRows(ui,ui.t('P − O: адрес в предмете','P − O: object coordinates'),local),
      [ui.t('Квадрат длины','Squared length'),d.map(x=>fmt(x)+'²').join(' + ')+' = '+fmt(dot(d,d))+' m²'],
      [ui.t('Длина','Length'),'√'+fmt(dot(d,d))+' = '+fmt(length)+' m'],
      [ui.t('Единичное направление','Unit direction'),length>0?tuple(scale(d,1/length)):ui.t('Нулевая стрелка не задаёт направление','A zero displacement has no direction')]]);
    c.setAttribute('aria-label',ui.t('Смещение ','Displacement ')+tuple(d)+', '+fmt(length)+' m');
  }
  for(const [prefix,ru,en] of [['p','Точка P','Point P'],['c','Камера C','Camera C'],['o','Начало предмета O','Object origin O']])
    for(const axis of ['x','y','z'])control(ui,s,prefix+axis,ru+' · '+axis+', м',en+' · '+axis+', m',-6,8,.1,draw);
  addButton(ui.controls,ui.t('Вся сцена +1 м по x','Whole scene +1 m along x'),()=>{
    if(Math.max(s.px,s.cx,s.ox)+1>8)return;
    for(const key of ['px','cx','ox']){s[key]+=1;ui.setters[key](s[key]);}draw();
  });
  reset(ui,s,defaults,draw);draw();return end(ui,s);
}

export function mountBasis(host,lang='ru',saved={}){
  const ui=setup(host,lang,'Та же стрелка в новых осях','The same arrow in new axes',
    'Цветные шаги складываются в мировую стрелку. Транспонирование обращает только ортонормированный базис.',
    'Coloured steps assemble the world displacement. Transposition inverts only an orthonormal basis.');
  const defaults={x:1,y:1,z:4,sine:.6,shear:1,mode:'rotation'},s=state(defaults,saved,{x:[-5,5],y:[-5,5],z:[-5,6],sine:[-.95,.95],shear:[-2,2]});
  if(!['rotation','oblique'].includes(s.mode))s.mode='rotation';
  const c=canvas(ui,720,510,ui.t('Сумма шагов базиса','Sum of basis steps'));
  const selection=addSelect(ui.controls,{label:ui.t('Базис','Basis'),value:s.mode,options:[
    {value:'rotation',label:ui.t('Перпендикулярные единичные оси','Perpendicular unit axes')},
    {value:'oblique',label:ui.t('Косой базис','Oblique basis')}],onChange:v=>{s.mode=v;draw();}});
  function draw(){
    selection.value=s.mode;const co=Math.sqrt(1-s.sine*s.sine);
    for(const [key,visible] of [['sine',s.mode==='rotation'],['shear',s.mode==='oblique']]){
      const field=ui.controls.querySelector('[data-parameter="'+key+'"]');if(field)field.hidden=!visible;
    }
    const B=s.mode==='rotation'?[[co,0,s.sine],[0,1,0],[-s.sine,0,co]]:[[1,s.shear,0],[0,1,0],[0,0,1]];
    const d=[s.x,s.y,s.z],bt=matVec(transpose(B),d),q=s.mode==='rotation'?bt:[d[0]-s.shear*d[1],d[1],d[2]];
    const axes=transpose(B),steps=axes.map((v,i)=>scale(v,q[i])),path=[[0,0,0]];
    for(const v of steps)path.push(add(path.at(-1),v));
    const k=s.mode==='rotation'?2:1,ctx=blank(c);
    text(ctx,ui.t('Мировые оси: ','World axes: ')+(k===2?'x, z':'x, y'),25,32,24);
    const points=[...path,...axes].map(p=>[p[0],p[k]]),map=plot(ctx,{x:45,y:60,w:620,h:400},points,k===1);
    arrow(ctx,map([0,0]),map([d[0],d[k]]),'#a8b5c6',7);
    for(let i=0;i<3;i++){arrow(ctx,map([path[i][0],path[i][k]]),map([path[i+1][0],path[i+1][k]]),[palette.green,palette.orange,palette.violet][i]);
      if(norm([axes[i][0],axes[i][k]])>.1){arrow(ctx,map([0,0]),map([axes[i][0],axes[i][k]]),palette.blue,2);point(ctx,map([axes[i][0],axes[i][k]]),'b'+(i+1),palette.blue);}}
    point(ctx,map([d[0],d[k]]),'d',palette.ink);
    stats(ui,[['B',matrix(B)],['d',tuple(d)+' m'],['q',tuple(q)+' m'],['Bq',tuple(matVec(B,q))+' m'],
      ['Bᵀd',tuple(bt)+' m'],['‖d‖² / ‖q‖²',fmt(dot(d,d))+' / '+fmt(dot(q,q))],
      [ui.t('Обратный переход','Inverse mapping'),s.mode==='rotation'?'q = Bᵀd':ui.t('qx = dx − shear × dy; qy = dy; qz = dz','qx = dx − shear × dy; qy = dy; qz = dz')]]);
  }
  for(const axis of ['x','y','z'])control(ui,s,axis,'Стрелка d · '+axis+', м','Displacement d · '+axis+', m',-5,axis==='z'?6:5,.1,draw);
  control(ui,s,'sine','Компонента b₃ по x','Component of b₃ along x',-.95,.95,.01,draw);
  control(ui,s,'shear','Наклон косого базиса','Oblique basis shear',-2,2,.1,draw);
  ui.footer.textContent=ui.t('В ортонормированном режиме b₃=(s,0,√(1−s²)). В косом режиме второй столбец равен (shear,1,0), а длины координат уже не равны физическим длинам.',
    'In orthonormal mode b₃=(s,0,√(1−s²)). In oblique mode the second column is (shear,1,0), and coordinate lengths no longer equal physical lengths.');
  reset(ui,s,defaults,draw);draw();return end(ui,s);
}

export function mountPose(host,lang='ru',saved={}){
  const ui=setup(host,lang,'Поза и обратный переход','Pose and the reverse mapping',
    'Камера вращается вокруг своего центра. Столбцы Rcw показывают её оси в мире.',
    'The camera rotates about its own centre. Columns of Rcw are its axes in world coordinates.');
  const defaults={angle:30,cx:1,cy:0,cz:0,px:2,py:1,pz:4},s=state(defaults,saved,{angle:[-180,180],cx:[-3,3],cy:[-3,3],cz:[-3,3],px:[-4,6],py:[-4,6],pz:[-4,6]});
  const c=canvas(ui,720,520,ui.t('Поза камеры сверху','Camera pose from above'));
  function draw(){
    const R=yaw(s.angle),C=[s.cx,s.cy,s.cz],P=[s.px,s.py,s.pz],d=sub(P,C),pc=matVec(transpose(R),d),t=scale(matVec(transpose(R),C),-1),recovered=add(matVec(R,pc),C),ctx=blank(c);
    const right=add(C,scale(transpose(R)[0],2)),forward=add(C,scale(transpose(R)[2],2));
    text(ctx,ui.t('Сверху: мировой x, z','Top: world x, z'),25,32,24);
    const map=plot(ctx,{x:45,y:60,w:620,h:390},[C,P,right,forward].map(v=>[v[0],v[2]]));
    line(ctx,map([C[0],C[2]]),map([P[0],P[2]]),'#96a7bd',2,[6,5]);
    arrow(ctx,map([C[0],C[2]]),map([right[0],right[2]]),palette.orange);
    arrow(ctx,map([C[0],C[2]]),map([forward[0],forward[2]]),palette.green);
    point(ctx,map([C[0],C[2]]),'C',palette.blue);point(ctx,map([P[0],P[2]]),'P');
    text(ctx,ui.t('Оранжевый: вправо · зелёный: вперёд','Orange: right · green: forward'),25,493,22);
    stats(ui,[[ui.t('Радианы','Radians'),fmt(s.angle)+' × π / 180 = '+fmt(s.angle*Math.PI/180)],
      ['Rcw',matrix(R)],['Pw − C',tuple(d)+' m'],['Pc = Rcwᵀ(Pw − C)',tuple(pc)+' m'],['t = −RcwᵀC',tuple(t)+' m'],
      [ui.t('Проверка обратно','Round-trip check'),tuple(recovered)+' m'],
      [ui.t('Глубина','Depth'),fmt(pc[2])+' m · '+(pc[2]>0?ui.t('впереди','in front'):ui.t('не перед камерой','not in front'))]]);
  }
  control(ui,s,'angle','Поворот вокруг y, градусы','Rotation around y, degrees',-180,180,1,draw);
  for(const [prefix,ru,en,min,max] of [['c','Камера C','Camera C',-3,3],['p','Точка P','Point P',-4,6]])
    for(const axis of ['x','y','z'])control(ui,s,prefix+axis,ru+' · '+axis+', м',en+' · '+axis+', m',min,max,.1,draw);
  reset(ui,s,defaults,draw);draw();return end(ui,s);
}

function distortionParts(x,y,k){
  const r2=x*x+y*y,[k1,k2,p1,p2]=k;
  return [1+k1*r2+k2*r2*r2,2*p1*x*y+p2*(r2+2*x*x),p1*(r2+2*y*y)+2*p2*x*y];
}
function inversePoint(xd,yd,k,iterations=30){
  let x=xd,y=yd;
  for(let n=0;n<iterations;n++){
    const [a,tx,ty]=distortionParts(x,y,k);
    if(Math.abs(a)<1e-12||!Number.isFinite(a)||Math.abs(x)>10||Math.abs(y)>10)return {point:[NaN,NaN],residual:Infinity};
    const nx=(xd-tx)/a,ny=(yd-ty)/a;x=nx;y=ny;
  }
  const predicted=distortNormalized([x,y],k);
  return {point:[x,y],residual:Math.hypot(predicted[0]-xd,predicted[1]-yd)};
}
function sample(image,w,h,u,v,mask=null){
  if(!Number.isFinite(u)||!Number.isFinite(v)||u<0||u>w-1||v<0||v>h-1)return {value:0,valid:false};
  const x=Math.floor(u),y=Math.floor(v),x1=Math.min(w-1,x+1),y1=Math.min(h-1,y+1),a=u-x,b=v-y;
  const indices=[y*w+x,y*w+x1,y1*w+x,y1*w+x1],weights=[(1-a)*(1-b),a*(1-b),(1-a)*b,a*b];
  let value=0;
  for(let i=0;i<4;i++){if(mask&&!mask[indices[i]]&&weights[i]>1e-12)return {value:0,valid:false};value+=weights[i]*image[indices[i]];}
  return {value,valid:true};
}
function greyImage(c,data,w,h){
  c.width=w;c.height=h;const ctx=c.getContext('2d'),image=ctx.createImageData(w,h);
  for(let i=0;i<w*h;i++){const v=Math.round(255*Math.max(0,Math.min(1,data[i])));image.data.set([v,v,v,255],i*4);}
  ctx.putImageData(image,0,0);
}
function imagePanel(parent,title){
  const figure=el('figure','geometry-preview'),caption=el('figcaption','',title),c=el('canvas');c.setAttribute('role','img');c.setAttribute('aria-label',title);
  figure.append(caption,c);parent.append(figure);return c;
}
function previewDistortion(k,iterations){
  const w=160,h=120,f=160,cx=79.5,cy=59.5,n=w*h;
  const ideal=new Float64Array(n),observed=new Float64Array(n),corrected=new Float64Array(n),mask=new Uint8Array(n);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++)ideal[y*w+x]=(x%16<1||y%12<1)?.15:.9;
  let count=0,error=0;
  for(let v=0;v<h;v++)for(let u=0;u<w;u++){
    const i=v*w+u,inv=inversePoint((u-cx)/f,(v-cy)/f,k,iterations),p=sample(ideal,w,h,inv.point[0]*f+cx,inv.point[1]*f+cy);
    if(p.valid&&inv.residual*800<.001){observed[i]=p.value;mask[i]=1;}
  }
  for(let v=0;v<h;v++)for(let u=0;u<w;u++){
    const i=v*w+u,d=distortNormalized([(u-cx)/f,(v-cy)/f],k),p=sample(observed,w,h,d[0]*f+cx,d[1]*f+cy,mask);
    if(p.valid){corrected[i]=p.value;count++;error+=Math.abs(p.value-ideal[i]);}
  }
  return {ideal,observed,corrected,w,h,coverage:count/n,error:count?error/count:NaN};
}
export function mountDistortion(host,lang='ru',saved={}){
  const ui=setup(host,lang,'Дисторсия точки и исправление изображения','Point distortion and image correction',
    'Четыре коэффициента действуют в нормализованных координатах. Входная сетка синтезируется отдельно, затем каждый пиксель выхода ищет свой источник.',
    'Four coefficients act on normalized coordinates. The input grid is synthesized first; each output pixel then looks up its source.');
  const defaults={x:.4,y:.3,k1:-.2,k2:.03,p1:.001,p2:-.002,iterations:30};
  const s=state(defaults,saved,{x:[-1.1,1.1],y:[-.8,.8],k1:[-1,.5],k2:[-.2,.2],p1:[-.02,.02],p2:[-.02,.02],iterations:[1,40]});
  const c=canvas(ui,720,580,ui.t('Идеальная и искажённая сетка 800 × 600','Ideal and distorted grid at 800 × 600'));
  const images=el('div','geometry-image-grid');ui.view.append(images);
  const idealImage=imagePanel(images,ui.t('Идеальная сетка','Ideal grid')),observedImage=imagePanel(images,ui.t('Искажённый вход','Distorted input')),
    correctedImage=imagePanel(images,ui.t('Исправленный выход','Corrected output'));
  let previewKey='',preview=null;
  function draw(){
    const k=[s.k1,s.k2,s.p1,s.p2],iterations=Math.round(s.iterations),r2=s.x*s.x+s.y*s.y,
      [a,tx,ty]=distortionParts(s.x,s.y,k),d=distortNormalized([s.x,s.y],k),inv=inversePoint(d[0],d[1],k,iterations);
    const idealPixel=[800*s.x+399.5,800*s.y+299.5],pixel=[800*d[0]+399.5,800*d[1]+299.5],
      inversePixel=inv.point.map((v,i)=>800*v+[399.5,299.5][i]),ctx=blank(c);
    text(ctx,ui.t('Серый: идеал · зелёный: дисторсия','Grey: ideal · green: distorted'),22,31,23);
    const map=p=>[40+(p[0]+.5)*.8,60+(p[1]+.5)*.8];
    ctx.save();ctx.beginPath();ctx.rect(40,60,640,480);ctx.clip();
    function curve(points,color,width){
      ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=width;
      points.forEach((p,i)=>{const q=map(p);if(i)ctx.lineTo(...q);else ctx.moveTo(...q);});ctx.stroke();
    }
    for(const horizontal of [true,false])for(let grid=0;grid<=(horizontal?10:12);grid++){
      const fixed=horizontal?-.375+.075*grid:-.5+grid/12,ideal=[],warped=[];
      for(let j=0;j<=100;j++){
        const x=horizontal?-.5+j/100:fixed,y=horizontal?fixed:-.375+.75*j/100,dist=distortNormalized([x,y],k);
        ideal.push([800*x+399.5,800*y+299.5]);warped.push([800*dist[0]+399.5,800*dist[1]+299.5]);
      }
      curve(ideal,'#d3dde9',1.1);curve(warped,palette.green,1.8);
    }
    arrow(ctx,map(idealPixel),map(pixel),palette.orange,3);
    point(ctx,map(idealPixel),'P',palette.blue);point(ctx,map(pixel),'Pd',palette.orange);
    if(inv.point.every(Number.isFinite))point(ctx,map(inversePixel),'P*',palette.violet);
    ctx.restore();ctx.strokeStyle='#90a4bc';ctx.strokeRect(40,60,640,480);
    const outside=idealPixel.some((v,i)=>v<-.5||v>=[799.5,599.5][i]);
    text(ctx,outside?ui.t('Точка за рамкой: расчёт остаётся в таблице','Point outside frame: calculation remains below'):ui.t('P* — результат обратной итерации','P* is the inverse-iteration result'),22,568,22);
    const key=JSON.stringify([k,iterations]);
    if(key!==previewKey){preview=previewDistortion(k,iterations);previewKey=key;
      greyImage(idealImage,preview.ideal,preview.w,preview.h);greyImage(observedImage,preview.observed,preview.w,preview.h);greyImage(correctedImage,preview.corrected,preview.w,preview.h);}
    const radius=Math.max(.625,Math.sqrt(r2));let monotonic=true,previous=0;
    for(let n=1;n<=200;n++){const r=radius*n/200,rr=r*r,current=r*(1+s.k1*rr+s.k2*rr*rr);if(current<previous-1e-9)monotonic=false;previous=current;}
    stats(ui,[['r² = x² + y²',fmt(s.x)+'² + '+fmt(s.y)+'² = '+fmt(r2)],
      ['a = 1 + k1 r² + k2 r⁴',fmt(a,8)],['tx, ty',tuple([tx,ty],8)],['xd, yd',tuple(d,8)],
      [ui.t('Идеальный пиксель','Ideal pixel'),tuple(idealPixel)+' px'],[ui.t('Искажённый пиксель','Distorted pixel'),tuple(pixel)+' px'],
      [ui.t('Обратная оценка x, y','Inverse estimate x, y'),tuple(inv.point,8)],
      [ui.t('Остаток прямой проверки','Forward-check residual'),fmt(inv.residual*800,9)+' px'],
      [ui.t('Ошибка относительно известной точки','Error relative to known point'),fmt(norm(sub(inv.point,[s.x,s.y]))*800,7)+' px'],
      [ui.t('Радиальный ход в проверенной области','Radial mapping over the checked interval'),monotonic?ui.t('Растёт; это ещё не доказательство общей обратимости','Increasing; not a proof of full invertibility'):ui.t('Есть разворот: обратный ответ может быть не единственным','Folds back: the inverse may not be unique')],
      [ui.t('Допустимый выход сетки','Valid grid output'),fmt(preview.coverage*100,2)+'%'],
      [ui.t('Средняя ошибка яркости на допустимом выходе','Mean intensity error on valid output'),fmt(preview.error,6)]]);
  }
  for(const [key,ru,en,min,max,step] of [
    ['x','Идеальная x','Ideal x',-1.1,1.1,.01],['y','Идеальная y','Ideal y',-.8,.8,.01],
    ['k1','Радиальный k1','Radial k1',-1,.5,.01],['k2','Радиальный k2','Radial k2',-.2,.2,.01],
    ['p1','Тангенциальный p1','Tangential p1',-.02,.02,.001],['p2','Тангенциальный p2','Tangential p2',-.02,.02,.001],
    ['iterations','Повторы обратной оценки','Inverse iteration count',1,40,1]])control(ui,s,key,ru,en,min,max,step,draw);
  addButton(ui.controls,ui.t('Пример с двумя ответами','Example with two answers'),()=>{
    Object.assign(s,{x:.9,y:0,k1:-1,k2:0,p1:0,p2:0,iterations:30});for(const key of Object.keys(ui.setters))ui.setters[key](s[key]);draw();
  });
  ui.footer.textContent=ui.t('Превью 160 × 120 использует fx=fy=160, cx=79.5, cy=59.5: это half-pixel уменьшение камеры 800 × 600. Для синтеза входа обращается дисторсия; для исправления выхода применяется прямая модель и билинейное чтение. Чёрный фон — отсутствующие данные. Число повторов влияет на обращение точки и на синтез входной сетки.',
    'The 160 × 120 preview uses fx=fy=160, cx=79.5, cy=59.5: a half-pixel resize of the 800 × 600 camera. Input synthesis inverts distortion; output correction uses forward distortion and bilinear sampling. Black marks missing data. Iteration count affects both the point inverse and input-grid synthesis.');
  reset(ui,s,defaults,draw);draw();return end(ui,s);
}

function frameCanvas(ui,title){
  const figure=el('figure','geometry-frame'),caption=el('figcaption','',title),c=el('canvas','lab-canvas');
  c.width=720;c.height=560;c.setAttribute('role','img');c.setAttribute('aria-label',title);figure.append(caption,c);ui.view.append(figure);return c;
}
function drawFrame(c,width,height,uv,principal,crop=null){
  const ctx=blank(c),margin=42,unit=Math.min((720-2*margin)/width,(560-2*margin)/height),left=(720-width*unit)/2,top=(560-height*unit)/2;
  const map=p=>[left+(p[0]+.5)*unit,top+(p[1]+.5)*unit];
  ctx.fillStyle='#edf3fa';ctx.fillRect(left,top,width*unit,height*unit);
  ctx.strokeStyle='#90a4bc';ctx.lineWidth=2;ctx.strokeRect(left,top,width*unit,height*unit);
  ctx.save();ctx.beginPath();ctx.rect(left,top,width*unit,height*unit);ctx.clip();
  const cross=map(principal);line(ctx,[left,cross[1]],[left+width*unit,cross[1]],'#afc0d3',1,[5,6]);
  line(ctx,[cross[0],top],[cross[0],top+height*unit],'#afc0d3',1,[5,6]);
  if(crop){const [x,y,w,h]=crop;ctx.strokeStyle=palette.green;ctx.lineWidth=3;ctx.strokeRect(left+x*unit,top+y*unit,w*unit,h*unit);}
  if(uv){
    const inside=uv[0]>=-.5&&uv[0]<width-.5&&uv[1]>=-.5&&uv[1]<height-.5;
    const visible=[Math.max(-.5,Math.min(width-.5,uv[0])),Math.max(-.5,Math.min(height-.5,uv[1]))];
    arrow(ctx,cross,map(visible),inside?palette.orange:'#b53c46');point(ctx,map(visible),'P',inside?palette.orange:'#b53c46');
    ctx.restore();text(ctx,tuple(uv,2)+' px',24,542,23,inside?palette.ink:'#b53c46');
  }else {ctx.restore();text(ctx,'Z ≤ 0.001 m',24,542,24,'#b53c46');}
  text(ctx,width+' × '+height,24,28,23);
}

export function mountProjection(host,lang='ru',saved={}){
  const ui=setup(host,lang,'Точка, обрезка, новый размер','Point, crop, new dimensions',
    'Зелёная рамка остаётся 480 × 400. Масштаб вычисляется по размеру выхода; края изображений совмещены.',
    'The green crop stays 480 × 400. Scale follows the output dimensions; outer image edges align.');
  const defaults={x:1,y:.5,z:4,fx:800,fy:800,cx:319.5,cy:239.5,left:80,top:40,outWidth:240,outHeight:200};
  const s=state(defaults,saved,{x:[-3,3],y:[-3,3],z:[-1,10],fx:[100,1600],fy:[100,1600],cx:[0,639],cy:[0,479],left:[0,160],top:[0,80],outWidth:[96,960],outHeight:[80,800]});
  const raw=frameCanvas(ui,ui.t('Исходный кадр и область обрезки','Original frame and crop region')),
    cropped=frameCanvas(ui,ui.t('После обрезки','After cropping')),resized=frameCanvas(ui,ui.t('После изменения размера','After resizing'));
  function draw(){
    const K=[s.fx,s.fy,s.cx,s.cy],W=Math.round(s.outWidth),H=Math.round(s.outHeight),L=Math.round(s.left),T=Math.round(s.top),sx=W/480,sy=H/400;
    const nextK=cropResizeIntrinsics(K,[L,T],[sx,sy]),uv=s.z>.001?[s.fx*s.x/s.z+s.cx,s.fy*s.y/s.z+s.cy]:null;
    const crop=uv?sub(uv,[L,T]):null,output=crop?[(crop[0]+.5)*sx-.5,(crop[1]+.5)*sy-.5]:null;
    drawFrame(raw,640,480,uv,[s.cx,s.cy],[L,T,480,400]);drawFrame(cropped,480,400,crop,[s.cx-L,s.cy-T]);
    drawFrame(resized,W,H,output,nextK.slice(2));
    const inside=uv&&uv[0]>=-.5&&uv[0]<639.5&&uv[1]>=-.5&&uv[1]<479.5;
    stats(ui,[[ui.t('Нормализованные координаты','Normalized coordinates'),uv?tuple([s.x/s.z,s.y/s.z]):'—'],
      ['u, v',uv?tuple(uv)+' px':'—'],[ui.t('Перед камерой / в исходном кадре','In front / inside original frame'),(s.z>.001?'✓':'×')+' / '+(inside?'✓':'×')],
      [ui.t('Масштабы sx, sy','Scales sx, sy'),tuple([sx,sy])],['K′: fx, fy, cx, cy',tuple(nextK)+' px'],
      ['u′ = (u − left + 0.5)sx − 0.5',output?fmt(output[0])+' px':'—'],['v′ = (v − top + 0.5)sy − 0.5',output?fmt(output[1])+' px':'—']]);
  }
  for(const [key,ru,en,min,max,step] of [
    ['x','X камеры, м','Camera X, m',-3,3,.1],['y','Y камеры, м','Camera Y, m',-3,3,.1],['z','Z камеры, м','Camera Z, m',-1,10,.1],
    ['fx','fx, пикс.','fx, px',100,1600,1],['fy','fy, пикс.','fy, px',100,1600,1],
    ['cx','cx, пикс.','cx, px',0,639,.5],['cy','cy, пикс.','cy, px',0,479,.5],
    ['left','Обрезка слева, пикс.','Left crop, px',0,160,1],['top','Обрезка сверху, пикс.','Top crop, px',0,80,1],
    ['outWidth','Ширина выхода, пикс.','Output width, px',96,960,1],['outHeight','Высота выхода, пикс.','Output height, px',80,800,1]])control(ui,s,key,ru,en,min,max,step,draw);
  ui.footer.textContent=ui.t('Красная метка на границе означает проекцию за кадром; координата в расчёте остаётся настоящей. При Z ≤ 0.001 м деление не выполняется. Обрезка и размеры выхода округляются до целых пикселей.',
    'A red boundary marker means the projection is outside the frame; the readout retains its actual coordinate. Division is skipped at Z ≤ 0.001 m. Crop offsets and output dimensions are rounded to integer pixels.');
  reset(ui,s,defaults,draw);draw();return end(ui,s);
}

export function mountRays(host,lang='ru',saved={}){
  const ui=setup(host,lang,'Пересечение двух известных лучей','Intersection of two known rays',
    'Камеры параллельны. Ошибка меняет наблюдение справа, а не положение настоящей точки.',
    'The cameras are parallel. Error changes the right observation, not the true point.');
  const defaults={baseline:.2,depth:4,x:.3,y:.1,error:0,vertical:0,scale:1},s=state(defaults,saved,{
    baseline:[0,.6],depth:[1,20],x:[-.5,1],y:[-.3,.5],error:[-5,5],vertical:[-3,3],scale:[.5,3]});
  const c=canvas(ui,720,570,ui.t('Луч слева, луч справа и настоящая точка','Left ray, right ray, and true point'));
  function draw(){
    const b=s.baseline*s.scale,z=s.depth*s.scale,X=s.x*s.scale,Y=s.y*s.scale,f=800,cx=319.5,cy=239.5;
    const ul=f*X/z+cx,ur=f*(X-b)/z+cx+s.error,vl=f*Y/z+cy,vr=vl+s.vertical,d=ul-ur;
    const depth=b>0&&d>0?f*b/d:null,valid3d=depth!==null&&Math.abs(s.vertical)<1e-10;
    const p=[X,Y,z],left=[0,0,0],right=[b,0,0],rL=[(ul-cx)/f,(vl-cy)/f,1],rR=[(ur-cx)/f,(vr-cy)/f,1];
    const ctx=blank(c),displayDepth=Math.max(z*1.15,depth!==null?Math.min(depth,z*1.8):z*1.15);
    const endpoints=[scale(rL,displayDepth),add(right,scale(rR,displayDepth))];
    text(ctx,ui.t('Вид сверху · x, z (м)','Top view · x, z (m)'),25,32,24);
    const map=plot(ctx,{x:45,y:60,w:620,h:385},[[0,0],[b,0],[X,z],...endpoints.map(v=>[v[0],v[2]])]);
    arrow(ctx,map([0,0]),map([endpoints[0][0],endpoints[0][2]]),palette.blue);
    arrow(ctx,map([b,0]),map([endpoints[1][0],endpoints[1][2]]),palette.green);
    point(ctx,map([0,0]),'L',palette.blue);point(ctx,map([b,0]),'R',palette.green);point(ctx,map([X,z]),'P',palette.orange);
    if(depth!==null&&depth<=displayDepth)point(ctx,map([(ul-cx)/f*depth,depth]),valid3d?'P*':'x,z',palette.violet);
    text(ctx,'vL = '+fmt(vl)+' px; vR = '+fmt(vr)+' px',25,493,23);
    text(ctx,Math.abs(s.vertical)<1e-10?ui.t('Строки совпадают','Rows agree'):ui.t('Строки разные: точного 3D-пересечения нет','Different rows: no exact 3D intersection'),25,535,22,
      Math.abs(s.vertical)<1e-10?palette.green:'#b53c46');
    stats(ui,[['(uL, vL)',tuple([ul,vl])+' px'],['(uR, vR)',tuple([ur,vr])+' px'],['d = uL − uR',fmt(d)+' px'],
      [ui.t('Известная база','Known baseline'),fmt(b)+' m'],
      [ui.t('Глубина по горизонтальной формуле','Depth from horizontal formula'),depth!==null?fmt(f)+' × '+fmt(b)+' / '+fmt(d)+' = '+fmt(depth)+' m':'—'],
      [ui.t('Восстановленная точка','Recovered point'),valid3d?tuple(scale(rL,depth))+' m':ui.t('Нет точного решения в этом опыте','No exact solution in this experiment')],
      [ui.t('Глубина / расстояние настоящей точки','True point depth / distance'),fmt(z)+' / '+fmt(norm(p))+' m']]);
  }
  for(const [key,ru,en,min,max,step] of [
    ['baseline','База до масштаба, м','Baseline before scaling, m',0,.6,.01],['depth','Глубина до масштаба, м','Depth before scaling, m',1,20,.1],
    ['x','X точки до масштаба, м','Point X before scaling, m',-.5,1,.01],['y','Y точки до масштаба, м','Point Y before scaling, m',-.3,.5,.01],
    ['error','Ошибка u справа, пикс.','Right u error, px',-5,5,.1],['vertical','Ошибка v справа, пикс.','Right v error, px',-3,3,.1],
    ['scale','Масштаб всей сцены','Whole-scene scale',.5,3,.1]])control(ui,s,key,ru,en,min,max,step,draw);
  ui.footer.textContent=ui.t('Масштаб умножает и базу, и точку: пиксели не меняются. Нулевая база и неположительная диспаратность не дают конечной положительной глубины. При разных строках число из горизонтальной формулы не является решением двух 2D-наблюдений.',
    'Scale multiplies both baseline and point: pixels stay fixed. A zero baseline or nonpositive disparity gives no finite positive depth. With different rows, the horizontal estimate does not solve both 2D observations.');
  reset(ui,s,defaults,draw);draw();return end(ui,s);
}
