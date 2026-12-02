import {makeLab,el,addSelect,addButton} from './shared.js';
import {number,stats} from './reconstruction.js';
import {sensorSampling,sampleBoxStripes,fieldOfView,fieldWidth,imageDistance,defocusCircle,depthOfField,
  exposureRatio,motionBlur,rollingShutterOffset,sensorSignal,sampleSensor,linearToSrgb,srgbToLinear,whiteBalance} from '../camera-math.js';

const fmt=(x,n=3)=>Number.isFinite(x)?Number(x.toFixed(n)).toString():'∞';
const blue='#345cbb',orange='#cf7345',ink='#283e53',gray='#9aaebf';
const clamp=x=>Math.min(1,Math.max(0,x));
function setup(host,lang,ru,en,subRu,subEn) {
  const t=(a,b)=>lang==='en'?b:a,ui=makeLab(host,{lang,title:t(ru,en),subtitle:t(subRu,subEn),tag:t('ОПЫТ','EXPERIMENT')});
  if (!document.querySelector('[data-camera-css]')) {
    const link=el('link');link.rel='stylesheet';link.href=new URL('./camera.css',import.meta.url);link.dataset.cameraCss='';document.head.append(link);
  }
  ui.root.classList.add('camera-lab');ui.t=t;
  ui.images=el('div','camera-images');ui.view.append(ui.images);
  return ui;
}
function panel(ui,title,width=600,height=220,pixelated=false) {
  const figure=el('figure'),caption=el('figcaption','',title),canvas=el('canvas',pixelated?'camera-pixels':'');
  canvas.width=width;canvas.height=height;canvas.setAttribute('role','img');canvas.setAttribute('aria-label',title);
  figure.append(caption,canvas);ui.images.append(figure);canvas.caption=caption;return canvas;
}
function begin(canvas) {
  const ctx=canvas.getContext('2d');ctx.clearRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#f7f9fb';ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.font='22px system-ui';ctx.fillStyle=ink;ctx.lineWidth=2;return ctx;
}
function line(ctx,x,y,x2,y2,color=ink,width=2) {
  ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.moveTo(x,y);ctx.lineTo(x2,y2);ctx.stroke();
}
function choose(ui,label,options,value,change) {
  return addSelect(ui.controls,{label,value,options:options.map(([value,label])=>({value,label})),onChange:change});
}
function finish(ui,state) {return {getState:()=>({...state}),destroy:()=>ui.root.remove()};}
function monochrome(canvas,values) {
  const h=values.length,w=values[0].length;canvas.width=w;canvas.height=h;
  const ctx=canvas.getContext('2d'),image=ctx.createImageData(w,h);
  for(let y=0;y<h;y++) for(let x=0;x<w;x++) {
    const v=Math.round(255*clamp(values[y][x])),i=4*(y*w+x);image.data[i]=image.data[i+1]=image.data[i+2]=v;image.data[i+3]=255;
  }
  ctx.putImageData(image,0,0);
}

export function mountSensor(host,lang='ru',saved={}) {
  const ui=setup(host,lang,'Сколько деталей помещается в пиксель','How much detail fits inside a pixel',
    'Полосы остаются на месте, меняется сетка измерений. Серый пиксель может содержать и белую, и чёрную часть.',
    'The stripes stay in place while the measurement grid changes. A gray pixel can contain both a white part and a black part.');
  const t=ui.t,s={width:36,pixels:16,cycles:3,phase:.17,mode:'average',probe:0,...saved};
  const source=panel(ui,t('Исходные прямоугольные полосы','Original rectangular stripes'),600,130);
  const sampled=panel(ui,t('Записанные значения, увеличенные без сглаживания','Recorded values, enlarged without smoothing'),8,2,true);
  const graph=panel(ui,t('Число в каждой ячейке','The number in each cell'),600,170);
  number(ui,t('Ширина сенсора, мм','Sensor width, mm'),s.width,12,36,1,v=>{s.width=v;draw();});
  number(ui,t('Ячеек по ширине','Cells across the width'),s.pixels,2,64,1,v=>{s.pixels=Math.round(v);draw();});
  number(ui,t('Периодов полос','Stripe periods'),s.cycles,1,64,1,v=>{s.cycles=v;draw();});
  number(ui,t('Сдвиг в долях периода','Shift in periods'),s.phase,0,1,.01,v=>{s.phase=v;draw();});
  choose(ui,t('Что измеряется','Measurement'),[['average',t('Среднее по площади','Area average')],['center',t('Только центр ячейки','Cell center only')]],s.mode,v=>{s.mode=v;draw();});
  number(ui,t('Положение метки, доля ширины','Marked position, fraction of width'),s.probe,0,1,.01,v=>{s.probe=v;draw();});
  ui.footer.textContent=t('Это модель одного ряда монохромного сенсора. Усреднение уменьшает мелкие детали, но не устраняет любой муар. Цветные фильтры и оптическое размытие здесь выключены.',
    'This models one row of a monochrome sensor. Averaging attenuates fine detail but does not eliminate every alias. Color filters and optical blur are absent.');
  function draw() {
    const fractions=sampleBoxStripes(s.pixels,s.cycles,s.phase,s.mode==='average'),values=fractions.map(x=>.1+.8*x),pitch=sensorSampling(s.width,s.pixels);
    const ctx=begin(source),reference=sampleBoxStripes(600,s.cycles,s.phase,false);
    for(let x=0;x<600;x++){ctx.fillStyle=reference[x]?'#e6e6e6':'#1a1a1a';ctx.fillRect(x,0,1,130);}
    for(let x=0;x<=s.pixels;x++) line(ctx,x*600/s.pixels,0,x*600/s.pixels,130,'#cf7345',1.5);
    const selected=Math.min(s.pixels-1,Math.floor(s.probe*s.pixels));ctx.strokeStyle=orange;ctx.lineWidth=5;ctx.strokeRect(selected*600/s.pixels+2,2,600/s.pixels-4,126);
    monochrome(sampled,Array.from({length:Math.max(2,Math.round(s.pixels/6))},()=>values));
    const g=begin(graph),w=540/s.pixels;
    line(g,35,132,580,132,gray);line(g,35,20,35,132,gray);g.fillStyle=ink;g.fillText('1',6,32);g.fillText('0',6,137);
    values.forEach((v,i)=>{g.fillStyle=i===selected?orange:blue;g.fillRect(36+i*w,132-100*v,Math.max(1,w-2),100*v);});
    stats(ui,[[t('Размер ячейки','Cell pitch'),`${fmt(s.width)} mm ÷ ${s.pixels} = ${fmt(pitch.pitch_mm)} mm = ${fmt(pitch.pitch_um)} µm`],
      [t('Полный период полосы','One stripe period'),`${fmt(s.width)} mm ÷ ${fmt(s.cycles)} = ${fmt(s.width/s.cycles)} mm`],
      [t('Ячейка под меткой','Marked cell'),`${selected} · [${fmt(selected/s.pixels)}, ${fmt((selected+1)/s.pixels)}]`],
      [t('Доля светлой полосы','Bright-strip fraction'),fmt(fractions[selected],4)],
      [t('Записанная яркость','Recorded intensity'),`0.1 + (0.9 − 0.1) × ${fmt(fractions[selected],4)} = ${fmt(values[selected],4)}`],
      [t('Смысл числа','Meaning of the value'),s.mode==='average'?t('Доля белой площади внутри ячейки','Fraction of white area inside the cell'):t('Цвет одной точки в центре','Color at one center point')]]);
    sampled.setAttribute('aria-label',t('Измеренные яркости: ','Measured intensities: ')+values.slice(0,16).map(v=>fmt(v,2)).join(', '));
  }
  draw();return finish(ui,s);
}

export function mountField(host,lang='ru',saved={}) {
  const ui=setup(host,lang,'Объектив, сенсор и границы кадра','Lens, sensor and the frame',
    'Фокусное расстояние меняет границы кадра. При перемещении камеры меняется ещё и соотношение ближних и дальних предметов.',
    'Focal length changes the frame boundaries. Moving the camera also changes the relative size of near and far objects.');
  const t=ui.t,s={focal:50,sensor:36,distance:3,crop:1,resolution:600,...saved};
  const cone=panel(ui,t('Вид сверху: границы кадра на плоскости предмета','Top view: frame edges on the subject plane'),600,240);
  const frame=panel(ui,t('Три метки на разной глубине','Three markers at different depths'),600,300);
  number(ui,t('Фокусное расстояние, мм','Focal length, mm'),s.focal,18,100,1,v=>{s.focal=v;draw();});
  number(ui,t('Ширина сенсора, мм','Sensor width, mm'),s.sensor,12,36,1,v=>{s.sensor=v;draw();});
  number(ui,t('До передней плоскости, м','Distance to near plane, m'),s.distance,1,6,.1,v=>{s.distance=v;draw();});
  number(ui,t('Коэффициент кропа','Crop factor'),s.crop,1,2,.1,v=>{s.crop=v;draw();});
  choose(ui,t('Ширина записанного кадра, пикс.','Recorded image width, px'),[150,300,600].map(v=>[String(v),String(v)]),String(s.resolution),v=>{s.resolution=+v;draw();});
  ui.footer.textContent=t('Геометрическая модель прямолинейного объектива с фокусировкой вдаль. Кроп оставляет центральную часть сенсора; уменьшение разрешения меняет сетку, сохраняя тот же угол обзора. Дисторсия и focus breathing пока отсутствуют.',
    'A rectilinear lens at distant focus. Cropping keeps the central sensor region; resizing changes the grid while keeping the field of view. Distortion and focus breathing are absent.');
  function draw() {
    const active=s.sensor/s.crop,angle=fieldOfView(s.focal,active),width=fieldWidth(s.focal,active,s.distance);
    const ctx=begin(cone),worldScale=Math.min(460/s.distance,98/(width/2)),half=width*worldScale/2,end=58+s.distance*worldScale;
    ctx.fillStyle='#e5edf9';ctx.beginPath();ctx.moveTo(58,118);ctx.lineTo(end,118-half);ctx.lineTo(end,118+half);ctx.closePath();ctx.fill();
    line(ctx,58,118,end,118-half,blue,3);line(ctx,58,118,end,118+half,blue,3);line(ctx,end,118-half,end,118+half,orange,4);
    ctx.fillStyle=ink;ctx.fillRect(35,102,30,32);ctx.fillText(`${fmt(angle,1)}°`,95,126);ctx.fillText(`${fmt(width)} m`,Math.min(430,end-50),228);ctx.fillText(`${fmt(s.distance)} m`,245,28);
    frame.width=s.resolution;frame.height=s.resolution/2;const c=begin(frame),scale=s.resolution/600;c.scale(scale,scale);
    c.strokeStyle='#d9e2e9';for(let x=0;x<600;x+=50)line(c,x,0,x,300,'#d9e2e9',1);
    const markers=[{x:-.35,z:0,color:orange},{x:0,z:.7,color:blue},{x:.45,z:1.6,color:'#4d8878'}];
    for(const m of markers.toReversed()) {
      const depth=s.distance+m.z,pxPerM=600*s.focal/active/depth,x=300+m.x*pxPerM,size=.22*pxPerM;
      c.fillStyle=m.color;c.fillRect(x-size/2,150-size/2,size,size);c.strokeStyle='#fff';c.lineWidth=Math.max(1,size*.035);c.strokeRect(x-size*.3,150-size*.3,size*.6,size*.6);
    }
    const nearPixels=.22*s.focal/active/s.distance*s.resolution,farPixels=.22*s.focal/active/(s.distance+1.6)*s.resolution;
    stats(ui,[[t('Активная ширина сенсора','Active sensor width'),`${fmt(s.sensor)} ÷ ${fmt(s.crop)} = ${fmt(active)} mm`],
      [t('Поле на передней плоскости','Field on the near plane'),`${fmt(s.distance)} m × ${fmt(active)} mm ÷ ${fmt(s.focal)} mm = ${fmt(width)} m`],
      [t('Угол обзора','Field of view'),`${fmt(angle,2)}°`],
      [t('Две метки шириной 0.22 м','Two markers, each 0.22 m wide'),`${t('ближняя','near')}: ${fmt(nearPixels,1)} px · ${t('дальняя','far')}: ${fmt(farPixels,1)} px`],
      [t('Отношение размеров меток','Marker size ratio'),`${fmt(nearPixels/farPixels,3)} = (${fmt(s.distance)} + 1.6) ÷ ${fmt(s.distance)}`]]);
    frame.setAttribute('aria-label',t('Ближняя и дальняя метки: ','Near and far markers: ')+`${fmt(nearPixels,1)} / ${fmt(farPixels,1)} px`);
  }
  draw();return finish(ui,s);
}

function targetCanvas(letter,color) {
  const c=document.createElement('canvas');c.width=160;c.height=120;const x=c.getContext('2d');x.fillStyle='#f7f9fb';x.fillRect(0,0,160,120);
  x.fillStyle=color;x.fillRect(20,12,120,96);x.fillStyle='#fff';x.font='bold 76px system-ui';x.textAlign='center';x.fillText(letter,80,88);
  for(let i=0;i<10;i++){x.fillStyle=i%2?'#fff':ink;x.fillRect(30+10*i,94,10,9);}return c;
}
function discBlur(canvas,radius) {
  const w=canvas.width,h=canvas.height,source=canvas.getContext('2d').getImageData(0,0,w,h),out=document.createElement('canvas');out.width=w;out.height=h;
  if(radius<.1){out.getContext('2d').putImageData(source,0,0);return out;}
  const image=out.getContext('2d').createImageData(w,h),samples=49,offsets=Array.from({length:samples},(_,i)=>{
    const r=radius*Math.sqrt((i+.5)/samples),a=i*2.399963229728653;return [Math.cos(a)*r,Math.sin(a)*r];});
  for(let y=0;y<h;y++)for(let x=0;x<w;x++) {
    const dest=4*(y*w+x),sum=[0,0,0];
    for(const [dx,dy] of offsets){const xx=Math.round(x+dx),yy=Math.round(y+dy);
      if(xx<0||xx>=w||yy<0||yy>=h){sum[0]+=247;sum[1]+=249;sum[2]+=251;}
      else {const i=4*(yy*w+xx);sum[0]+=source.data[i];sum[1]+=source.data[i+1];sum[2]+=source.data[i+2];}}
    image.data[dest]=sum[0]/samples;image.data[dest+1]=sum[1]/samples;image.data[dest+2]=sum[2]/samples;image.data[dest+3]=255;
  }
  out.getContext('2d').putImageData(image,0,0);return out;
}

export function mountFocus(host,lang='ru',saved={}) {
  const ui=setup(host,lang,'Плоскость фокусировки и размытые точки','Focus plane and blurred points',
    'Оранжевые лучи принадлежат выбранному предмету. Синяя линия — сенсор. График связывает диаметр пятна с дистанцией, а фрагмент ниже показывает, что происходит с деталями.',
    'Orange rays belong to the selected subject. The blue line is the sensor. The graph connects blur diameter to distance, and the crop below shows what happens to detail.');
  const t=ui.t,s={focus:2,object:1.8,aperture:2,focal:50,tolerance:5,...saved};
  const diagrams=el('div');diagrams.style.display='grid';diagrams.style.gridTemplateColumns='repeat(auto-fit,minmax(min(100%,280px),1fr))';diagrams.style.gap='16px';ui.images.append(diagrams);
  const rays=panel(ui,t('Лучевой конус · внизу увеличена область сенсора','Light cone · sensor region enlarged below'),600,340);
  const graph=panel(ui,t('Диаметр кружка для разных дистанций предмета','Blur diameter at different subject distances'),600,340);
  diagrams.append(rays.parentElement,graph.parentElement);
  const near=panel(ui,t('Геометрически резкий эталон','Geometrically sharp reference'),160,120);
  const far=panel(ui,t('Выбранный предмет · тот же увеличенный фрагмент','Selected subject · the same enlarged crop'),160,120);
  const a=targetCanvas('A',orange);
  number(ui,t('Дистанция фокусировки, м','Focus distance, m'),s.focus,1,4,.1,v=>{s.focus=v;draw();});
  number(ui,t('Дистанция предмета, м','Subject distance, m'),s.object,1,4,.1,v=>{s.object=v;draw();});
  number(ui,t('Диафрагменное число N','F-number N'),s.aperture,1.4,16,.1,v=>{s.aperture=v;draw();});
  number(ui,t('Фокусное расстояние, мм','Focal length, mm'),s.focal,18,85,1,v=>{s.focal=v;draw();});
  number(ui,t('Допустимый круг, пикс. сенсора','Acceptable disc, sensor px'),s.tolerance,1,8,.1,v=>{s.tolerance=v;draw();});
  ui.footer.textContent=t('Лучевая схема использует разные масштабы горизонтали и вертикали; нижняя вставка увеличивает малую область вокруг сенсора. Лучи продолжаются и после пересечения. На сенсоре шаг 6 мкм; фрагменты уменьшены в четыре раза. Размытие приближённо усредняет 49 смещений внутри круглого пятна. Масштаб узора закреплён. Дифракция и аберрации не моделируются.',
    'The ray diagram uses different horizontal and vertical scales; its lower inset magnifies a small region around the sensor. Rays continue beyond their intersection. Sensor pitch is 6 µm; the crops are reduced by four. Blur averages 49 offsets inside a disc. Pattern scale stays fixed. Diffraction and aberrations are absent.');
  function draw() {
    const disc=defocusCircle(s.focal,s.aperture,s.focus,s.object,6),limits=depthOfField(s.focal,s.aperture,s.focus,s.tolerance*.006);
    near.getContext('2d').drawImage(a,0,0);far.getContext('2d').drawImage(discBlur(a,disc.diameter_px/8),0,0);
    far.caption.textContent=`${t('Предмет','Subject')} ${fmt(s.object)} m · ${fmt(disc.diameter_px,2)} ${t('пикс. сенсора','sensor px')}`;
    far.setAttribute('aria-label',far.caption.textContent);
    const ctx=begin(rays),sensor=disc.sensor_distance_mm,convergence=disc.image_distance_mm,end=Math.max(sensor,convergence)*1.05,aperture=disc.aperture_mm;
    const X=x=>35+530*x/end,Y=y=>97-y*110/Math.max(aperture,1);
    line(ctx,30,97,575,97,gray,1);line(ctx,X(0),25,X(0),167,ink,4);
    for(const height of [-aperture/2,aperture/2])line(ctx,X(0),Y(height),X(end),Y(height*(1-end/convergence)),orange,3);
    line(ctx,X(sensor),18,X(sensor),172,blue,3);ctx.fillStyle=orange;ctx.beginPath();ctx.arc(X(convergence),97,5,0,Math.PI*2);ctx.fill();
    const radius=aperture/2*Math.abs(1-sensor/convergence);line(ctx,X(sensor),Y(-radius),X(sensor),Y(radius),orange,5);
    ctx.fillStyle=ink;ctx.fillText(`${t('сенсор','sensor')} ${fmt(sensor,3)} mm`,235,18);ctx.fillText(`${t('встреча лучей','ray crossing')} ${fmt(convergence,3)} mm`,215,193);
    // The inset uses the same physical rays, evaluated on a narrow x interval.
    // Independent x/y scales make the small sensor-plane circle visible.
    const span=Math.max(.06,Math.abs(sensor-convergence)*2.4),mid=(sensor+convergence)/2,xmin=mid-span/2,xmax=mid+span/2;
    const maximumHeight=Math.max(.002,...[xmin,xmax].map(x=>Math.abs(aperture/2*(1-x/convergence))));
    const zx=x=>40+520*(x-xmin)/span,zy=y=>263-y*47/maximumHeight;
    ctx.fillStyle='#eef3f8';ctx.fillRect(24,205,552,118);line(ctx,30,263,570,263,gray,1);
    for(const height of [-aperture/2,aperture/2])line(ctx,zx(xmin),zy(height*(1-xmin/convergence)),zx(xmax),zy(height*(1-xmax/convergence)),orange,3);
    line(ctx,zx(sensor),210,zx(sensor),315,blue,3);line(ctx,zx(sensor),zy(-radius),zx(sensor),zy(radius),orange,6);
    line(ctx,zx(sensor)-6,zy(-radius),zx(sensor)+6,zy(-radius),orange,2);line(ctx,zx(sensor)-6,zy(radius),zx(sensor)+6,zy(radius),orange,2);
    ctx.fillStyle=ink;ctx.font='20px system-ui';ctx.fillText(`c = ${fmt(disc.diameter_mm*1000,2)} µm`,38,332);
    const g=begin(graph),tolerance=s.tolerance*6,points=Array.from({length:121},(_,i)=>1+3*i/120);points.push(s.focus,s.object);points.sort((a,b)=>a-b);
    const values=points.map(u=>defocusCircle(s.focal,s.aperture,s.focus,u,6).diameter_mm*1000),maximum=Math.max(tolerance*1.25,...values)*1.1;
    const gx=u=>62+(u-1)*166,gy=c=>278-230*c/maximum;
    g.fillStyle='#e4f1e9';g.fillRect(62,gy(tolerance),498,278-gy(tolerance));
    line(g,62,278,560,278,gray);line(g,62,30,62,278,gray);
    g.beginPath();g.strokeStyle=blue;g.lineWidth=3;points.forEach((u,i)=>{if(!i)g.moveTo(gx(u),gy(values[i]));else g.lineTo(gx(u),gy(values[i]));});g.stroke();
    g.setLineDash([7,6]);line(g,62,gy(tolerance),560,gy(tolerance),'#638473',2);g.setLineDash([]);
    line(g,gx(s.object),278,gx(s.object),gy(disc.diameter_mm*1000),orange,1.5);g.fillStyle=orange;g.beginPath();g.arc(gx(s.object),gy(disc.diameter_mm*1000),6,0,Math.PI*2);g.fill();
    g.fillStyle=ink;g.font='20px system-ui';for(const u of [1,2,3,4])g.fillText(String(u),gx(u)-5,305);
    g.fillText('m',565,305);g.fillText('µm',7,23);g.fillText(fmt(maximum,0),4,52);g.fillText('0',33,282);
    g.fillText(`${t('допуск','tolerance')} ${fmt(tolerance)} µm`,220,25);g.fillStyle=orange;g.fillText(`${fmt(s.object)} m → ${fmt(disc.diameter_mm*1000,2)} µm`,185,332);
    graph.setAttribute('aria-label',`${t('Дистанция предмета','Subject distance')} ${fmt(s.object)} m; c ${fmt(disc.diameter_mm*1000,3)} µm; ${t('допуск','tolerance')} ${fmt(tolerance)} µm`);
    rays.setAttribute('aria-label',`${t('Сенсор','Sensor')} ${fmt(sensor,4)} mm; ${t('пересечение','intersection')} ${fmt(convergence,4)} mm; c ${fmt(disc.diameter_mm*1000,3)} µm`);
    stats(ui,[[t('Диаметр отверстия','Aperture diameter'),`${fmt(s.focal)} ÷ ${fmt(s.aperture)} = ${fmt(disc.aperture_mm)} mm`],
      [t('Линза → сенсор','Lens → sensor'),`${fmt(sensor,4)} mm`],
      [t('Линза → встреча лучей выбранной точки','Lens → selected-point ray intersection'),`${fmt(convergence,4)} mm`],
      [t('Круг выбранного предмета','Selected subject’s disc'),`${fmt(disc.diameter_mm,5)} mm × 1000 = ${fmt(disc.diameter_mm*1000,3)} µm; ÷ 6 µm = ${fmt(disc.diameter_px,3)} px`],
      [t('Интервал при выбранном допуске','Range at the chosen tolerance'),`${fmt(limits.near_m)} … ${fmt(limits.far_m)} m`],
      [t('Допуск определяет «достаточно резко»','Tolerance defines “sharp enough”'),`${fmt(s.tolerance)} px × 0.006 mm = ${fmt(s.tolerance*.006,4)} mm`]]);
  }
  draw();return finish(ui,s);
}

export function mountShutter(host,lang='ru',saved={}) {
  const ui=setup(host,lang,'Движение внутри кадра и между строками','Motion within a frame and between rows',
    'Одна вертикальная метка движется вправо. Выдержка растягивает её след, а задержка чтения строк наклоняет его.',
    'One vertical marker moves to the right. Exposure stretches its trail; the delay between rows tilts it.');
  const t=ui.t,s={speed:600,exposure:10,readout:20,time:.3,fps:25,...saved};
  const global=panel(ui,t('Все строки начинают одновременно','All rows start together'),600,160);
  const rolling=panel(ui,t('Строки начинают по очереди','Rows start in sequence'),600,160);
  const timeline=panel(ui,t('Положения в трёх соседних кадрах','Positions in three adjacent frames'),600,100);
  const warning=el('p','camera-warning');ui.view.append(warning);
  number(ui,t('Скорость метки, пикс./с','Marker speed, px/s'),s.speed,0,600,10,v=>{s.speed=v;draw();});
  number(ui,t('Выдержка, мс','Exposure, ms'),s.exposure,1,40,1,v=>{s.exposure=v;draw();});
  number(ui,t('Считывание от первой до последней строки, мс','First-to-last row readout, ms'),s.readout,0,50,1,v=>{s.readout=v;draw();});
  number(ui,t('Момент начала кадра, с','Frame start time, s'),s.time,0,.5,.01,v=>{s.time=v;draw();});
  number(ui,t('Частота кадров, кадров/с','Frame rate, frames/s'),s.fps,10,120,1,v=>{s.fps=v;draw();});
  ui.footer.textContent=t('Расчёт предполагает постоянную скорость в координатах изображения. След каждого ряда — среднее положение полосы за выдержку. Частота кадров задаёт расстояние между наблюдениями; она сама по себе не убирает смаз.',
    'The calculation assumes constant image-plane speed. Each row averages the moving stripe over its exposure. Frame rate sets the spacing between observations; it does not remove exposure blur by itself.');
  function draw() {
    const exposure=s.exposure/1000,readout=s.readout/1000,blur=motionBlur(s.speed,exposure),skew=rollingShutterOffset(s.speed,readout,1),x0=80+s.speed*s.time;
    for(const [canvas,delay] of [[global,0],[rolling,readout]]) {
      const ctx=begin(canvas);for(let x=0;x<600;x+=40)line(ctx,x,0,x,160,'#d9e2e9',1);
      const image=ctx.getImageData(0,0,600,160);
      for(let y=10;y<150;y++) {const start=x0+rollingShutterOffset(s.speed,delay,(y-10)/139),end=start+blur;
        for(let x=Math.max(0,Math.floor(start)-5);x<Math.min(600,Math.ceil(end)+5);x++) {
          let coverage=0;for(let k=0;k<32;k++)if(Math.abs(x-(start+blur*(k+.5)/32))<2)coverage+=1/32;
          const i=4*(y*600+x),color=delay?[52,92,187]:[207,115,69];for(let c=0;c<3;c++)image.data[i+c]=image.data[i+c]*(1-coverage)+color[c]*coverage;
        }}ctx.putImageData(image,0,0);
    }
    const tc=begin(timeline);line(tc,40,54,560,54,gray,2);for(const [i,color] of [[-1,gray],[0,orange],[1,blue]]) {
      const x=x0+s.speed*i/s.fps;line(tc,x,22,x,76,color,5);tc.fillStyle=ink;tc.fillText(`${i>0?'+':''}${i}`,x-10,98);
    }
    const impossible=exposure>1/s.fps;warning.hidden=!impossible;warning.textContent=t('Выдержка длиннее интервала кадров. Такая пара не описывает обычную камеру с указанной частотой: выдержка или частота должны измениться.',
      'Exposure exceeds the frame interval. This pair does not describe a regular camera at the stated rate: exposure or frame rate must change.');
    stats(ui,[[t('Время сбора света','Light collection time'),`${fmt(s.exposure)} ms ÷ 1000 = ${fmt(exposure,4)} s`],
      [t('Длина следа','Trail length'),`${fmt(s.speed)} px/s × ${fmt(exposure,4)} s = ${fmt(blur)} px`],
      [t('Сдвиг последней строки','Last-row offset'),`${fmt(s.speed)} px/s × ${fmt(readout,4)} s = ${fmt(skew)} px`],
      [t('Интервал кадров','Frame interval'),`1 ÷ ${fmt(s.fps)} = ${fmt(1/s.fps,4)} s`],
      [t('Перемещение между кадрами','Motion between frames'),`${fmt(s.speed)} ÷ ${fmt(s.fps)} = ${fmt(s.speed/s.fps)} px`]]);
    rolling.setAttribute('aria-label',t('След и построчный сдвиг: ','Trail and row offset: ')+`${fmt(blur)} / ${fmt(skew)} px`);
  }
  draw();return finish(ui,s);
}

function electronPattern(mean,w=96,h=48) {
  return Array.from({length:h},(_,y)=>Array.from({length:w},(_,x)=>{
    if(x>30&&x<66&&y>8&&y<40)return mean; // The central neutral patch matches the ledger.
    const checker=((Math.floor(x/5)+Math.floor(y/5))%2)?1.7:.3;
    return mean*(y>h*.75?2.5:checker);
  }));
}

export function mountNoise(host,lang='ru',saved={}) {
  const ui=setup(host,lang,'Свет, усиление и шум','Light, gain and noise',
    'В центральной серой площадке известно среднее число электронов. Одна и та же структура проходит два измерения.',
    'The central gray patch has a known mean electron count. The same pattern passes through two measurements.');
  const t=ui.t,s={photons:100,exposure:10,aperture:4,iso:100,read:3,mode:'brightness',seed:7,...saved};
  const current=panel(ui,t('Выбранные настройки','Selected settings'),96,48,true),comparison=panel(ui,t('Сравнение при ISO 100','Comparison at ISO 100'),96,48,true);
  const note=el('p','camera-note');ui.view.append(note);
  const pset=number(ui,t('Электроны при 10 мс и f/4','Electrons at 10 ms and f/4'),s.photons,1,1000,1,v=>{s.photons=v;draw();});
  const tset=number(ui,t('Выдержка, мс','Exposure, ms'),s.exposure,1,100,1,v=>{s.exposure=v;draw();});
  const nset=number(ui,t('Диафрагменное число N','F-number N'),s.aperture,1.4,16,.1,v=>{s.aperture=v;draw();});
  const iset=number(ui,t('ISO (базовое 100)','ISO (base 100)'),s.iso,100,1600,100,v=>{s.iso=v;draw();});
  number(ui,t('Шум чтения, электронов RMS','Read noise, electrons RMS'),s.read,0,12,.5,v=>{s.read=v;draw();});
  choose(ui,t('Условие сравнения','Comparison condition'),[['brightness',t('Одинаковая ожидаемая яркость','Same expected brightness')],['photons',t('Одинаковое количество света','Same collected light')]],s.mode,v=>{s.mode=v;draw();});
  addButton(ui.controls,t('25 электронов · ISO 400','25 electrons · ISO 400'),()=>{s.photons=25;s.iso=400;s.exposure=10;s.aperture=4;pset(25);iset(400);tset(10);nset(4);draw();});
  addButton(ui.controls,t('Другое измерение','Another measurement'),()=>{s.seed=(s.seed+1)>>>0;draw();});
  ui.footer.textContent=t('Синтетический монохромный сенсор: ёмкость 1000 электронов, фиксированный шум чтения, ISO только умножает сигнал. Слабый сигнал моделируется распределением Пуассона, от 30 электронов — нормальным приближением; затем добавляется шум чтения. Реальные камеры могут менять шум чтения с ISO. Цветные фильтры, обработка и шумоподавление отсутствуют.',
    'A synthetic monochrome sensor: 1000-electron capacity, fixed read noise, ISO only multiplies the signal. Low counts use Poisson sampling, counts from 30 use a normal approximation; read noise is then added. Real cameras may change read noise with ISO. Color filters, processing and denoising are absent.');
  function draw() {
    const factor=exposureRatio(s.exposure/1000,s.aperture),mean=s.photons*factor,gain=s.iso/100,otherMean=s.mode==='brightness'?mean*gain:mean;
    const a=sensorSignal(mean,s.read,s.iso,100,1000),b=sensorSignal(otherMean,s.read,100,100,1000);
    const shot=sampleSensor(electronPattern(mean),s.read,s.iso,100,1000,s.seed),other=sampleSensor(electronPattern(otherMean),s.read,100,100,1000,s.seed);
    monochrome(current,linearToSrgb(shot.linear));monochrome(comparison,linearToSrgb(other.linear));
    comparison.caption.textContent=s.mode==='brightness'?t('ISO 100 · равный ожидаемый выход','ISO 100 · equal expected output'):t('ISO 100 · такое же количество света','ISO 100 · same collected light');
    note.textContent=t('Сравнение относится к центральной площадке до насыщения. Изображения показаны с sRGB-кодированием; таблица содержит линейный сигнал.',
      'The comparison refers to the central patch before saturation. Images use sRGB encoding; the table reports the linear signal.');
    const clipped=shot.linear.flat().filter(v=>v>=1).length/4608;
    stats(ui,[[t('Множитель собранного света','Collected-light multiplier'),`(${fmt(s.exposure)} ÷ 10) × (4 ÷ ${fmt(s.aperture)})² = ${fmt(factor)}`],
      [t('Средний сигнал центральной площадки','Central-patch mean signal'),`${fmt(s.photons)} × ${fmt(factor)} = ${fmt(mean)} e−`],
      [t('Шум до усиления','Noise before gain'),`√(${fmt(mean)} + ${fmt(s.read)}²) = ${fmt(a.total_noise_e)} e−`],
      [t('Отношение сигнал/шум','Signal-to-noise ratio'),`${fmt(mean)} ÷ ${fmt(a.total_noise_e)} = ${fmt(a.snr)}`],
      [t('Усиление и линейный выход','Gain and linear output'),`${fmt(s.iso)} ÷ 100 = ${fmt(gain)}; ${fmt(Math.min(mean,1000))} × ${fmt(gain)} ÷ 1000 = ${fmt(a.linear_unclipped)}`],
      [t('Сравнение ISO 100','ISO 100 comparison'),`${fmt(otherMean)} e− · SNR ${fmt(b.snr)} · ${t('выход','output')} ${fmt(b.linear)}`],
      [t('Насыщение центральной площадки','Central-patch clipping'),a.well_clipped?t('Превышена ёмкость сенсора','Sensor capacity exceeded'):a.output_clipped?t('Превышен выходной диапазон','Output range exceeded'):t('Нет; SNR относится к измерению до отсечения','None; SNR refers to the measurement before clipping')],
      [t('Доля насыщенных выходных пикселей','Fraction of clipped output pixels'),`${fmt(100*clipped,1)}%`]]);
    current.setAttribute('aria-label',`${t('Средний сигнал','Mean signal')} ${fmt(mean)} e−, SNR ${fmt(a.snr)}, ${t('насыщено','clipped')} ${fmt(100*clipped,1)}%`);
  }
  draw();return finish(ui,s);
}

export function mountColor(host,lang='ru',saved={}) {
  const ui=setup(host,lang,'Линейный свет и числа RGB','Linear light and RGB numbers',
    'Сначала умножаются линейные каналы, затем они кодируются для экрана. Потерянный после отсечения канал уже нельзя восстановить обратным умножением.',
    'Linear channels are multiplied first, then encoded for the display. Multiplying back cannot recover a channel lost to clipping.');
  const t=ui.t,s={red:.2,green:.4,blue:.1,rGain:2,gGain:1,bGain:4,value:.18,...saved};
  const swatches=el('div','camera-swatches');ui.view.prepend(swatches);
  function swatch(title){const item=el('div'),box=el('div','camera-swatch'),label=el('div','camera-swatch-label',title);item.append(box,label);swatches.append(item);return box;}
  const before=swatch(t('Исходные линейные каналы → sRGB','Original linear channels → sRGB')),after=swatch(t('Коэффициенты → отсечение → sRGB','Gains → clipping → sRGB'));
  const graph=panel(ui,t('Одна интенсивность: линейный вход и sRGB-выход','One intensity: linear input and sRGB output'),600,270);
  for(const [key,label] of [['red','R'],['green','G'],['blue','B']])number(ui,t(`Линейный ${label}`,`Linear ${label}`),s[key],0,1,.01,v=>{s[key]=v;draw();});
  for(const [key,label] of [['rGain','R'],['gGain','G'],['bGain','B']])number(ui,t(`Коэффициент ${label}`,`${label} gain`),s[key],.25,4,.05,v=>{s[key]=v;draw();});
  number(ui,t('Интенсивность на графике','Intensity on the plot'),s.value,0,1,.001,v=>{s.value=v;draw();});
  ui.footer.textContent=t('Это наглядная поканальная коррекция в линейном RGB. Полный путь RAW → цвет также зависит от фильтров сенсора, восстановления каналов и цветовой матрицы камеры. sRGB-кодирование не является шумоподавлением или автоматическим HDR.',
    'This is a diagonal adjustment in linear RGB. A complete RAW-to-color pipeline also depends on sensor filters, demosaicing and the camera color matrix. sRGB encoding is neither denoising nor automatic HDR.');
  function draw() {
    const rgb=[s.red,s.green,s.blue],gains=[s.rGain,s.gGain,s.bGain],wb=whiteBalance(rgb,gains),encoded=linearToSrgb(wb.linear),original=linearToSrgb(rgb);
    before.style.backgroundColor=`rgb(${original.map(v=>Math.round(255*v)).join(' ')})`;after.style.backgroundColor=`rgb(${encoded.map(v=>Math.round(255*v)).join(' ')})`;
    const ctx=begin(graph),X=x=>40+530*x,Y=y=>230-195*y;line(ctx,40,230,575,230,gray);line(ctx,40,230,40,25,gray);line(ctx,40,230,570,35,'#b6c6d5',2);
    ctx.beginPath();ctx.strokeStyle=blue;ctx.lineWidth=4;for(let i=0;i<=200;i++){const x=i/200,y=linearToSrgb(x);if(!i)ctx.moveTo(X(x),Y(y));else ctx.lineTo(X(x),Y(y));}ctx.stroke();
    const value=linearToSrgb(s.value);line(ctx,X(s.value),230,X(s.value),Y(value),orange,2);line(ctx,40,Y(value),X(s.value),Y(value),orange,2);
    ctx.fillStyle=orange;ctx.beginPath();ctx.arc(X(s.value),Y(value),6,0,Math.PI*2);ctx.fill();ctx.fillStyle=ink;ctx.fillText('0',17,248);ctx.fillText('1',570,255);ctx.fillText('1',12,42);
    const branch=s.value<=.0031308?`${fmt(s.value,4)} × 12.92`:`1.055 × ${fmt(s.value,4)}^(1/2.4) − 0.055`;
    stats(ui,[[t('Умножение линейных каналов','Multiplication of linear channels'),rgb.map((x,i)=>`${fmt(x)} × ${fmt(gains[i])} = ${fmt(wb.unclipped[i])}`).join('; ')],
      [t('После ограничения 0…1','After limiting to 0…1'),wb.linear.map(x=>fmt(x)).join(', ')],
      [t('Каналы с потерянными светами','Channels with lost highlights'),['R','G','B'].filter((_,i)=>wb.clipped[i]).join(', ')||t('нет','none')],
      [t('Коды для экрана','Display codes'),encoded.map(x=>`${fmt(x,4)} × 255 ≈ ${Math.round(x*255)}`).join('; ')],
      [t('Расчёт точки на графике','Calculation at the plotted point'),`${branch} = ${fmt(value,5)}`],
      [t('Обратное преобразование','Inverse transfer'),`sRGB ${fmt(value,5)} → ${fmt(srgbToLinear(value),5)} ${t('линейного света','linear light')}`]]);
    after.setAttribute('aria-label',t('Коды после коррекции: ','Codes after adjustment: ')+encoded.map(x=>Math.round(255*x)).join(', '));
  }
  draw();return finish(ui,s);
}

function captureTarget(width=96,height=64) {
  return Array.from({length:height},(_,y)=>Array.from({length:width},(_,x)=>{
    if(x>24&&x<64&&y>12&&y<55) {
      if(y>20&&y<45&&x>31&&x<57)return ((Math.floor((x-32)/3)+Math.floor((y-20)/3))%2)?1.5:.5;
      return 1;
    }
    const ring=((x-64)/13)**2+((y-31)/13)**2;
    if(x>=64&&ring<1&&ring>.45)return 1;
    return y>56?.3:.1;
  }));
}
function blurCapture(source,diameter,trail) {
  const height=source.length,width=source[0].length,background=.1;
  const sample=(data,x,y)=>{
    const ix=Math.floor(x),iy=Math.floor(y),fx=x-ix,fy=y-iy;
    const at=(xx,yy)=>xx>=0&&xx<width&&yy>=0&&yy<height?data[yy][xx]:background;
    return (1-fy)*((1-fx)*at(ix,iy)+fx*at(ix+1,iy))+fy*((1-fx)*at(ix,iy+1)+fx*at(ix+1,iy+1));
  };
  let image=source;
  if(diameter>.01) {
    const offsets=Array.from({length:49},(_,i)=>{const r=diameter*.5*Math.sqrt((i+.5)/49),a=i*2.399963229728653;return [r*Math.cos(a),r*Math.sin(a)];});
    image=source.map((row,y)=>row.map((_,x)=>offsets.reduce((sum,[dx,dy])=>sum+sample(source,x+dx,y+dy),0)/49));
  }
  if(trail>.01) {
    const defocused=image;
    image=source.map((row,y)=>row.map((_,x)=>{
      let sum=0;for(let i=0;i<24;i++)sum+=sample(defocused,x+trail*((i+.5)/24-.5),y);return sum/24;
    }));
  }
  return image;
}

export function mountCapture(host,lang='ru',saved={}) {
  const ui=setup(host,lang,'Перед съёмкой: четыре разных причины плохого кадра','Before capture: four different causes of a poor frame',
    'Один плоский узор проходит фокусировку, движение, сбор света и усиление. Предустановки меняют одну причину, оставляя остальные исходными.',
    'One flat pattern passes through focus, motion, light collection and gain. Presets change one cause while keeping the others at their baseline.');
  const t=ui.t,defaults={exposure:.01,speed:100,focus:2,object:2,focal:50,aperture:4,pitch:6,electrons:100,read:3,iso:100,seed:7};
  const s={...defaults,preset:'sharp',...saved},reference=panel(ui,t('Тот же сигнал без размытия и шума','Same signal without blur or noise'),96,64,true),result=panel(ui,t('После оптики, движения и измерения','After optics, motion and measurement'),96,64,true);
  const diagnosis=el('p','camera-note');ui.view.append(diagnosis);const setters={};
  const presets={sharp:{},motion:{speed:400},defocus:{focus:1},noisy:{electrons:25},clipped:{iso:1600}};
  const preset=choose(ui,t('Случай','Case'),[['sharp',t('Исходный кадр','Baseline frame')],['motion',t('Быстрое движение','Fast motion')],['defocus',t('Фокус перед предметом','Focus in front of the subject')],['noisy',t('Мало света','Low light')],['clipped',t('Слишком большой выход','Excessive output gain')],['custom',t('Свои параметры','Custom settings')]],s.preset,v=>{
    if(v!=='custom'){Object.assign(s,defaults,presets[v]);for(const [key,set] of Object.entries(setters))set(s[key]);}s.preset=v;draw();
  });
  for(const [key,label,min,max,step] of [
    ['exposure',t('Выдержка, с','Exposure, s'),.001,.1,.001],
    ['speed',t('Скорость в кадре, пикс./с','Image speed, px/s'),0,600,10],
    ['focus',t('Фокусировка, м','Focus distance, m'),.6,5,.1],
    ['aperture',t('Диафрагменное число N','F-number N'),1.4,16,.1],
    ['electrons',t('Электроны при 0.01 с и f/4','Electrons at 0.01 s and f/4'),1,1000,1],
    ['iso',t('ISO (базовое 100)','ISO (base 100)'),100,1600,100]]) {
    setters[key]=number(ui,label,s[key],min,max,step,v=>{s[key]=v;s.preset='custom';preset.value='custom';draw();});
  }
  addButton(ui.controls,t('Другое измерение','Another measurement'),()=>{s.seed=(s.seed+1)>>>0;draw();});
  addButton(ui.controls,t('Скачать план съёмки JSON','Download capture plan JSON'),()=>{
    const record={format:'gs-course-capture-plan-v1',status:'planned',model:'synthetic-thin-lens-monochrome',
      parameters:{exposure_s:s.exposure,image_speed_px_s:s.speed,focus_distance_m:s.focus,object_distance_m:s.object,
        focal_length_mm:s.focal,f_number:s.aperture,pixel_pitch_um:s.pitch,
        reference_electrons:s.electrons,reference_exposure_s:.01,reference_f_number:4,
        read_noise_e:s.read,iso:s.iso,base_iso:100,full_well_e:1000,seed:s.seed},
      assumptions:['fixed illumination and transmission','flat subject at the object distance','constant image speed',
        'fixed input-referred read noise','ISO is pure gain','synthetic preview is not a captured photograph'],
      observations:[]};
    const url=URL.createObjectURL(new Blob([JSON.stringify(record,null,2)],{type:'application/json'})),a=el('a');a.href=url;a.download='capture-plan.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  ui.footer.textContent=t('Узор синтетический, все его точки лежат в 2 м. Фокусное расстояние 50 мм, шаг сенсора 6 мкм, ёмкость 1000 электронов, шум чтения 3 электрона. Размытие диском и следом вычисляется усреднением; насыщение обрезает накопленный заряд и выход. JSON сохраняет план опыта с единицами, а не результаты настоящей съёмки.',
    'The pattern is synthetic and all its points lie at 2 m. Focal length is 50 mm, sensor pitch 6 µm, capacity 1000 electrons, read noise 3 electrons. Disc and motion blur use averaging; saturation limits collected charge and output. The JSON stores a plan with units, not observations from a real capture.');
  function draw() {
    const factor=exposureRatio(s.exposure,s.aperture),mean=s.electrons*factor,disc=defocusCircle(s.focal,s.aperture,s.focus,s.object,s.pitch),trail=motionBlur(s.speed,s.exposure),signal=sensorSignal(mean,s.read,s.iso,100,1000);
    const target=captureTarget(),blurred=blurCapture(target,disc.diameter_px,trail),capture=sampleSensor(blurred.map(row=>row.map(v=>v*mean)),s.read,s.iso,100,1000,s.seed);
    monochrome(reference,linearToSrgb(target.map(row=>row.map(v=>sensorSignal(v*mean,s.read,s.iso,100,1000).linear))));
    monochrome(result,linearToSrgb(capture.linear));
    const labels=[];if(trail>1.5)labels.push(t('заметный след движения','visible motion trail'));if(disc.diameter_px>2)labels.push(t('круг расфокусировки больше двух пикселей','defocus disc exceeds two pixels'));if(signal.snr<8)labels.push(t('слабое отношение сигнал/шум','low signal-to-noise ratio'));if(signal.well_clipped||signal.output_clipped)labels.push(t('потеря светов после насыщения','highlight loss after clipping'));
    diagnosis.textContent=labels.length?t('В этом опыте: ','In this experiment: ')+labels.join('; ')+'.':t('При этой комбинации след не превышает 1.5 пикселя, круг расфокусировки не больше двух пикселей, SNR не ниже 8. Эти пороги относятся только к этому небольшому опыту.',
      'With this combination, the trail is at most 1.5 pixels, the defocus disc is at most two pixels and SNR is at least 8. These thresholds belong only to this small experiment.');
    stats(ui,[[t('След движения','Motion trail'),`${fmt(s.speed)} px/s × ${fmt(s.exposure,4)} s = ${fmt(trail)} px`],
      [t('Расфокусировка','Defocus disc'),`${fmt(disc.diameter_mm,5)} mm ÷ 0.006 mm = ${fmt(disc.diameter_px)} px`],
      [t('Собранный свет','Collected light'),`${fmt(s.electrons)} × (${fmt(s.exposure,4)} ÷ 0.01) × (4 ÷ ${fmt(s.aperture)})² = ${fmt(mean)} e−`],
      [t('Сигнал/шум до насыщения','Signal/noise before clipping'),`${fmt(mean)} ÷ √(${fmt(mean)} + 3²) = ${fmt(signal.snr)}`],
      [t('Линейный выход средней площадки','Mean-patch linear output'),`${fmt(signal.linear_unclipped)} → ${fmt(signal.linear)}`],
      [t('Насыщение средней площадки','Mean-patch clipping'),signal.well_clipped?t('Ёмкость сенсора','Sensor capacity'):signal.output_clipped?t('Выходной диапазон','Output range'):t('Нет','None')]]);
    result.setAttribute('aria-label',`${t('След','Trail')} ${fmt(trail)} px; ${t('круг','disc')} ${fmt(disc.diameter_px)} px; SNR ${fmt(signal.snr)}`);
  }
  draw();return finish(ui,s);
}
