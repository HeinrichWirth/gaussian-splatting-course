import {makeLab,el,addButton,addSelect} from './shared.js';
import * as m from '../render-foundations.js';
import {linearToSrgb} from '../camera-math.js';

const blue='#425cd6',orange='#d77a49',ink='#283e53';
let serial=0;
const f=(value,digits=6)=>Number.isFinite(value)?Number(value.toFixed(digits)).toString():'—';
const triplet=values=>'('+values.map(v=>f(v)).join(', ')+')';
function setup(host,lang,title,subtitle){
  const t=(ru,en)=>lang==='en'?en:ru;
  const ui=makeLab(host,{lang,title:t(...title),subtitle:t(...subtitle),tag:t('ОПЫТ','EXPERIMENT')});
  if(!document.querySelector('[data-render-foundations-css]')){
    const link=el('link');link.rel='stylesheet';link.href=new URL('./render-foundations.css',import.meta.url);link.dataset.renderFoundationsCss='';document.head.append(link);
  }
  ui.root.classList.add('render-foundations-lab');ui.t=t;
  ui.message=el('p','render-foundations-message');ui.message.setAttribute('role','status');ui.footer.append(ui.message);
  return ui;
}
function control(ui,label,value,min,max,step,change){
  const row=el('div','control'),top=el('div','control-top'),caption=el('label','',label),input=el('input'),range=el('input');
  caption.htmlFor=input.id='render-foundations-field-'+(++serial);input.type='number';range.type='range';
  Object.assign(input,{min,max,step,value});Object.assign(range,{min,max,step:'any',value});
  input.setAttribute('aria-label',label);range.setAttribute('aria-label',label);let last=value;
  const sync=v=>{last=v;input.value=String(v);range.value=v;};
  input.oninput=()=>{const v=input.valueAsNumber;if(Number.isFinite(v)&&v>=min&&v<=max){last=v;range.value=v;change(v);}};
  input.onblur=()=>{const v=input.valueAsNumber;sync(Number.isFinite(v)?Math.max(min,Math.min(max,v)):last);change(last);};
  range.oninput=()=>{sync(Number(range.value));change(last);};
  top.append(caption,input);row.append(top,range);ui.controls.append(row);return sync;
}
function panel(ui,caption,width=720,height=400){
  const figure=el('figure'),canvas=el('canvas');canvas.width=width;canvas.height=height;
  canvas.setAttribute('role','img');canvas.setAttribute('aria-label',caption);
  figure.append(el('figcaption','',caption),canvas);ui.view.append(figure);return canvas;
}
function begin(canvas){const c=canvas.getContext('2d');c.fillStyle='#f7f9fb';c.fillRect(0,0,canvas.width,canvas.height);c.font='17px system-ui';c.fillStyle=ink;return c;}
function line(c,a,b,color=blue,width=2){c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();}
function cross(c,x,y){line(c,[x-8,y],[x+8,y],ink,3);line(c,[x,y-8],[x,y+8],ink,3);}
function rows(ui,values){
  const table=el('table'),body=el('tbody');
  for(const [key,value] of values){const row=el('tr'),head=el('th','',key);head.scope='row';row.append(head,el('td','',String(value)));body.append(row);}
  table.append(body);ui.readout.replaceChildren(table);
}
function finish(ui,state,extra=()=>{}){return {getState:()=>structuredClone(state),destroy:()=>{extra();ui.root.remove();}};}
const colorStyle=linear=>'rgb('+linearToSrgb(linear).map(v=>Math.round(255*v)).join(',')+')';

export function mountBell(host,lang='ru',saved={}){
  const ui=setup(host,lang,['Колокол и обратный логарифм','A bell and its inverse logarithm'],
    ['Центр, ширина и точка измерения меняются отдельно. Уровень находит две точки колокола.','Center, width and query position change independently. A level locates two points on the bell.']);
  const t=ui.t,s={mu:2,sigma:2,x:4,level:.5,...saved},canvas=panel(ui,t('Гауссовский вес и выбранная точка','Gaussian weight and query point'));
  for(const [key,label,min,max,step] of [
    ['mu',t('Центр μ, px','Center μ, px'),-4,6,.1],['sigma',t('Ширина σ, px','Width σ, px'),.1,4,.1],
    ['x',t('Точка x, px','Query x, px'),-6,10,.1],['level',t('Уровень веса w','Weight level w'),.001,1,.01]]){
    control(ui,label,s[key],min,max,step,v=>{s[key]=v;draw();});
  }
  function draw(){
    const c=begin(canvas),map=(x,y)=>[55+(x+6)/16*630,350-y*300],trace=m.gaussianTrace(s.x,s.mu,s.sigma),radius=m.gaussianRadius(s.level,s.sigma);
    for(let x=-6;x<=10;x+=2){line(c,map(x,0),map(x,1),'#dce4eb',1);c.fillStyle=ink;c.fillText(String(x),map(x,0)[0]-8,377);}
    for(const y of [0,.25,.5,.75,1]){line(c,map(-6,y),map(10,y),'#dce4eb',1);c.fillStyle=ink;c.fillText(f(y,2),7,map(-6,y)[1]+6);}
    c.strokeStyle=blue;c.lineWidth=3;c.beginPath();
    for(let i=0;i<=640;i++){const x=-6+i/40,p=map(x,m.gaussian1d(x,s.mu,s.sigma));i?c.lineTo(...p):c.moveTo(...p);}c.stroke();
    line(c,map(-6,s.level),map(10,s.level),orange,2);
    for(const x of [s.mu-radius,s.mu+radius])if(x>=-6&&x<=10){const p=map(x,s.level);line(c,map(x,0),p,orange,1);c.fillStyle=orange;c.beginPath();c.arc(...p,5,0,2*Math.PI);c.fill();}
    const p=map(s.x,trace.weight);line(c,map(s.x,0),p,ink,1);cross(c,...p);c.fillStyle=ink;c.fillText('x, px',620,397);c.fillText('G',15,26);
    rows(ui,[['d = x − μ, px',f(trace.delta)],['u = d / σ',f(trace.relative)],['q = u²',f(trace.squared)],['h = −q / 2',f(trace.exponent)],
      ['G = exp(h)',f(trace.weight,9)],['ln(w)',f(Math.log(s.level))],['r = σ √(−2 ln(w)), px',f(radius)],
      [t('Две координаты уровня, px','Two level coordinates, px'),triplet([s.mu-radius,s.mu+radius])],
      [t('Полная ширина на этом уровне, px','Full width at this level, px'),f(2*radius)]]);
    ui.message.textContent=t('Вершина равна 1 при любой положительной ширине. Оранжевая линия задаёт уровень, а не край пятна. Точки уровня за пределами графика остаются в числовом расчёте.','The peak stays at 1 for every positive width. The orange line sets a level, not an edge. Level positions outside the plot remain in the numerical calculation.');
  }
  draw();return finish(ui,s);
}

export function mountPlane(host,lang='ru',saved={}){
  const ui=setup(host,lang,['Пятно, его оси и ковариация','A spot, its axes and covariance'],
    ['Один пиксель считается через обратный поворот и через обратную матрицу.','One pixel is evaluated by inverse rotation and by the inverse matrix.']);
  const t=ui.t,s={cx:0,cy:0,s1:2,s2:1,angle:45,x:2,y:0,...saved};
  const canvas=panel(ui,t('Вес на плоскости: x вправо, y вниз','Weight on the plane: x right, y down'),600,500);
  for(const [key,label,min,max,step] of [['cx',t('Центр x, px','Center x, px'),-2,2,.1],['cy',t('Центр y, px','Center y, px'),-2,2,.1],
    ['s1',t('Первая ширина s₁, px','First width s₁, px'),.15,3,.05],['s2',t('Вторая ширина s₂, px','Second width s₂, px'),.15,3,.05],
    ['angle',t('Поворот θ, °','Rotation θ, °'),-180,180,1],['x',t('Пиксель x, px','Query x, px'),-4,4,.1],['y',t('Пиксель y, px','Query y, px'),-4,4,.1]]){
    control(ui,label,s[key],min,max,step,v=>{s[key]=v;draw();});
  }
  function draw(){
    const c=begin(canvas),cov=m.covariance2d([s.s1,s.s2],s.angle),trace=m.gaussian2dTrace([s.x,s.y],[s.cx,s.cy],cov);
    const map=(x,y)=>[80+(x+4)*52,25+(y+4)*52],size=100,image=c.createImageData(size,size);
    const weights=m.gaussian2d(Array.from({length:size},(_,y)=>Array.from({length:size},(_,x)=>[-4+(x+.5)*8/size,-4+(y+.5)*8/size])),[s.cx,s.cy],cov);
    for(let y=0;y<size;y++)for(let x=0;x<size;x++){const w=weights[y][x],i=4*(y*size+x);image.data.set([247-181*w,249-157*w,251-37*w,255],i);}
    const off=document.createElement('canvas');off.width=size;off.height=size;off.getContext('2d').putImageData(image,0,0);c.drawImage(off,80,25,416,416);
    for(let k=-4;k<=4;k+=2){c.fillStyle=ink;c.fillText(String(k),map(k,4)[0]-6,466);c.fillText(String(k),45,map(-4,k)[1]+5);}
    const angle=s.angle*Math.PI/180,co=Math.cos(angle),si=Math.sin(angle),world=(a,b)=>[s.cx+co*a-si*b,s.cy+si*a+co*b];
    c.save();c.beginPath();c.rect(80,25,416,416);c.clip();
    c.strokeStyle=orange;c.lineWidth=3;c.beginPath();for(let i=0;i<=180;i++){const th=i*Math.PI/90,p=map(...world(s.s1*Math.cos(th),s.s2*Math.sin(th)));i?c.lineTo(...p):c.moveTo(...p);}c.stroke();
    line(c,map(...world(-s.s1,0)),map(...world(s.s1,0)),ink,1.5);line(c,map(...world(0,-s.s2)),map(...world(0,s.s2)),ink,1.5);cross(c,...map(s.x,s.y));c.restore();
    c.fillStyle=ink;c.fillText('x, px',450,490);c.fillText('y, px',3,20);
    const d=trace.delta,local=[co*d[0]+si*d[1],-si*d[0]+co*d[1]],relative=[local[0]/s.s1,local[1]/s.s2],q=relative[0]**2+relative[1]**2;
    rows(ui,[[t('Смещение d, px','Displacement d, px'),triplet(d)],[t('Собственные координаты ℓ, px','Local coordinates ℓ, px'),triplet(local)],
      [t('Относительные u, v','Relative u, v'),triplet(relative)],['q = u² + v²',f(q)],['Σ, px²',cov.map(triplet).join(' / ')],
      ['det Σ, px⁴',f(trace.determinant)],['Σ⁻¹, px⁻²',trace.inverse.map(triplet).join(' / ')],['Σ⁻¹ d, px⁻¹',triplet(trace.transformed)],
      ['q = dᵀ Σ⁻¹ d',f(trace.squared)],['G = exp(−q/2)',f(trace.weight,9)],
      [t('Разница двух расчётов q','Difference between the two q calculations'),f(Math.abs(q-trace.squared),12)]]);
    ui.message.textContent=t('Оранжевый эллипс: q = 1, G ≈ 0.606531. Положительный угол на изображении идёт по часовой стрелке. Два равных масштаба дают круг, не меняющийся при повороте.','Orange ellipse: q = 1, G ≈ 0.606531. Positive image angles run clockwise. Equal scales give a circle unchanged by rotation.');
  }
  draw();return finish(ui,s);
}

export function defaultFlatScene(){
  return {format:m.FLAT_FORMAT,size_px:[9,7],background_linear:[1,1,1],layers:[
    {name:'Red',center_px:[4,3],scales_px:[1,1],angle_deg:0,color_linear:[1,0,0],opacity:.5},
    {name:'Blue',center_px:[4,3],scales_px:[1,1],angle_deg:0,color_linear:[0,0,1],opacity:.5}]};
}
export function mountLayers(host,lang='ru',saved={}){
  const ui=setup(host,lang,['Плоская сцена в линейном свете','A flat scene in linear light'],
    ['Список задаёт порядок. Таблица сохраняет все доли слоёв и белого или цветного фона.','The list sets the order. The table keeps every layer and background fraction.']);
  const t=ui.t,s={scene:defaultFlatScene(),selected:0,x:4,y:3,...saved};s.scene=m.validateFlatScene(s.scene);
  const canvas=panel(ui,t('Пиксели после кодирования sRGB','Pixels after sRGB encoding'),720,540),summary=el('div','render-foundations-summary');ui.view.append(summary);
  let dead=false;
  function configure(){
    ui.controls.replaceChildren();s.selected=Math.max(0,Math.min(s.selected,s.scene.layers.length-1));
    if(s.scene.layers.length){
      addSelect(ui.controls,{label:t('Слой: ближний в начале','Layer: nearest first'),options:s.scene.layers.map((l,i)=>({value:String(i),label:`${i+1}. ${l.name}`})),value:String(s.selected),onChange:v=>{s.selected=Number(v);configure();}});
      const layer=s.scene.layers[s.selected];
      const name=el('label','control',t('Название слоя','Layer name')),text=el('input','render-foundations-name');text.type='text';text.maxLength=80;text.value=layer.name;text.setAttribute('aria-label',name.textContent);
      text.onchange=()=>{if(text.value.trim()){layer.name=text.value;configure();}else text.value=layer.name;};name.append(text);ui.controls.append(name);
      for(const [field,index,label,min,max,step] of [
        ['center_px',0,t('Центр x, px','Center x, px'),-s.scene.size_px[0],2*s.scene.size_px[0],.1],
        ['center_px',1,t('Центр y, px','Center y, px'),-s.scene.size_px[1],2*s.scene.size_px[1],.1],
        ['scales_px',0,t('Первая ширина, px','First width, px'),.1,Math.max(...s.scene.size_px),.1],
        ['scales_px',1,t('Вторая ширина, px','Second width, px'),.1,Math.max(...s.scene.size_px),.1],
        ['color_linear',0,'R · linear',0,1,.01],['color_linear',1,'G · linear',0,1,.01],['color_linear',2,'B · linear',0,1,.01]]){
        control(ui,label,layer[field][index],Math.min(min,layer[field][index]),Math.max(max,layer[field][index]),step,v=>{layer[field][index]=v;draw();});
      }
      control(ui,t('Поворот, °','Rotation, °'),layer.angle_deg,Math.min(-180,layer.angle_deg),Math.max(180,layer.angle_deg),1,v=>{layer.angle_deg=v;draw();});
      control(ui,t('Непрозрачность o','Opacity o'),layer.opacity,0,1,.01,v=>{layer.opacity=v;draw();});
      const reorder=direction=>{const next=s.selected+direction;if(next>=0&&next<s.scene.layers.length){[s.scene.layers[s.selected],s.scene.layers[next]]=[s.scene.layers[next],s.scene.layers[s.selected]];s.selected=next;configure();}};
      addButton(ui.controls,t('Ближе','Nearer'),()=>reorder(-1));addButton(ui.controls,t('Дальше','Farther'),()=>reorder(1));
      addButton(ui.controls,t('Удалить слой','Remove layer'),()=>{s.scene.layers.splice(s.selected,1);configure();});
    }
    addButton(ui.controls,t('Добавить пятно','Add spot'),()=>{if(s.scene.layers.length>=64){ui.message.textContent=t('В этом редакторе максимум 64 слоя.','This editor allows at most 64 layers.');return;}
      s.scene.layers.push({name:t('Пятно ','Spot ')+(s.scene.layers.length+1),center_px:s.scene.size_px.map(v=>(v-1)/2),scales_px:[1,1],angle_deg:0,color_linear:[.1,.7,.3],opacity:.5});s.selected=s.scene.layers.length-1;configure();});
    ui.controls.append(el('h4','',t('Измерение и фон','Measurement and background')));
    control(ui,t('Пиксель x, px','Query x, px'),s.x,0,s.scene.size_px[0]-1,.1,v=>{s.x=v;draw();});
    control(ui,t('Пиксель y, px','Query y, px'),s.y,0,s.scene.size_px[1]-1,.1,v=>{s.y=v;draw();});
    for(let i=0;i<3;i++)control(ui,t('Фон ','Background ')+['R','G','B'][i]+' · linear',s.scene.background_linear[i],0,1,.01,v=>{s.scene.background_linear[i]=v;draw();});
    addButton(ui.controls,t('Сохранить сцену JSON','Save scene JSON'),()=>{
      const url=URL.createObjectURL(new Blob([m.flatSceneDumps(s.scene)],{type:'application/json'})),a=el('a');a.href=url;a.download='flat-linear-scene.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    });
    const label=el('label','control',t('Открыть сцену JSON','Open scene JSON')),upload=el('input','render-foundations-upload');upload.type='file';upload.accept='.json,application/json';upload.setAttribute('aria-label',label.textContent);label.append(upload);ui.controls.append(label);
    upload.onchange=async()=>{const file=upload.files[0];if(!file)return;try{
      if(file.size>1_000_000)throw Error(t('Файл больше 1 МБ','File exceeds 1 MB'));
      const candidate=m.flatSceneLoads(await file.text());
      if(candidate.size_px.some(v=>v>128)||candidate.layers.length>64)throw Error(t('Редактор показывает до 128 × 128 пикселей и 64 слоёв.','The editor previews up to 128 × 128 pixels and 64 layers.'));
      if(dead)return;s.scene=candidate;s.selected=0;s.x=(candidate.size_px[0]-1)/2;s.y=(candidate.size_px[1]-1)/2;configure();
    }catch(error){if(!dead)ui.message.textContent=t('Файл не принят: ','File rejected: ')+error.message;}};
    addButton(ui.controls,t('Исходные два слоя','Original two layers'),()=>{s.scene=defaultFlatScene();s.selected=0;s.x=4;s.y=3;configure();});draw();
  }
  function draw(){
    const [width,height]=s.scene.size_px,c=begin(canvas),scale=Math.min(650/width,450/height),x0=(720-width*scale)/2,y0=35;
    const pixels=m.flatSceneImage(s.scene);
    for(let y=0;y<height;y++)for(let x=0;x<width;x++){c.fillStyle=colorStyle(pixels[y][x]);c.fillRect(x0+x*scale,y0+y*scale,scale+.1,scale+.1);}
    if(width<=20&&height<=20){for(let x=0;x<=width;x++)line(c,[x0+x*scale,y0],[x0+x*scale,y0+height*scale],'#283e5322',1);for(let y=0;y<=height;y++)line(c,[x0,y0+y*scale],[x0+width*scale,y0+y*scale],'#283e5322',1);}
    cross(c,x0+(s.x+.5)*scale,y0+(s.y+.5)*scale);c.fillStyle=ink;c.fillText(`${width} × ${height} px · (${f(s.x)}, ${f(s.y)})`,x0,y0+height*scale+27);
    const result=m.flatScenePixel(s.scene,[s.x,s.y]),encoded=linearToSrgb(result.color_linear);
    summary.replaceChildren(el('p','',t('Итог linear RGB: ','Result linear RGB: ')+triplet(result.color_linear)),el('p','',t('Код sRGB: ','sRGB code: ')+triplet(encoded)),
      el('p','',t('Сумма долей с фоном: ','Weight sum including background: ')+f(result.weight_sum,12)));
    const table=el('table'),head=el('thead'),header=el('tr'),body=el('tbody');
    for(const title of [t('Слой','Layer'),'G','α',t('T до','T before'),'Tα',t('Вклад RGB','RGB contribution'),t('T после','T after')])header.append(el('th','',title));head.append(header);
    for(const row of result.layers){const tr=el('tr');for(const value of [row.name,f(row.gaussian_weight),f(row.alpha),f(row.transmittance_before),f(row.effective_weight),triplet(row.contribution),f(row.transmittance_after)])tr.append(el('td','',value));body.append(tr);}
    const bg=el('tr');for(const value of [t('Фон','Background'),'—','—',f(result.transmittance),f(result.transmittance),triplet(result.background_contribution),'—'])bg.append(el('td','',value));body.append(bg);table.append(head,body);ui.readout.replaceChildren(table);
    ui.message.textContent=t('Картинка кодируется в sRGB после смешивания. Таблица хранит линейные вклады. Дробная точка измерения допустима; сама картинка берёт значения в целых центрах пикселей.','The image is encoded into sRGB after compositing. The table retains linear contributions. Fractional query coordinates are valid; the image samples integer pixel centers.');
  }
  configure();return finish(ui,s,()=>{dead=true;});
}
