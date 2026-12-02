import {el,makeLab,addButton,createCanvas,addSelect} from './shared.js';
import {number} from './reconstruction.js';

function setup(host,lang,ru,en,subtitleRu,subtitleEn){
  const t=(a,b)=>lang==='en'?b:a;
  const ui=makeLab(host,{lang,title:t(ru,en),subtitle:t(subtitleRu,subtitleEn)});
  if(!document.querySelector('[data-preparation-css]')){
    const link=el('link');link.rel='stylesheet';link.href=new URL('./preparation.css',import.meta.url);link.dataset.preparationCss='';document.head.append(link);
  }
  ui.root.classList.add('preparation-lab');ui.t=t;return ui;
}
function table(ui,rows){ui.readout.replaceChildren();const table=el('table');for(const [key,value] of rows){const row=el('tr');row.append(el('th','',key),el('td','',String(value)));table.append(row)}ui.readout.append(table)}
const fmt=(x,d=4)=>Number(x).toLocaleString('en-US',{maximumFractionDigits:d,useGrouping:false});
function end(ui,state,cleanup=()=>{}){return {getState:()=>({...state}),destroy(){cleanup();ui.root.remove()}}}
function download(name,blob){const url=URL.createObjectURL(blob),a=el('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000)}

export function mountNumbers(host,lang='ru',saved={}){
  const ui=setup(host,lang,'Один кадр, разные единицы','One frame, different units',
    'У каждой линейки свой закреплённый масштаб. Изменение числа меняет длину, шаг ячеек, положение точки или след движения.',
    'Each ruler has a fixed scale. Changing a number changes a length, cell pitch, point position or motion trail.');
  const defaults={width:36,pixels:6000,denominator:250,center:120,x:110},s={...defaults,...saved};
  const bounds={width:[4,60],pixels:[100,12000],denominator:[1,2000],center:[0,240],x:[0,240]};
  for(const [key,[min,max]] of Object.entries(bounds)){
    const value=Number.isFinite(s[key])?s[key]:defaults[key];
    s[key]=Math.max(min,Math.min(max,key==='width'?value:Math.round(value)));
  }
  const c=createCanvas(ui.view,720,580),ctx=c.getContext('2d');c.setAttribute('role','img');
  ui.footer.textContent=ui.t('Верхняя полоска показывает общую ширину сенсора, а не все его столбцы. Следующее окно всегда охватывает 48 мкм: внутри него показаны настоящие границы ячеек с выбранным шагом. Положения измеряются на отдельной линейке 0–240 пикселей. Последняя линейка показывает первые 50 пикселей пути при скорости 500 пикселей в секунду.',
    'The top strip shows total sensor width, not all its columns. The next window always covers 48 µm and shows actual cell boundaries at the selected pitch. Positions use a separate 0–240 pixel ruler. The final ruler shows the first 50 pixels of travel at 500 pixels per second.');
  function draw(){
    const left=45,length=630,pitch=s.width/s.pixels*1000,seconds=1/s.denominator,trail=500*seconds;
    const stroke=(x,y,x2,y2,color='#7188a0',width=2)=>{ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.moveTo(x,y);ctx.lineTo(x2,y2);ctx.stroke();};
    const text=(value,x,y,size=22,color='#172b3c')=>{ctx.fillStyle=color;ctx.font=`${size}px sans-serif`;ctx.fillText(value,x,y);};
    const ruler=(maximum,y,spacing)=>{stroke(left,y,left+length,y);for(let n=0;n<=maximum;n+=spacing){const x=left+n/maximum*length;stroke(x,y-4,x,y+6);text(String(n),x-8,y+29,20);}};
    ctx.clearRect(0,0,c.width,c.height);
    text(ui.t('Ширина сенсора · линейка 60 мм','Sensor width · 60 mm ruler'),left,28,25);
    ctx.fillStyle='#e8eef4';ctx.fillRect(left,48,length,32);ctx.fillStyle='#91a7db';ctx.fillRect(left,48,length*s.width/60,32);
    stroke(left+length*s.width/60,43,left+length*s.width/60,86,'#425fa9',3);ruler(60,91,12);
    text(`${fmt(s.width)} mm`,Math.max(left,Math.min(570,left+length*s.width/60-55)),72,22,'#172b3c');
    text(ui.t('Окно шириной 48 мкм · видимые ячейки','48 µm window · visible photosites'),left,154,25);
    ctx.save();ctx.beginPath();ctx.rect(left,174,length,48);ctx.clip();
    for(let i=0;i<Math.ceil(48/pitch);i++){
      const x=left+i*pitch/48*length,width=pitch/48*length;
      ctx.fillStyle=i===0?'#e8985c':i%2?'#91a7db':'#b0c1e5';ctx.fillRect(x,174,width,48);stroke(x,174,x,222,'#526c99',1.5);
    }
    ctx.restore();ctx.strokeStyle='#7188a0';ctx.lineWidth=1;ctx.strokeRect(left,174,length,48);ruler(48,233,12);
    text(ui.t('Положение и смещение со знаком','Position and signed offset'),left,294,25);ruler(240,323,60);
    const centerX=left+s.center/240*length,pointX=left+s.x/240*length;
    ctx.fillStyle='#425fa9';ctx.beginPath();ctx.arc(centerX,323,10,0,Math.PI*2);ctx.fill();
    ctx.fillStyle='#d47842';ctx.beginPath();ctx.moveTo(pointX,314);ctx.lineTo(pointX+7,323);ctx.lineTo(pointX,332);ctx.lineTo(pointX-7,323);ctx.closePath();ctx.fill();
    stroke(centerX,362,pointX,362,'#d47842',3);
    if(s.x!==s.center){const direction=Math.sign(s.x-s.center);stroke(pointX,362,pointX-direction*9,356,'#d47842',3);stroke(pointX,362,pointX-direction*9,368,'#d47842',3);}
    else {ctx.strokeStyle='#d47842';ctx.beginPath();ctx.arc(pointX,362,4,0,Math.PI*2);ctx.stroke();}
    text(`${ui.t('синий центр','blue center')}: ${s.center} · ${ui.t('оранжевая точка','orange point')}: ${s.x}`,left,391,22);
    text(ui.t('След за выдержку · скорость 500 px/s','Exposure trail · speed 500 px/s'),left,428,25);
    ctx.fillStyle='#e8eef4';ctx.fillRect(left,443,length,30);ctx.fillStyle='#d47842';ctx.fillRect(left,443,length*Math.min(trail,50)/50,30);ruler(50,483,10);
    if(trail>50){stroke(left+length-18,450,left+length-4,458,'#8c422b',3);stroke(left+length-18,466,left+length-4,458,'#8c422b',3);}
    text(`500 × (1 / ${s.denominator}) = ${fmt(trail)} px`,left,541,24);
    if(trail>50)text(ui.t('Конец следа за окном: показаны первые 50 px','Trail ends beyond this window: first 50 px shown'),left,570,21,'#8c422b');
    c.setAttribute('aria-label',`${ui.t('Сенсор','Sensor')} ${fmt(s.width)} mm; ${ui.t('шаг','pitch')} ${fmt(pitch)} µm; ${ui.t('смещение','offset')} ${s.x-s.center} px; ${ui.t('след','trail')} ${fmt(trail)} px`);
    table(ui,[[ui.t('Ширина / число столбцов','Width / column count'),`${s.width} / ${s.pixels} = ${fmt(s.width/s.pixels,6)} mm`],
      [ui.t('Миллиметры → микрометры','Millimeters → micrometers'),`${fmt(s.width/s.pixels,6)} × 1000 = ${fmt(pitch)} µm`],
      [ui.t('Число шагов в окне 48 мкм','Pitch intervals in the 48 µm window'),`48 / ${fmt(pitch)} = ${fmt(48/pitch)}`],
      [ui.t('Доля секунды','Fraction of a second'),`1 / ${s.denominator} = ${fmt(seconds,6)} s = ${fmt(1000*seconds)} ms`],
      [ui.t('Смещение от центра','Offset from the center'),`${s.x} − ${s.center} = ${s.x-s.center} px`],
      [ui.t('Длина следа за выдержку','Trail length during exposure'),`500 px/s × ${fmt(seconds,6)} s = ${fmt(trail)} px`]]);
  }
  for(const [key,ru,en,min,max,step] of [['width','Ширина сенсора, мм','Sensor width, mm',4,60,.1],['pixels','Столбцы, px','Columns, px',100,12000,1],['denominator','Знаменатель выдержки 1/t','Denominator in exposure 1/t',1,2000,1],['center','Центр, px','Center, px',0,240,1],['x','Точка, px','Point, px',0,240,1]]){
    const set=number(ui,ui.t(ru,en),s[key],min,max,step,v=>{s[key]=key==='width'?v:Math.round(v);if(key!=='width')set(s[key]);draw();});
  }
  draw();return end(ui,s);
}

export function mountCode(host,lang='ru',saved={}){
  const ui=setup(host,lang,'Из списка получается расчёт','A list becomes a calculation','Одни параметры проходят через функцию и проверку границ.','One set of parameters passes through a function and a bounds check.');
  const s={center:120,width:240,a:-10,b:0,c:15,...saved};const listing=el('pre','intro-code'),c=createCanvas(ui.view,720,220),ctx=c.getContext('2d');ui.view.append(listing);
  function draw(){const offsets=[s.a,s.b,s.c],positions=offsets.map(x=>s.center+x);ctx.clearRect(0,0,720,220);ctx.fillStyle='#e4eaf1';ctx.fillRect(60,90,600,55);ctx.strokeStyle='#7188b1';ctx.strokeRect(60,90,600,55);ctx.font='17px sans-serif';
    positions.forEach((x,i)=>{const inside=x>=0&&x<s.width,screen=Math.max(25,Math.min(695,60+x/s.width*600));ctx.fillStyle=inside?'#435db0':'#c66b42';ctx.beginPath();ctx.arc(screen,105+i*14,7,0,Math.PI*2);ctx.fill();ctx.fillText(`${i}: ${x}`,Math.max(10,Math.min(620,screen-30)),40+i*20)});
    ctx.fillStyle='#21384d';ctx.fillText(`0 ≤ x < ${s.width}`,60,185);
    listing.textContent=`def position(center, offset):\n    return center + offset\n\noffsets = [${offsets.join(', ')}]\nfor offset in offsets:\n    x = position(${s.center}, offset)\n    inside = 0 <= x < ${s.width}\n    print(x, inside)`;
    table(ui,positions.map((x,i)=>[`${ui.t('Индекс','Index')} ${i}: ${s.center} + (${offsets[i]})`,`${x}; ${ui.t('внутри','inside')} = ${x>=0&&x<s.width?'True':'False'}`]));
  }
  for(const [key,ru,en,min,max] of [['center','Центр','Center',0,300],['width','Ширина','Width',1,400],['a','Смещение [0]','Offset [0]',-200,200],['b','Смещение [1]','Offset [1]',-200,200],['c','Смещение [2]','Offset [2]',-200,200]])number(ui,ui.t(ru,en),s[key],min,max,1,v=>{s[key]=v;draw()});
  draw();return end(ui,s);
}

const sourcePixels=[[[255,0,0],[0,255,0],[0,0,255]],[[255,255,0],[128,128,128],[0,0,0]]];
export function mountImage(host,lang='ru',saved={}){
  const ui=setup(host,lang,'Шесть пикселей внутри файла','Six pixels inside a file','Индексы идут как [строка, столбец, канал]. Усиление здесь — арифметика записанных чисел.','Indices are [row, column, channel]. Gain here is arithmetic on encoded values.');
  const s={x:1,y:1,gain:1.5,...saved};const c=createCanvas(ui.view,600,400),ctx=c.getContext('2d');c.style.cursor='crosshair';c.setAttribute('aria-label',ui.t('Цветная сетка 2 строки на 3 столбца','Color grid with 2 rows and 3 columns'));
  const processed=()=>sourcePixels.map(row=>row.map(rgb=>rgb.map(v=>Math.round(Math.min(1,v/255*s.gain)*255))));
  function draw(){const data=processed();ctx.clearRect(0,0,600,400);for(let y=0;y<2;y++)for(let x=0;x<3;x++){ctx.fillStyle=`rgb(${data[y][x].join(',')})`;ctx.fillRect(x*200,y*200,200,200);ctx.fillStyle=data[y][x].reduce((a,b)=>a+b)<350?'white':'black';ctx.font='20px sans-serif';ctx.fillText(`[${y}, ${x}]`,x*200+15,y*200+30)}
    ctx.strokeStyle='#fff';ctx.lineWidth=8;ctx.strokeRect(s.x*200+5,s.y*200+5,190,190);ctx.strokeStyle='#172b3c';ctx.lineWidth=3;ctx.strokeRect(s.x*200+5,s.y*200+5,190,190);
    const rgb=sourcePixels[s.y][s.x];table(ui,[[ui.t('Форма массива','Array shape'),'(2, 3, 3)'],[`image[${s.y}, ${s.x}]`,`[${rgb.join(', ')}]`],
      [ui.t('Деление на 255','Division by 255'),rgb.map(v=>fmt(v/255,6)).join(', ')],
      [ui.t('Умножение, обрезка, округление','Multiply, clip, round'),data[s.y][s.x].join(', ')]]);
  }
  const xControl=number(ui,ui.t('Столбец x','Column x'),s.x,0,2,1,v=>{s.x=Math.round(v);draw()});
  const yControl=number(ui,ui.t('Строка y','Row y'),s.y,0,1,1,v=>{s.y=Math.round(v);draw()});
  number(ui,ui.t('Множитель чисел','Value multiplier'),s.gain,0,3,.05,v=>{s.gain=v;draw()});
  c.onclick=e=>{const r=c.getBoundingClientRect();s.x=Math.min(2,Math.max(0,Math.floor((e.clientX-r.left)/r.width*3)));s.y=Math.min(1,Math.max(0,Math.floor((e.clientY-r.top)/r.height*2)));xControl(s.x);yControl(s.y);draw()};
  addButton(ui.controls,ui.t('Скачать PNG 3 × 2','Download 3 × 2 PNG'),()=>{const file=el('canvas');file.width=3;file.height=2;const context=file.getContext('2d'),image=context.createImageData(3,2);processed().flat().forEach((rgb,i)=>image.data.set([...rgb,255],i*4));context.putImageData(image,0,0);file.toBlob(blob=>download('six-pixels.png',blob),'image/png')});
  draw();return end(ui,s);
}

export function photoGallery(series){return function(host,lang='ru',saved={}){
  const ui=setup(host,lang,'Настоящие фотографии','Real photographs','Опубликованные условия съёмки и границы сравнения.','Published capture conditions and the limits of comparison.');
  const s={selected:saved.selected||'',zoom:saved.zoom||1};let cancelled=false;
  fetch('data/camera-examples/manifest.json').then(r=>{if(!r.ok)throw Error('Photo manifest unavailable');return r.json()}).then(manifest=>{
    if(cancelled)return;const group=manifest.series[series],assets=group.asset_ids.map(id=>manifest.assets.find(a=>a.id===id));
    ui.footer.append(el('p','',group.evidence[lang]),el('p','',group.limitations[lang]));
    const sourceLink=el('a','',ui.t('Источники и лицензии','Sources and licenses'));sourceLink.href=`https://github.com/HeinrichWirth/gaussian-splatting-course/blob/main/data/camera-examples/README${lang==='ru'?'_ru':''}.md`;sourceLink.target='_blank';sourceLink.rel='noopener';ui.footer.append(sourceLink);
    const frame=el('div','photo-viewport'),image=el('img');image.alt=group.title[lang];frame.append(image);ui.view.append(frame);
    function show(){const asset=assets.find(a=>a.id===s.selected)||assets[0];s.selected=asset.id;image.src=`data/camera-examples/${asset.path}`;image.style.width=`${s.zoom*100}%`;image.style.maxWidth='none';
      const source=manifest.sources[asset.source_id];table(ui,[[ui.t('Файл','File'),asset.id],[ui.t('Пиксели','Pixels'),asset.dimensions_px.join(' × ')],[ui.t('Записанные условия','Recorded conditions'),JSON.stringify(asset.settings)],[ui.t('Автор','Author'),source.author||source.artist||asset.source_id]]);
    }
    addSelect(ui.controls,{label:ui.t('Снимок / кадр','Photograph / frame'),options:assets.map(a=>({value:a.id,label:a.id})),value:s.selected||assets[0].id,onChange:v=>{s.selected=v;show()}});
    number(ui,ui.t('Увеличение просмотра','Display zoom'),s.zoom,1,4,.25,v=>{s.zoom=v;show()});show();
  }).catch(error=>{if(!cancelled)ui.view.append(el('p','',ui.t('Не удалось загрузить фотографии.','The photographs could not be loaded.')));console.error(error)});
  return end(ui,s,()=>{cancelled=true});
}}
