import {makeLab,el,addButton,addSelect} from './shared.js';
import {manualScene,validateScene,sceneLoads,sceneDumps,pixelLedger,pixelAverage,renderImage,sceneFromSfm} from '../render-scene.js';
import {validateSfmScene} from '../sfm-data.js';
const f=(x,n=6)=>Number.isFinite(x)?Number(x.toFixed(n)).toString():'—';
const areaAvailable=s=>s.image_size_px[0]*s.image_size_px[1]*s.splats.length*64<=2000000;
const vector=a=>'['+a.map(x=>f(x)).join(', ')+']';let serial=0;
function field(ui,label,value,min,max,step,change){
  const row=el('div','control'),top=el('div','control-top'),caption=el('label','',label),input=el('input'),range=el('input');
  caption.htmlFor=input.id='render-field-'+(++serial);input.type='number';range.type='range';Object.assign(input,{min,max,step,value});Object.assign(range,{min,max,step:'any',value});input.setAttribute('aria-label',label);range.setAttribute('aria-label',label);let last=value;
  const sync=v=>{last=v;input.value=f(v,8);range.value=v;};
  input.oninput=()=>{const v=input.valueAsNumber;if(Number.isFinite(v)&&v>=min&&v<=max){last=v;range.value=v;change(v);}};
  const normalize=()=>{const v=input.valueAsNumber;sync(Number.isFinite(v)?Math.min(max,Math.max(min,v)):last);change(last);};input.onblur=normalize;input.onchange=normalize;
  range.oninput=()=>{sync(+range.value);change(last);};top.append(caption,input);row.append(top,range);ui.controls.append(row);return sync;
}
function download(text,name,type='application/json'){const url=URL.createObjectURL(new Blob([text],{type})),a=el('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
export function mountRenderer(host,lang='ru',saved={}){
  const t=(ru,en)=>lang==='en'?en:ru,ui=makeLab(host,{lang,title:t('Из сцены в один пиксель','From a scene to one pixel'),subtitle:t('Камера, следы пятен и вклад каждого слоя остаются в одном расчёте.','The camera, footprints and every layer contribution remain in one calculation.'),tag:t('ОПЫТ','EXPERIMENT')});
  if(!document.querySelector('[data-render-scene-css]')){const css=el('link');css.rel='stylesheet';css.href=new URL('./render-scene.css',import.meta.url);css.dataset.renderSceneCss='';document.head.append(css);}
  ui.root.classList.add('render-scene-lab');
  let state={scene:manualScene(),pixel:[4,3],filter:'point',editable:true,...saved},dead=false,frame=0,busy=false,baseCenter=[...state.scene.camera.center];
  const canvas=el('canvas'),caption=el('p','render-caption'),message=el('p','render-message'),tableWrap=el('div','render-ledger');canvas.width=630;canvas.height=490;canvas.setAttribute('role','img');canvas.setAttribute('aria-label',t('Изображение и выбранный пиксель','Image and selected pixel'));ui.view.append(canvas,caption);ui.footer.append(message);message.setAttribute('role','status');ui.readout.append(tableWrap);
  const select=(label,options,value,change)=>addSelect(ui.controls,{label,options:options.map(([value,label])=>({value,label})),value,onChange:change});
  const schedule=()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(draw);};
  function controls(){
    ui.controls.replaceChildren();const s=state.scene,[w,h]=s.image_size_px;
    const ux=field(ui,t('Пиксель u','Pixel u'),state.pixel[0],0,w-1,1,v=>{state.pixel[0]=Math.round(v);ux(state.pixel[0]);schedule();});
    const vy=field(ui,t('Пиксель v','Pixel v'),state.pixel[1],0,h-1,1,v=>{state.pixel[1]=Math.round(v);vy(state.pixel[1]);schedule();});
    canvas.onclick=e=>{const rect=canvas.getBoundingClientRect();state.pixel=[Math.min(w-1,Math.max(0,Math.floor((e.clientX-rect.left)/rect.width*w))),Math.min(h-1,Math.max(0,Math.floor((e.clientY-rect.top)/rect.height*h)))];ux(state.pixel[0]);vy(state.pixel[1]);schedule();};
    const extent=s.provenance?Math.max(...s.splats.map(p=>Math.hypot(...p.center.map((v,j)=>v-baseCenter[j]))),1)*.15:1.5;
    field(ui,t('Сдвиг камеры вправо, ед.','Camera shift right, units'),0,-extent,extent,extent/100,v=>{s.camera.center=baseCenter.map((c,j)=>c+v*s.camera.world_to_camera[0][j]);schedule();});
    const sampling=select(t('Отсчёт пикселя','Pixel sampling'),[['point',t('В центре','At the center')],['gaussian',t('Гауссов фильтр, 1/12 px²','Gaussian filter, 1/12 px²')],['box',t('Среднее по площади, 8 × 8','Area average, 8 × 8')]],state.filter,v=>{state.filter=v;schedule();});
    sampling.querySelector('option[value=box]').disabled=!areaAvailable(s);
    if(state.editable){
      field(ui,t('Глубина красного, ед.','Red depth, units'),s.splats[0].center[2],2,8,.05,v=>{s.splats[0].center[2]=v;schedule();});
      field(ui,t('Непрозрачность красного','Red opacity'),s.splats[0].opacity,0,1,.01,v=>{s.splats[0].opacity=v;schedule();});
      field(ui,t('Ширина красного по x, ед.','Red x scale, units'),s.splats[0].scales[0],.05,1.5,.01,v=>{s.splats[0].scales[0]=v;schedule();});
    }
    addButton(ui.controls,t('Два пятна','Two splats'),()=>setScene(manualScene(),true));
    addButton(ui.controls,t('Облако из R09','Cloud from R09'),async()=>{
      if(busy)return;busy=true;message.textContent=t('Загружается облако…','Loading the cloud…');
      try{const r=await fetch(new URL('../data/sfm-example/scene.json',import.meta.url));if(!r.ok)throw Error(r.status);const source=await r.json();validateSfmScene(source);if(!dead)setScene(sceneFromSfm(source,{width:96,maxPoints:256}));}catch(e){if(!dead)message.textContent=t('Облако не загрузилось: ','Cloud could not be loaded: ')+e.message;}finally{busy=false;}
    });
    addButton(ui.controls,t('Скачать сцену JSON','Download scene JSON'),()=>download(sceneDumps(s),'gaussian-render-scene.json'));
    addButton(ui.controls,t('Скачать изображение PNG','Download image PNG'),()=>{const image=renderImage(s,state.filter),native=el('canvas');native.width=image.width;native.height=image.height;native.getContext('2d').putImageData(new ImageData(image.srgb,image.width,image.height),0,0);native.toBlob(blob=>{if(blob)download(blob,'gaussian-render.png','image/png');},'image/png');});
    const file=el('input','render-upload');file.type='file';file.accept='.json,application/json';file.setAttribute('aria-label',t('Открыть сцену JSON','Open scene JSON'));
    file.onchange=async()=>{const item=file.files?.[0];if(!item)return;if(item.size>8e6){message.textContent=t('Файл больше 8 MB.','File exceeds 8 MB.');return;}try{const text=await item.text(),raw=JSON.parse(text);let scene;if(raw.format==='gs-course-sfm-v1'){validateSfmScene(raw);scene=sceneFromSfm(raw,{width:96,maxPoints:256});}else scene=sceneLoads(text);if(scene.image_size_px[0]*scene.image_size_px[1]>65536||scene.splats.length>512)throw Error(t('Для этого просмотра: до 512 пятен и 65 536 пикселей.','This view supports up to 512 splats and 65,536 pixels.'));if(!dead)setScene(scene);}catch(e){if(!dead)message.textContent=t('Сцена не открылась: ','Scene could not be opened: ')+e.message;}};ui.controls.append(file);
  }
  function setScene(scene,editable=false){const next=validateScene(scene),mode=state.filter==='box'&&!areaAvailable(next)?'point':state.filter;renderImage(next,mode);state.filter=mode;state.scene=next;state.editable=editable;baseCenter=[...next.camera.center];state.pixel=next.image_size_px.map(n=>Math.floor(n/2));controls();draw();}
  function draw(){
    if(dead)return;const s=state.scene,result=renderImage(s,state.filter),native=el('canvas');native.width=result.width;native.height=result.height;native.getContext('2d').putImageData(new ImageData(result.srgb,result.width,result.height),0,0);
    canvas.height=Math.round(630*result.height/result.width);const c=canvas.getContext('2d');c.imageSmoothingEnabled=false;c.drawImage(native,0,0,canvas.width,canvas.height);const dx=canvas.width/result.width,dy=canvas.height/result.height;c.strokeStyle='#27363e';c.lineWidth=2;c.strokeRect(state.pixel[0]*dx+.5,state.pixel[1]*dy+.5,Math.max(2,dx-1),Math.max(2,dy-1));
    const ledger=pixelLedger(s,state.pixel,state.filter==='box'?'point':state.filter),offset=(state.pixel[1]*result.width+state.pixel[0])*3,color=Array.from(result.linear.slice(offset,offset+3));
    caption.textContent=t('Пиксель ','Pixel ')+vector(state.pixel)+' · linear RGB '+vector(color)+(state.filter==='box'?t(' · таблица ниже описывает центральный отсчёт, не среднее.',' · the table below describes the center sample, not the average.'):'');
    const table=el('table'),head=el('tr');for(const name of [t('Пятно / глубина','Splat / depth'),'q',t('Вес / α','Weight / α'),'T',t('Вклад RGB','RGB contribution')])head.append(el('th','',name));const thead=el('thead');thead.append(head);const tbody=el('tbody');
    for(const layer of ledger.layers.filter(x=>x.effective_weight>1e-8).slice(0,32)){const tr=el('tr');for(const value of [layer.id+' / '+f(layer.depth,4),f(layer.squared),f(layer.filtered_weight)+' / '+f(layer.alpha),f(layer.transmittance_before)+' → '+f(layer.transmittance_after),vector(layer.contribution)])tr.append(el('td','',value));tbody.append(tr);}
    const tail=el('tr');for(const value of [t('Фон','Background'),'','',f(ledger.transmittance),vector(ledger.background_contribution)])tail.append(el('td','',value));tbody.append(tail);table.append(thead,tbody);tableWrap.replaceChildren(table);
    const note=s.provenance?.kind==='untrained-sfm-preview'?t('Это необученное облако: выбранные точки, постоянная непрозрачность и начальная ширина около 1.2 px. Цвет декодирован из sRGB. Масштаб мира неизвестен. Таблица показывает первые 32 вклада больше 10⁻⁸; кадр учитывает все пятна.','This cloud is untrained: selected points, fixed opacity and an initial width near 1.2 px. Color is decoded from sRGB. World scale is unknown. The table shows the first 32 contributions above 10⁻⁸; the image includes every splat.'):t('Глубина задаёт порядок центров. При равной глубине сохраняется порядок файла. Прозрачность умножается на вес пятна, затем на оставшуюся долю видимости.','Center depth sets the order. Tied depths keep file order. Opacity is multiplied by the footprint weight, then by the remaining visibility.');
    message.textContent=note+(!areaAvailable(s)?t(' Усреднение 8 × 8 доступно для небольших сцен, например «Два пятна». Для этого облака доступны центральный отсчёт и гауссов фильтр.',' The 8 × 8 area average is available for small scenes such as “Two splats”. This cloud supports center sampling and Gaussian filtering.'):'')+(state.filter==='gaussian'?t(' Гауссов фильтр приблизительно описывает площадь пикселя; амплитуда компенсирована.',' The Gaussian filter approximates pixel area; amplitude is compensated.'):'')+(ledger.clipped.length?t(' Отсечено центров: ',' Clipped centers: ')+ledger.clipped.length:'')+(ledger.layers.some(l=>l.support_crosses_near)?t(' Оболочка 3σ пересекает ближнюю плоскость: локальная проекция ненадёжна.',' A 3σ shell crosses the near plane: local projection is unreliable.'):'');
  }
  controls();draw();return {getState:()=>structuredClone(state),destroy:()=>{dead=true;cancelAnimationFrame(frame);ui.root.remove();}};
}
