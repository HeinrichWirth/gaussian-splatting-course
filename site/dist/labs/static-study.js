import {makeLab,el,addSelect,addButton} from './shared.js';
import {renderStudy} from '../static-study-math.js';
import {linearToSrgb} from '../camera-math.js';
const f=(v,n=6)=>Number.isFinite(v)?Number(v.toFixed(n)).toString():'∞';
const baseURL=new URL('../data/static-training-example/',import.meta.url);
let serial=0;
function download(data,name,type){const url=URL.createObjectURL(new Blob([data],{type})),a=el('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function numeric(parent,label,value,min,max,step,change){
  const row=el('div','control'),top=el('div','control-top'),labelNode=el('label','',label),input=el('input'),range=el('input');
  input.type='number';range.type='range';input.id='study-field-'+(++serial);labelNode.htmlFor=input.id;
  Object.assign(input,{min,max,step,value});Object.assign(range,{min,max,step:'any',value});input.setAttribute('aria-label',label);range.setAttribute('aria-label',label);
  let last=value;const sync=v=>{last=v;input.value=String(v);range.value=String(v);};
  input.oninput=()=>{const v=input.valueAsNumber;if(Number.isFinite(v)&&v>=min&&v<=max){last=v;range.value=String(v);change(v);}};
  input.onblur=()=>{sync(Number.isFinite(input.valueAsNumber)?Math.min(max,Math.max(min,input.valueAsNumber)):last);change(last);};
  range.oninput=()=>{sync(Number(range.value));change(last);};top.append(labelNode,input);row.append(top,range);parent.append(row);return sync;
}
function pixels(linear){const out=new Uint8ClampedArray(linear.length/3*4);for(let i=0;i<linear.length;i+=3){const c=linearToSrgb(Array.from(linear.slice(i,i+3)));for(let k=0;k<3;k++)out[i/3*4+k]=Math.round(255*Math.min(1,Math.max(0,c[k])));out[i/3*4+3]=255;}return out;}
function put(canvas,rgba,width,height){canvas.width=width;canvas.height=height;canvas.getContext('2d').putImageData(new ImageData(rgba,width,height),0,0);}
export function mountTrainingStudy(host,lang='ru',saved={}){
  const t=(ru,en)=>lang==='en'?en:ru,ui=makeLab(host,{lang,title:t('Одна фотосерия, разные механизмы','One capture, different mechanisms'),subtitle:t('Сохранённые запуски сравниваются на одинаковых кадрах. Изменение параметров заново строит изображение в браузере.','Saved training runs are compared on identical photographs. Parameter changes render a new image in the browser.'),tag:t('ОПЫТ','EXPERIMENT')});
  ui.root.classList.add('static-study-lab');if(!document.querySelector('[data-static-study-css]')){const css=el('link');css.rel='stylesheet';css.href=new URL('./static-study.css',import.meta.url);css.dataset.staticStudyCss='';document.head.append(css);}
  const state={case:'mixed',view:'DSC_4031.jpg',step:600,opacity:1,scale:1,shift:0,...saved};
  let dead=false,serialRequest=0,report,views,model,lastResult,frame=0;const models=new Map();
  const gallery=el('div','study-images'),canvases=[];
  for(const title of [t('Фотография','Photograph'),t('Текущая модель','Current model'),t('Абсолютная ошибка · ×4','Absolute error · ×4')]){const fig=el('figure'),canvas=el('canvas');canvas.setAttribute('role','img');canvas.setAttribute('aria-label',title);fig.append(el('figcaption','',title),canvas);gallery.append(fig);canvases.push(canvas);}
  const plot=el('canvas','study-history');plot.width=800;plot.height=280;plot.setAttribute('role','img');plot.setAttribute('aria-label',t('Ошибка обучения и проверки по шагам','Training and validation error by update'));
  ui.view.append(gallery,plot);const message=el('p','study-message',t('Загружаются результаты…','Loading results…'));message.setAttribute('role','status');ui.footer.append(message);
  const score=el('p','study-score'),comparisons=el('div','study-table');ui.readout.append(score,comparisons);
  const request=async path=>{const response=await fetch(new URL(path,baseURL));if(!response.ok)throw Error(`${response.status}: ${path}`);return response.json();};
  const drawSoon=()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(draw);};
  function history(caseResult){
    const c=plot.getContext('2d');c.fillStyle='#f7f9fb';c.fillRect(0,0,800,280);c.font='16px system-ui';c.fillStyle='#314759';
    const rows=caseResult.history,max=Math.max(...rows.flatMap(r=>['train','validation'].map(s=>r.metrics[s]?.mse??0)),.001)*1.1;
    const point=(x,y)=>[55+x/report.options.steps*715,235-y/max*200];
    c.strokeStyle='#d7e0e6';for(let j=0;j<=4;j++){const y=j*max/4;c.beginPath();c.moveTo(...point(0,y));c.lineTo(...point(report.options.steps,y));c.stroke();c.fillText(f(y,3),2,point(0,y)[1]+5);}
    for(const [split,color,label] of [['train','#4967bc',t('Обучение','Training')],['validation','#ca754c',t('Проверка','Validation')]]){c.strokeStyle=color;c.lineWidth=2.5;c.beginPath();let first=true;for(const r of rows){if(!r.metrics[split])continue;const p=point(r.step,r.metrics[split].mse);first?c.moveTo(...p):c.lineTo(...p);first=false;}c.stroke();c.fillStyle=color;c.fillText(label,split==='train'?65:250,20);}
    c.strokeStyle='#273844';c.beginPath();c.moveTo(...point(state.step,0));c.lineTo(...point(state.step,max));c.stroke();c.fillStyle='#314759';c.fillText('0',50,263);c.fillText(String(report.options.steps),730,263);c.fillText('MSE · linear RGB',520,20);
  }
  function draw(){
    if(dead||!model||!views)return;const view=views.find(v=>v.name===state.view);if(!view)return;
    try{lastResult=renderStudy(model,view,state);const {image,metrics}=lastResult,target=view.target_linear.flat(2);put(canvases[0],pixels(target),image.width,image.height);put(canvases[1],image.srgb,image.width,image.height);
      const error=new Uint8ClampedArray(image.width*image.height*4);for(let i=0;i<image.width*image.height;i++){const d=(Math.abs(image.linear[3*i]-target[3*i])+Math.abs(image.linear[3*i+1]-target[3*i+1])+Math.abs(image.linear[3*i+2]-target[3*i+2]))/3;error[4*i]=Math.min(255,Math.round(d*4*255));error[4*i+1]=Math.min(255,Math.round(d*4*110));error[4*i+3]=255;}put(canvases[2],error,image.width,image.height);
      score.textContent=`${view.name} · ${view.split} · ${model.splats.length} ${t('пятен','splats')} · MSE ${f(metrics.mse,8)} · L1 ${f(metrics.l1,6)}`;
      message.textContent=state.shift!==0?t('Камера смещена, а фотография осталась прежней. Числа показывают расхождение с исходным кадром; это не оценка качества нового ракурса.','The camera moved while the photograph stayed fixed. These numbers measure disagreement with the original frame, not the quality of a novel view.'):t('Поля меняют готовую модель, без нового обучения. Таблица ниже относится к исходным сохранённым запускам. Проверочные RGB не входят в обучение или начальные цвета, но их детали участвовали в SfM.','The fields modify the saved model without retraining. The table below describes the original saved runs. Validation RGB does not enter fitting or initial colors, but its features contributed to SfM.');
    }catch(error){message.textContent=t('Расчёт остановлен: ','Calculation stopped: ')+error.message;}
  }
  async function loadScene(){
    const id=++serialRequest,run=report.cases.find(c=>c.id===state.case),snapshot=run.snapshots.find(s=>s.step===state.step)??run.snapshots.at(-1);state.step=snapshot.step;
    try{const path=snapshot.path;if(!models.has(path))models.set(path,await request(path));if(dead||id!==serialRequest)return;model=models.get(path);history(run);draw();}catch(error){if(!dead&&id===serialRequest)message.textContent=t('Сцена не загрузилась: ','Scene could not be loaded: ')+error.message;}
  }
  function controls(){
    ui.controls.replaceChildren();const run=report.cases.find(c=>c.id===state.case);
    addSelect(ui.controls,{label:t('Обучаемые механизмы','Training mechanisms'),options:report.cases.map(c=>({value:c.id,label:lang==='ru'?c.label_ru:c.label_en})),value:state.case,onChange:v=>{state.case=v;controls();loadScene();}});
    addSelect(ui.controls,{label:t('Сохранённый шаг','Saved update'),options:run.snapshots.map(s=>({value:String(s.step),label:String(s.step)})),value:String(state.step),onChange:v=>{state.step=Number(v);loadScene();}});
    addSelect(ui.controls,{label:t('Фотография и камера','Photograph and camera'),options:views.map(v=>({value:v.name,label:v.name+' · '+v.split})),value:state.view,onChange:v=>{state.view=v;drawSoon();}});
    for(const [key,label,min,max,step] of [['opacity',t('Множитель непрозрачности','Opacity multiplier'),0,2,.01],['scale',t('Множитель размеров','Scale multiplier'),.25,2,.01],['shift',t('Сдвиг камеры вправо, ед.','Camera shift right, units'),-.5,.5,.01]])numeric(ui.controls,label,state[key],min,max,step,v=>{state[key]=v;drawSoon();});
    addButton(ui.controls,t('Исходные параметры','Original parameters'),()=>{Object.assign(state,{opacity:1,scale:1,shift:0});controls();drawSoon();});
    addButton(ui.controls,t('Скачать текущую сцену','Download current scene'),()=>{if(lastResult)download(JSON.stringify(lastResult.scene,null,2),'trained-static-scene.json','application/json');});
    addButton(ui.controls,t('Скачать сравнение','Download comparison'),()=>download(JSON.stringify(report,null,2),'static-training-study.json','application/json'));
  }
  function table(){
    const table=el('table'),head=el('tr');for(const s of [t('Запуск','Run'),t('Пятна','Splats'),'Train MSE','Validation MSE','Test MSE',t('Время CPU, с','CPU time, s')])head.append(el('th','',s));const thead=el('thead');thead.append(head);table.append(thead);const body=el('tbody');for(const r of report.cases){const tr=el('tr');for(const s of [lang==='ru'?r.label_ru:r.label_en,r.final_splats,...['train','validation','test'].map(k=>f(r.metrics[k]?.mse,6)),f(r.seconds,1)])tr.append(el('td','',String(s)));body.append(tr);}table.append(body);comparisons.replaceChildren(table);
  }
  Promise.all([request('study.json'),request('views.json')]).then(([r,v])=>{if(dead)return;report=r;views=v;if(!report.cases.some(c=>c.id===state.case))state.case=report.cases.at(-1).id;if(!views.some(v=>v.name===state.view))state.view=views[0].name;controls();table();loadScene();}).catch(error=>{if(!dead)message.textContent=t('Результаты не загрузились: ','Results could not be loaded: ')+error.message;});
  return {getState:()=>({...state}),destroy:()=>{dead=true;serialRequest++;cancelAnimationFrame(frame);ui.root.remove();}};
}
