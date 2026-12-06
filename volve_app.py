"""Минимальный интерфейс Volve: обучение и прогноз в браузере.
Запуск:  python volve_app.py --data data/data.xlsx --port 8501
Открыть: http://127.0.0.1:8501
Только стандартная библиотека + модуль volve_v3.py (pandas, scikit-learn).
"""
import argparse, json, threading, time, uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import numpy as np
import pandas as pd
import volve_v3 as v3

MODEL_RU={'mean6':'среднее за 6 мес.','median6':'медиана за 6 мес.','last':'последнее значение','ridge':'Ridge','ridge_wnf':'Ridge + ln(ВНФ)','ridge_h':'Ridge + факт. часы','ridge_wnf_h':'Ridge + ln(ВНФ) + факт. часы'}
SCALE={'oil':1e3,'gas':1e6}
UNIT={'oil':'тыс. ст. м³/мес.','gas':'млн ст. м³/мес.'}
CFG={'data':'data/data.xlsx','models':Path('models')}
CACHE={}
LOCK=threading.Lock()

def data():
    key=CFG['data']
    with LOCK:
        if key not in CACHE:
            _,field,_=v3.load_data(key);CACHE[key]=field
        return CACHE[key]

def num(x):
    return None if x is None or (isinstance(x,float) and not np.isfinite(x)) else float(x)

def pred(df,fluid,cfg,fh=None):
    r=v3.predict(df,fluid,cfg,fut_hours=fh)
    return np.asarray(r[0] if isinstance(r,tuple) else r,float)

def info():
    f=data();hist=v3.trim(f);last=f.index[-1]
    months=[d.strftime('%Y-%m') for d in hist.index[23:]]
    saved=[json.loads(p.read_text('utf-8')) for p in sorted(CFG['models'].glob('*.json'))] if CFG['models'].exists() else []
    return dict(months=months,last=last.strftime('%Y-%m'),data=CFG['data'],models=[dict(id=m['id'],title=m['title']) for m in saved])

def train(body):
    f=data();cut=pd.Timestamp(body['cutoff']+'-01');use_hours=bool(body.get('use_hours'))
    fluids=body.get('fluids') or ['oil','gas']
    dates=pd.date_range(cut+pd.offsets.MonthBegin(),periods=6,freq='MS')
    if use_hours and not (dates[-1]<=f.index[-1]): raise ValueError('Режим с фактическими часами доступен, только если часы за 6 месяцев после отсечения есть в данных.')
    hist=v3.trim(f.loc[:cut])
    if len(hist)<24: raise ValueError('Мало истории: нужно не менее 24 месяцев.')
    cands=v3.CAND_HRS if use_hours else v3.CAND_HIST;out={}
    for fl in fluids:
        cfg,rows=v3.tuning(hist,fl,cands)
        rows=sorted([r for r in rows if np.isfinite(r['inner_wape'])],key=lambda r:r['inner_wape'])
        out[fl]=dict(model=cfg[0],alpha=cfg[1],label=MODEL_RU[cfg[0]]+('' if cfg[1] is None else f', alpha={cfg[1]:g}'),
            inner_wape=num(rows[0]['inner_wape']) if rows else None,
            table=[dict(label=MODEL_RU[r['model']]+('' if r['alpha'] is None else f", alpha={r['alpha']:g}"),wape=num(r['inner_wape'])) for r in rows[:6]])
    mid=time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:4]
    title=f"отсечение {body['cutoff']} · {'с факт. часами' if use_hours else 'только история'} · {', '.join('нефть' if x=='oil' else 'газ' for x in fluids)}"
    model=dict(id=mid,title=title,cutoff=body['cutoff'],use_hours=use_hours,data=CFG['data'],fluids=out,created=time.strftime('%Y-%m-%d %H:%M:%S'))
    CFG['models'].mkdir(exist_ok=True);(CFG['models']/f'{mid}.json').write_text(json.dumps(model,ensure_ascii=False,indent=2),'utf-8')
    return model

def forecast(body):
    p=CFG['models']/f"{body['model_id']}.json"
    if not p.exists(): raise ValueError('Модель не найдена: сначала выполните обучение.')
    m=json.loads(p.read_text('utf-8'));f=data();cut=pd.Timestamp(m['cutoff']+'-01')
    hist=v3.trim(f.loc[:cut]);dates=pd.date_range(cut+pd.offsets.MonthBegin(),periods=6,freq='MS')
    fut=f.reindex(dates);fh=fut.hours.to_numpy(float) if m['use_hours'] else None
    res={}
    for fl,spec in m['fluids'].items():
        s=SCALE[fl];cfg=(spec['model'],spec['alpha'])
        try: y=pred(hist,fl,cfg,fh);note=None
        except ValueError: y=pred(hist,fl,('mean6',None));note='Для выбранной процедуры не хватило данных, использовано среднее за 6 мес.'
        base=pred(hist,fl,('median6',None))
        act=fut[fl].to_numpy(float) if dates[-1]<=f.index[-1] else None
        row=dict(label=spec['label'],unit=UNIT[fl],note=note,dates=[d.strftime('%Y-%m') for d in dates],forecast=[round(v/s,3) for v in y],baseline=[round(v/s,3) for v in base],
            hist_dates=[d.strftime('%Y-%m') for d in hist.index[-24:]],hist=[round(v/s,3) for v in hist[fl].iloc[-24:]],actual=None,wape=None,wape_base=None)
        if act is not None and np.isfinite(act).all():
            row['actual']=[round(v/s,3) for v in act];row['wape']=num(v3.wape(act,y));row['wape_base']=num(v3.wape(act,base))
        res[fl]=row
    return dict(model=m,result=res)

PAGE=r"""<!doctype html><html lang='ru'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<link rel='preconnect' href='https://fonts.googleapis.com'><link rel='preconnect' href='https://fonts.gstatic.com' crossorigin><link rel='stylesheet' href='https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap'>
<title>Обучение и прогноз добычи</title><style>
:root{--navy:#142B4D;--blue:#185ABD;--grey:#55616F;--light:#EEF3FA;--line:#B9C7DC;--ok:#15856E;--warn:#B43A3A}
*{box-sizing:border-box}body{margin:0;font-family:'Inter','Segoe UI',Calibri,Arial,sans-serif;color:var(--navy);background:#F6F8FC;line-height:1.45;-webkit-font-smoothing:antialiased}button,select,input{font-family:inherit}
header{background:var(--navy);color:#fff;padding:12px 32px;display:flex;align-items:center;gap:28px}header h1{margin:0;font-size:23px;font-weight:700;letter-spacing:-.01em}header p{margin:4px 0 0;color:#BFD4F2;font-size:13px;font-weight:400}
.brand{display:flex;flex-direction:column;align-items:center;gap:3px}.brand svg{width:44px;height:44px;display:block}.brand b{font-size:13px;font-weight:700;letter-spacing:.1em}
main{max-width:1280px;margin:20px auto;padding:0 20px;display:grid;grid-template-columns:270px 1fr;gap:20px;align-items:start}
.side{display:flex;flex-direction:column;gap:12px;position:sticky;top:12px}.content{min-width:0}
.step{padding:14px 16px;border-radius:10px;background:#fff;border:2px solid var(--line);cursor:pointer;font-weight:600;font-size:16px;letter-spacing:-.005em;transition:background .25s ease,color .25s ease,border-color .25s ease}
.step small{display:block;font-weight:400;font-size:13px;color:var(--grey);margin-top:2px;transition:color .25s ease}.step.active{background:var(--blue);color:#fff;border-color:var(--blue)}.step.active small{color:#DDE8FA}.step:hover{background:var(--blue);color:#fff;border-color:var(--blue)}.step:hover small{color:#DDE8FA}
.card{background:#fff;border:1px solid var(--line);border-radius:12px;padding:20px;margin-bottom:16px}.card h2{margin:0 0 12px;font-size:18px;font-weight:700;letter-spacing:-.01em}
.el{border:1px solid var(--line);border-radius:8px;padding:10px 12px;background:#fff}
.fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;align-items:stretch}
.fields.one{grid-template-columns:minmax(0,480px)}
.row{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-end}label{display:block;font-size:13px;font-weight:500;color:var(--grey);margin-bottom:4px}
select,input[type=text]{padding:9px 10px;border:1px solid var(--line);border-radius:8px;font-size:14px;min-width:190px;max-width:100%;width:100%}
.chk{display:flex;gap:6px;align-items:center;font-size:14px;font-weight:500;color:var(--navy);margin-right:12px}
button{background:var(--blue);color:#fff;border:0;border-radius:8px;padding:10px 20px;font-size:15px;font-weight:600;cursor:pointer}button:disabled{background:#9DB5DB;cursor:wait}
button.ghost{background:#fff;color:var(--blue);border:2px solid var(--blue);transition:background .25s ease,color .25s ease}button.ghost:hover{background:var(--blue);color:#fff}.hint{font-size:12.5px;color:var(--grey);margin-top:12px}
.btnrow{margin-top:12px}
.msg{padding:10px 14px;border-radius:8px;margin-top:12px;font-size:14px;border:1px solid}.err{background:#FDEEEE;color:var(--warn);border-color:var(--warn)}.okm{background:#E8F5F1;color:var(--ok);border-color:var(--ok)}
.tw{padding:0;overflow:hidden}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th{background:var(--blue);color:#fff;text-align:left;padding:8px 10px;font-weight:600;font-size:13px;letter-spacing:.01em}td{padding:7px 10px;border-bottom:1px solid var(--line)}tr.best td{font-weight:700;background:var(--light)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.grid .card{display:flex;flex-direction:column;gap:10px}.grid .card h2{margin:0}
.kpi{display:flex;gap:12px;margin:0;flex-wrap:wrap}.kpi div{background:var(--light);border:1px solid var(--line);border-radius:8px;padding:8px 12px;font-size:13px;color:var(--grey)}.kpi b{display:block;font-size:20px;font-weight:700;font-variant-numeric:tabular-nums;color:var(--navy)}
.legend{font-size:12px;color:var(--grey)}.legend span{margin-right:12px}.hidden{display:none}svg text{font-size:11px;fill:#55616F}
.go{display:flex;justify-content:flex-end}
@media(max-width:980px){.grid{grid-template-columns:1fr}}
@media(max-width:760px){main{grid-template-columns:1fr}.side{flex-direction:row;position:static}.step{flex:1}}
</style></head><body>
<header><div class='brand'><svg viewBox='0 0 48 48' xmlns='http://www.w3.org/2000/svg'><rect width='48' height='48' rx='12' fill='#185ABD'/><path d='M24 7c2 7 10 11 10 20a10 10 0 0 1-20 0c0-4 2-7 5-9 0 3 1 5 3 5 0-5-1-10 2-16z' fill='#fff'/><path d='M24 24c1 3 5 5 5 9a5 5 0 0 1-10 0c0-3 2-4 3-6 0 2 1 3 2 3 0-2 0-4 0-6z' fill='#FFB020'/><path d='M6 42h36' stroke='#8FB6F0' stroke-width='2' stroke-linecap='round'/></svg><b>GazVPoL</b></div><div><h1>Прогноз добычи месторождения</h1><p>Обучение и прогноз на 6 месяцев · данные: <span id='dp'></span></p></div></header>
<main>
<nav class='side'><div class='step active' id='s1' onclick='show(1)'>Обучение<small>Выбор процедуры по истории</small></div><div class='step' id='s2' onclick='show(2)'>Прогноз<small>Прогноз на 6 месяцев вперёд</small></div></nav>
<div class='content'>
<section id='p1'><div class='card'><h2>Параметры обучения</h2><div class='fields'>
<div class='el'><label for='cut'>Дата отсечения (последний известный месяц)</label><select id='cut'></select></div>
<div class='el'><label>Что прогнозируем</label><div class='row' style='gap:0'><span class='chk'><input type='checkbox' id='foil' checked>Нефть</span><span class='chk'><input type='checkbox' id='fgas' checked>Газ</span></div></div>
<div class='el'><label>Режим</label><span class='chk'><input type='checkbox' id='hrs'>Использовать фактические часы работы</span></div></div>
<div class='btnrow'><button id='btrain' onclick='doTrain()'>Обучить</button></div>
<div class='hint el'>Выбор процедуры идёт только по внутренней проверке на трёх отсечениях до даты отсечения; будущие значения не используются. Режим с часами — оценка эффекта часов, а не прогноз по настоящему плану.</div><div id='m1'></div></div>
<div id='tr' class='hidden'></div></section>
<section id='p2' class='hidden'><div class='card'><h2>Параметры прогноза</h2><div class='fields one'><div class='el'><label for='mod'>Обученная модель</label><select id='mod'></select></div></div><div class='btnrow'><button id='bfc' onclick='doForecast()'>Построить прогноз</button></div><div id='m2'></div></div><div id='fc'></div></section>
</div></main><script>
const $=id=>document.getElementById(id);let MODEL=null;
async function api(u,b){const r=await fetch(u,{method:b?'POST':'GET',headers:{'Content-Type':'application/json'},body:b?JSON.stringify(b):undefined});const j=await r.json();if(!r.ok)throw new Error(j.error||'Ошибка сервера');return j}
function msg(id,t,c){$(id).innerHTML=t?`<div class='msg ${c}'>${t}</div>`:''}
function show(n){$('p1').classList.toggle('hidden',n!=1);$('p2').classList.toggle('hidden',n!=2);$('s1').classList.toggle('active',n==1);$('s2').classList.toggle('active',n==2);if(n==2)loadModels()}
const f1=v=>v==null?'—':v.toFixed(1)
async function init(){const i=await api('/api/info');$('dp').textContent=i.data+' (до '+i.last+')';$('cut').innerHTML=i.months.map(m=>`<option ${m=='2015-12'?'selected':''}>${m}</option>`).join('');fillModels(i.models)}
function fillModels(ms,sel){$('mod').innerHTML=ms.length?ms.slice().reverse().map(m=>`<option value='${m.id}' ${m.id==sel?'selected':''}>${m.title}</option>`).join(''):`<option value=''>Нет обученных моделей — сначала выполните обучение</option>`}
async function loadModels(){const i=await api('/api/info');fillModels(i.models,MODEL&&MODEL.id)}
async function doTrain(){const fl=[$('foil').checked&&'oil',$('fgas').checked&&'gas'].filter(Boolean);if(!fl.length){msg('m1','Выберите хотя бы один показатель.','err');return}
$('btrain').disabled=true;$('btrain').textContent='Идёт обучение…';msg('m1','');
try{const m=await api('/api/train',{cutoff:$('cut').value,fluids:fl,use_hours:$('hrs').checked});MODEL=m;renderTrain(m);msg('m1','Обучение завершено, модель сохранена.','okm')}catch(e){msg('m1',e.message,'err')}
$('btrain').disabled=false;$('btrain').textContent='Обучить'}
function renderTrain(m){let h=`<div class='grid'>`;for(const [k,s] of Object.entries(m.fluids)){h+=`<div class='card'><h2>${k=='oil'?'Нефть':'Газ'}: выбрано «${s.label}»</h2><div class='kpi'><div>Внутренняя ошибка WAPE<b>${f1(s.inner_wape)}%</b></div><div>Отсечение<b>${m.cutoff}</b></div></div><div class='el tw'><table><tr><th>Процедура</th><th>Внутр. WAPE, %</th></tr>${s.table.map((r,i)=>`<tr class='${i==0?'best':''}'><td>${r.label}</td><td>${f1(r.wape)}</td></tr>`).join('')}</table></div></div>`}
h+=`</div><div class='go'><button onclick='goFc()'>Перейти к прогнозу →</button></div>`;$('tr').innerHTML=h;$('tr').classList.remove('hidden')}
async function goFc(){show(2);await loadModels();doForecast()}
async function doForecast(){const id=$('mod').value;if(!id){msg('m2','Сначала выполните обучение.','err');return}$('bfc').disabled=true;$('bfc').textContent='Считаю…';msg('m2','');
try{const r=await api('/api/forecast',{model_id:id});renderFc(r)}catch(e){msg('m2',e.message,'err')}$('bfc').disabled=false;$('bfc').textContent='Построить прогноз'}
function chart(d){const W=500,H=250,L=52,R=12,T=14,B=30;const all=[...d.hist,...d.forecast,...d.baseline,...(d.actual||[])];const mx=Math.max(...all)*1.08,mn=0;const nt=d.hist.length+d.forecast.length;
const X=i=>L+(W-L-R)*i/(nt-1),Y=v=>T+(H-T-B)*(1-(v-mn)/(mx-mn));const n0=d.hist.length;
const pts=(arr,off)=>arr.map((v,i)=>`${X(i+off)},${Y(v)}`).join(' ');
let s=`<svg viewBox='0 0 ${W} ${H}' width='100%'>`;for(let g=0;g<=4;g++){const v=mn+(mx-mn)*g/4;s+=`<line x1='${L}' x2='${W-R}' y1='${Y(v)}' y2='${Y(v)}' stroke='#E3E9F3'/><text x='${L-6}' y='${Y(v)+4}' text-anchor='end'>${v.toFixed(v<10?1:0)}</text>`}
const all_d=[...d.hist_dates,...d.dates];[0,Math.floor(n0/2),n0-1,n0+5].forEach(i=>{s+=`<text x='${X(i)}' y='${H-10}' text-anchor='middle'>${all_d[i]}</text>`});
s+=`<rect x='${X(n0-0.5)}' y='${T}' width='${X(nt-1)-X(n0-0.5)}' height='${H-T-B}' fill='#EAF1FB' opacity='.6'/>`;
s+=`<polyline fill='none' stroke='#8B99AC' stroke-width='2' points='${pts(d.hist,0)}'/>`;
s+=`<polyline fill='none' stroke='#15856E' stroke-width='1.5' stroke-dasharray='5 4' points='${pts([d.hist[n0-1],...d.baseline],n0-1)}'/>`;
if(d.actual)s+=`<polyline fill='none' stroke='#111' stroke-width='2' points='${pts([d.hist[n0-1],...d.actual],n0-1)}'/>`;
s+=`<polyline fill='none' stroke='#185ABD' stroke-width='3.2' points='${pts([d.hist[n0-1],...d.forecast],n0-1)}'/>`;d.forecast.forEach((v,i)=>s+=`<polygon fill='#185ABD' stroke='#fff' points='${X(n0+i)},${Y(v)-6} ${X(n0+i)+6},${Y(v)} ${X(n0+i)},${Y(v)+6} ${X(n0+i)-6},${Y(v)}'/>`);
return s+'</svg>'}
function renderFc(r){const m=r.model;let h=`<div class='grid'>`;for(const [k,d] of Object.entries(r.result)){const csv='data:text/csv;charset=utf-8,'+encodeURIComponent('месяц;прогноз;медиана 6 мес.;факт\n'+d.dates.map((x,i)=>[x,d.forecast[i],d.baseline[i],d.actual?d.actual[i]:''].join(';')).join('\n'));
h+=`<div class='card'><h2>${k=='oil'?'Нефть':'Газ'}: прогноз на 6 месяцев</h2><div class='legend el'><span style='color:#185ABD'>◆ Прогноз («${d.label}»)</span><span style='color:#15856E'>- - Медиана 6 мес.</span><span style='color:#8B99AC'>— История</span>${d.actual?`<span style='color:#111'>— Факт</span>`:''}</div><div class='el'>${chart(d)}<div class='hint' style='margin-top:4px'>Ось Y — ${d.unit}</div></div>${d.wape!=null?`<div class='kpi'><div>Ошибка прогноза WAPE<b>${f1(d.wape)}%</b></div><div>Медиана 6 мес. (для сравнения)<b>${f1(d.wape_base)}%</b></div></div>`:`<div class='hint el' style='margin:0'>Факт за эти месяцы в данных отсутствует — оценка ошибки недоступна.</div>`}${d.note?`<div class='msg err' style='margin:0'>${d.note}</div>`:''}
<div class='el tw'><table><tr><th>Месяц</th><th>Прогноз</th><th>Медиана 6 мес.</th>${d.actual?'<th>Факт</th>':''}</tr>${d.dates.map((x,i)=>`<tr><td>${x}</td><td>${d.forecast[i].toFixed(2)}</td><td>${d.baseline[i].toFixed(2)}</td>${d.actual?`<td>${d.actual[i].toFixed(2)}</td>`:''}</tr>`).join('')}</table></div><div class='el' style='align-self:flex-start'><a href='${csv}' download='forecast_${k}_${m.cutoff}.csv'><button class='ghost'>Скачать CSV</button></a></div></div>`}
$('fc').innerHTML=h+'</div>'}
init().catch(e=>msg('m1',e.message,'err'))
</script></body></html>"""

class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def send(self,code,body,ctype='application/json; charset=utf-8'):
        b=body if isinstance(body,bytes) else json.dumps(body,ensure_ascii=False).encode('utf-8')
        self.send_response(code);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
    def do_GET(self):
        if self.path=='/': self.send(200,PAGE.encode('utf-8'),'text/html; charset=utf-8')
        elif self.path=='/api/info':
            try: self.send(200,info())
            except Exception as e: self.send(500,{'error':str(e)})
        else: self.send(404,{'error':'not found'})
    def do_POST(self):
        try:
            body=json.loads(self.rfile.read(int(self.headers.get('Content-Length',0))) or b'{}')
            if self.path=='/api/train': self.send(200,train(body))
            elif self.path=='/api/forecast': self.send(200,forecast(body))
            else: self.send(404,{'error':'not found'})
        except ValueError as e: self.send(400,{'error':str(e)})
        except Exception as e: self.send(500,{'error':'Внутренняя ошибка: '+str(e)})

def serve(host='127.0.0.1',port=8501):
    return ThreadingHTTPServer((host,port),H)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data/data.xlsx');ap.add_argument('--port',type=int,default=8501);a=ap.parse_args()
    CFG['data']=a.data;data()
    print(f'Интерфейс: http://127.0.0.1:{a.port}  (остановка: Ctrl+C)')
    serve(port=a.port).serve_forever()
