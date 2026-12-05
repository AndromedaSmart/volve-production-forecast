"""Сборка статической демо-версии для GitHub Pages.
Рассчитывает заранее обучение и прогноз для всех дат отсечения и пишет site/index.html + site/demo.json.
Запуск: python build_pages.py --data data/data.xlsx --out site
"""
import argparse, json, os, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
import volve_app as A

STATIC_API = r"""let _demo=null,SAVED=[],MODELS={};
const pick=(o,ks)=>Object.fromEntries(Object.entries(o).filter(([k])=>ks.includes(k)));
async function api(u,b){
  if(!_demo){const r=await fetch('demo.json');if(!r.ok)throw new Error('Не удалось загрузить demo.json');_demo=await r.json()}
  if(u=='/api/info') return {months:_demo.months,last:_demo.last,data:'демо: результаты рассчитаны заранее',models:SAVED};
  if(u=='/api/train'){
    const hrs=b.use_hours?1:0,e=_demo.items[b.cutoff+'|'+hrs];
    if(!e) throw new Error(hrs?'Режим с фактическими часами доступен, только если часы за 6 месяцев после отсечения есть в данных.':'Для этой даты отсечения нет расчёта.');
    const names={oil:'нефть',gas:'газ'};
    const m={id:b.cutoff+'|'+hrs+'|'+b.fluids.join(''),title:`отсечение ${b.cutoff} · ${hrs?'с факт. часами':'только история'} · ${b.fluids.map(x=>names[x]).join(', ')}`,cutoff:b.cutoff,use_hours:!!hrs,fluids:pick(e.train,b.fluids)};
    MODELS[m.id]=m;SAVED=SAVED.filter(x=>x.id!=m.id);SAVED.push({id:m.id,title:m.title});return m}
  if(u=='/api/forecast'){
    const m=MODELS[b.model_id];if(!m) throw new Error('Модель не найдена: сначала выполните обучение.');
    const e=_demo.items[m.cutoff+'|'+(m.use_hours?1:0)];return {model:m,result:pick(e.forecast,Object.keys(m.fluids))}}
  throw new Error('Неизвестный запрос')}
"""
NOTICE = ('<div style="background:#FFF4D6;color:#5A4300;padding:10px 32px;font-size:13px">'
          'Демонстрационная версия: результаты рассчитаны заранее для всех дат отсечения. '
          'Для своих данных запустите приложение локально (см. README).</div>')

def make_page():
    lines = A.PAGE.split('\n')
    idx = [i for i, l in enumerate(lines) if l.startswith('async function api(')]
    if len(idx) != 1:
        raise SystemExit('Не найдена функция api() в volve_app.PAGE')
    lines[idx[0]] = STATIC_API
    html = '\n'.join(lines)
    if '</header>' not in html:
        raise SystemExit('Не найден тег </header> в volve_app.PAGE')
    return html.replace('</header>', '</header>' + NOTICE, 1)

def work(args):
    data, cut, use_hours, tmp = args
    A.CFG['data'] = data
    A.CFG['models'] = Path(tmp)
    try:
        m = A.train({'cutoff': cut, 'fluids': ['oil', 'gas'], 'use_hours': use_hours})
    except ValueError:
        return cut, use_hours, None
    return cut, use_hours, {'train': m['fluids'], 'forecast': A.forecast({'model_id': m['id']})['result']}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/data.xlsx')
    ap.add_argument('--out', default='site')
    ap.add_argument('--limit', type=int, default=0, help='только последние N дат (для проверки)')
    a = ap.parse_args()
    A.CFG['data'] = a.data
    A.CFG['models'] = Path(tempfile.mkdtemp())
    info = A.info()
    months = info['months'][-a.limit:] if a.limit else info['months']
    last = pd.Period(info['last'], 'M')
    tmp = tempfile.mkdtemp()
    tasks = [(a.data, c, h, tmp) for c in months for h in (False, True)
             if not h or pd.Period(c, 'M') + 6 <= last]
    items = {}
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as ex:
        for i, (cut, h, res) in enumerate(ex.map(work, tasks, chunksize=1), 1):
            if res is not None:
                items[f'{cut}|{int(h)}'] = res
            print(f'{i}/{len(tasks)} {cut} hours={h}', flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'index.html').write_text(make_page(), encoding='utf-8')
    (out / 'demo.json').write_text(json.dumps({'months': months, 'last': info['last'], 'items': items},
                                              ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    (out / '.nojekyll').write_text('')
    print('Готово:', out, len(items), 'расчётов')

if __name__ == '__main__':
    main()
