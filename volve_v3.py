"""Volve v3: прямые горизонты, внутренний выбор, история против фактических часов.
Запуск: python volve_v3.py --data data/data.xlsx --out reports/v3
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WINDOWS=[(1,'2009-12-01'),(2,'2011-12-01'),(3,'2013-12-01'),(4,'2014-12-01'),(5,'2015-12-01')]
EPS=1e-6
RULES=[('mean6',None),('median6',None),('last',None)]
CAND_HIST=RULES+[(m,a) for m in ('ridge','ridge_wnf') for a in (1.,10.,100.)]
CAND_HRS=CAND_HIST+[(m,a) for m in ('ridge_h','ridge_wnf_h') for a in (1.,10.,100.)]
MODELS={'ridge':(None,False),'ridge_wnf':('wnf',False),'ridge_wc':('wc',False),'ridge_h':(None,True),'ridge_wnf_h':('wnf',True)}
LABELS={'auto_inner':'Автовыбор (история)','mean6':'Среднее 6 мес.','median6':'Медиана 6 мес.','ridge_a10':'Ridge alpha=10','ridge_wnf_a10':'Ridge + ln(ВНФ)','ridge_wc_a10':'Ridge + ln(вода/(вода+нефть))','well_auto':'Скважинный автовыбор','well_median6':'Скважинная медиана','rate6_median_hours':'Дебит × медиана часов','auto_hours':'Автовыбор (факт. часы)','ridge_h_a10':'Ridge + факт. часы','ridge_wnf_h_a10':'Ridge + ln(ВНФ) + факт. часы','rate6_actual_hours':'Дебит × факт. часы'}
FL={'oil':'Нефть','gas':'Газ'}
MODEL_RU={'mean6':'среднее 6 мес.','median6':'медиана 6 мес.','last':'последнее значение','ridge':'Ridge','ridge_wnf':'Ridge + ln(ВНФ)','ridge_h':'Ridge + факт. часы','ridge_wnf_h':'Ridge + ln(ВНФ) + факт. часы'}
HOURS_MODELS={'auto_hours','ridge_h_a10','ridge_wnf_h_a10','rate6_actual_hours'}

def wape(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    return float(100*np.abs(y-p).sum()/np.abs(y).sum()) if np.isfinite(y).all() and np.isfinite(p).all() and np.abs(y).sum()>0 else np.nan

def load_data(path):
    m=pd.read_excel(path,sheet_name='Monthly Production Data',header=None).iloc[2:].copy()
    m.columns=['WELL','NPD_CODE','YEAR','MONTH','hours','oil','gas','water','gi','wi']
    for c in m.columns[1:]: m[c]=pd.to_numeric(m[c],errors='coerce')
    m=m.dropna(subset=['YEAR','MONTH']);m['WELL']=m.WELL.str.strip()
    m['DATE']=pd.to_datetime(dict(year=m.YEAR.astype(int),month=m.MONTH.astype(int),day=1))
    if m.duplicated(['WELL','DATE']).any(): raise ValueError('Duplicate well-month')
    for c in ('oil','gas','water'): m[c]=m[c].fillna(0.)
    idx=pd.date_range(m.DATE.min(),m.DATE.max(),freq='MS')
    wells={w:g.set_index('DATE')[['oil','gas','water','hours']].sort_index().reindex(idx) for w,g in m.groupby('WELL') if (g.oil+g.gas).sum()>0}
    field=m.groupby('DATE')[['oil','gas','water']].sum().reindex(idx)
    hours=m.loc[m.oil+m.gas>0].groupby('DATE').hours.sum()
    field['hours']=hours.reindex(idx,fill_value=0.)
    return m,field,wells

def trim(df):
    active=(df.oil.fillna(0)+df.gas.fillna(0))>0
    return df.loc[active[active].index[0]:].copy() if active.any() else df.iloc[:0].copy()

def features(df,o,fluid,phys=None,hours_target=None):
    """Признаки на дате o. ВНФ = вода/(вода+нефть+газ) за период; phys='wc' — вода/(вода+нефть)."""
    past=df.iloc[:o+1];y=past[fluid].to_numpy(float)
    if len(y)<6 or not np.isfinite(y[-6:]).all(): return None
    scale=max(float(np.mean(np.abs(y[-6:]))),1.)
    x=[y[-k]/scale for k in (1,2,3,6)]+[np.mean(y[-3:])/scale,np.mean(y[-6:])/scale,np.std(y[-6:])/scale]
    if phys:
        oil,gas,water=(past[c].to_numpy(float)[-6:] for c in ('oil','gas','water'))
        liquid=water+oil+gas if phys=='wnf' else water+oil
        if not (np.isfinite(liquid).all() and liquid[-1]>0 and (liquid>0).any()): return None
        valid=liquid>0
        last=max(water[-1]/liquid[-1],EPS);period=max(water[valid].sum()/liquid[valid].sum(),EPS)
        x += [float(np.log(last)),float(np.log(period))]
    if hours_target is not None:
        h=past.hours.to_numpy(float)[-6:];hs=max(float(np.mean(h)),1.)
        if not (np.isfinite(h).all() and np.isfinite(hours_target)): return None
        x += [float(hours_target)/hs,float(h[-1])/hs]
    return np.asarray(x,float),scale

def samples(df,fluid,h,phys,use_hours):
    X,Y,meta=[],[],[]
    for o in range(5,len(df)-h):
        f=features(df,o,fluid,phys,df.hours.iloc[o+h] if use_hours else None);y=df[fluid].iloc[o+h]
        if f is None or not np.isfinite(y): continue
        x,s=f;X.append(x);Y.append(y/s);meta.append((o,o+h,s))
    return np.asarray(X),np.asarray(Y),meta

def predict(df,fluid,cfg,diagnostics=False,fut_hours=None):
    name,alpha=cfg;y=df[fluid].to_numpy(float);tr=[]
    if name in ('mean6','median6','last'):
        rule={'mean6':np.mean,'median6':np.median,'last':lambda x:x[-1]}[name]
        if len(y)<6 or not np.isfinite(y[-6:]).all(): raise ValueError('Missing recent history')
        if diagnostics:
            for h in range(1,7):
                for o in range(5,len(df)-h):
                    tail=y[o-5:o+1]
                    if np.isfinite(tail).all() and np.isfinite(y[o+h]):
                        tr.append(dict(origin=df.index[o],DATE=df.index[o+h],horizon=h,actual=y[o+h],pred=max(0.,float(rule(tail)))))
        return np.full(6,max(0.,float(rule(y[-6:])))),tr
    phys,use_hours=MODELS[name]
    if use_hours and (fut_hours is None or len(fut_hours)<6): raise ValueError('Future hours required')
    pred=[]
    for h in range(1,7):
        f=features(df,len(df)-1,fluid,phys,fut_hours[h-1] if use_hours else None)
        if f is None: raise ValueError('Insufficient features')
        xx,scale=f
        X,Y,meta=samples(df,fluid,h,phys,use_hours)
        if len(Y)<6: raise ValueError('Too few training pairs')
        reg=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(X,Y)
        pred.append(max(0.,float(reg.predict(xx[None])[0])*scale))
        if diagnostics:
            fitted=np.maximum(reg.predict(X),0.)
            for z,(o,t,s) in enumerate(meta): tr.append(dict(origin=df.index[o],DATE=df.index[t],horizon=h,actual=Y[z]*s,pred=fitted[z]*s))
    return np.asarray(pred),tr

def tuning(df,fluid,cands):
    rows=[]
    for cfg in cands:
        scores=[]
        for end in (len(df)-6,len(df)-12,len(df)-18):
            if end<18: continue
            try:
                p,_=predict(df.iloc[:end],fluid,cfg,fut_hours=df.hours.iloc[end:end+6].to_numpy(float))
                score=wape(df[fluid].iloc[end:end+6],p)
                if np.isfinite(score): scores.append(score)
            except ValueError: pass
        rows.append(dict(model=cfg[0],alpha=cfg[1],inner_wape=float(np.mean(scores)) if scores else np.nan,n_folds=len(scores)))
    ok=[(r['inner_wape'],i) for i,r in enumerate(rows) if np.isfinite(r['inner_wape'])]
    return cands[min(ok)[1]] if ok else ('mean6',None),rows

def run_window(field,wells,window,cutoff):
    cutoff=pd.Timestamp(cutoff);dates=pd.date_range(cutoff+pd.offsets.MonthBegin(),periods=6,freq='MS')
    hist=trim(field.loc[:cutoff]);fut=field.reindex(dates);fh=fut.hours.to_numpy(float)
    rec=[];train=[];grids=[];choices=[];coverage=[];wellrows=[]
    def save(fluid,scope,scenario,model,p):
        for h,(d,a,b) in enumerate(zip(dates,fut[fluid],p),1): rec.append(dict(window=window,fluid=fluid,scope=scope,scenario=scenario,model=model,horizon=h,DATE=d,actual=float(a),pred=float(b)))
    def choose(df,fluid,scope,cands):
        cfg,grid=tuning(df,fluid,cands)
        grids.extend(dict(window=window,fluid=fluid,scope=scope,**r) for r in grid)
        row=next(r for r in grid if r['model']==cfg[0] and (cfg[1] is None or r['alpha']==cfg[1]))
        choices.append(dict(window=window,fluid=fluid,scope=scope,selected=cfg[0],alpha=cfg[1],inner_wape=row['inner_wape'],n_folds=row['n_folds'],history_months=len(df),fallback=row['n_folds']==0))
        return cfg
    for fluid in ('oil','gas'):
        cfg=choose(hist,fluid,'field',CAND_HIST);cfg_h=choose(hist,fluid,'field_hours',CAND_HRS)
        fixed=[('auto_inner',cfg),('mean6',('mean6',None)),('median6',('median6',None)),('ridge_a10',('ridge',10.)),('ridge_wnf_a10',('ridge_wnf',10.)),('ridge_wc_a10',('ridge_wc',10.))]
        for label,c in fixed:
            p,tr=predict(hist,fluid,c,True);save(fluid,'field','history_only',label,p)
            train.extend(dict(window=window,fluid=fluid,scope='field',model=label,**r) for r in tr)
        for label,c in [('auto_hours',cfg_h),('ridge_h_a10',('ridge_h',10.)),('ridge_wnf_h_a10',('ridge_wnf_h',10.))]:
            p,_=predict(hist,fluid,c,False,fh);save(fluid,'field','actual_hours',label,p)
        recent=hist.iloc[-6:];ok=recent.hours>0
        rate=float(recent.loc[ok,fluid].sum()/recent.loc[ok,'hours'].sum()) if ok.any() else 0.
        save(fluid,'field','actual_hours','rate6_actual_hours',rate*fh)
        save(fluid,'field','history_only','rate6_median_hours',np.full(6,rate*float(recent.hours.median())))
        sums={k:np.zeros(6) for k in ('well_auto','well_mean6','well_median6')}
        for well,df in wells.items():
            wh=trim(df.loc[:cutoff]);included=len(wh)>=6 and np.isfinite(wh[fluid].iloc[-6:]).all()
            actual=df[fluid].reindex(dates).fillna(0.).to_numpy(float)
            coverage.append(dict(window=window,fluid=fluid,WELL=well,status='included' if included else 'unseen_or_insufficient_history',test_volume=float(actual.sum())))
            if not included: continue
            wc=choose(wh,fluid,well,CAND_HIST)
            for label,c in [('well_auto',wc),('well_mean6',('mean6',None)),('well_median6',('median6',None))]:
                try: p,_=predict(wh,fluid,c)
                except ValueError: p,_=predict(wh,fluid,('mean6',None))
                sums[label]+=p
                for h,(d,a,b) in enumerate(zip(dates,actual,p),1): wellrows.append(dict(window=window,fluid=fluid,WELL=well,model=label,horizon=h,DATE=d,actual=a,pred=b))
        for label,p in sums.items(): save(fluid,'known_wells','history_only',label,p)
    return dict(predictions=rec,train_fitted=train,inner_validation=grids,model_choices=choices,coverage=coverage,well_predictions=wellrows)

def summarize(pr):
    keys=['window','fluid','scope','scenario','model'];rows=[]
    for key,g in pr.groupby(keys):
        a,p=g.actual.to_numpy(float),g.pred.to_numpy(float)
        rows.append(dict(zip(keys,key),WAPE=wape(a,p),MAE=float(np.mean(np.abs(a-p))),RMSE=float(np.sqrt(np.mean((a-p)**2))),n_valid=int((np.isfinite(a)&np.isfinite(p)).sum())))
    met=pd.DataFrame(rows)
    summ=met.groupby(keys[1:]).WAPE.agg(lambda x:float(np.sqrt(np.mean(x.to_numpy()**2))) if len(x)==5 and x.notna().all() else np.nan).rename('RMS_WAPE').reset_index()
    return met,summ

def rate_metrics(pr,field):
    """Приложение: ошибка по удельному дебиту (объём / фактические часы месяца)."""
    h=field.hours;rows=[]
    for key,g in pr.loc[pr.scope=='field'].groupby(['window','fluid','scenario','model']):
        hh=h.reindex(g.DATE).to_numpy(float);ok=hh>0
        rows.append(dict(zip(['window','fluid','scenario','model'],key),WAPE_rate=wape(g.actual.to_numpy(float)[ok]/hh[ok],g.pred.to_numpy(float)[ok]/hh[ok])))
    r=pd.DataFrame(rows)
    s=r.groupby(['fluid','scenario','model']).WAPE_rate.agg(lambda x:float(np.sqrt(np.mean(x.to_numpy()**2))) if len(x)==5 and x.notna().all() else np.nan).rename('RMS_WAPE_rate').reset_index()
    return r,s

def artifacts(frames,dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    pr=frames['predictions'];tr=frames['train_fitted'];met=frames['window_metrics'];summ=frames['summary'];ch=frames['model_choices']
    pics=dest/'figures';pics.mkdir(exist_ok=True);manifest=[]
    def save(fig,key,title,caption):
        fig.tight_layout();fig.savefig(pics/(key+'.png'),dpi=145,bbox_inches='tight');plt.close(fig)
        manifest.append(dict(id=key,title=title,caption=caption,file=key+'.png'))
    base_style={'mean6':('#CE7E00','--','o',1.3),'median6':('#15856E','--','s',1.3),'well_median6':('#8C4BB1','--','^',1.3)}
    for w in range(1,6):
        for fl in ('oil','gas'):
            scale=1e3 if fl=='oil' else 1e6;unit='тыс. ст. м³/мес.' if fl=='oil' else 'млн ст. м³/мес.'
            g=pr.loc[(pr.window==w)&(pr.fluid==fl)]
            sel=ch.loc[(ch.window==w)&(ch.fluid==fl)&(ch.scope=='field')].iloc[0]
            alpha='' if pd.isna(sel.alpha) else f', alpha={sel.alpha:g}'
            auto_label=f'Автовыбор: {MODEL_RU[sel.selected]}{alpha}'+(' (запасное правило: мало истории)' if sel.fallback else '')
            auto=g.loc[g.model=='auto_inner'].sort_values('DATE')
            twins=[n for n in base_style if np.allclose(g.loc[g.model==n].sort_values('DATE').pred.to_numpy(),auto.pred.to_numpy())]
            fig,axs=plt.subplots(3,1,figsize=(12,8),sharex=True)
            a=g.groupby('DATE').actual.first();axs[0].plot(a.index,a/scale,'ko-',lw=2,label='Факт',zorder=5)
            for name,(color,ls,mk,lw) in base_style.items():
                k=g.loc[g.model==name].sort_values('DATE')
                for ax,col,s in zip(axs,('pred','absolute_error','absolute_relative_error_pct'),(scale,scale,1)):
                    ax.plot(k.DATE,k[col]/s,ls=ls,marker=mk,color=color,lw=lw,ms=5,alpha=.8,label=LABELS[name] if ax is axs[0] else None,zorder=3)
            for ax,col,s in zip(axs,('pred','absolute_error','absolute_relative_error_pct'),(scale,scale,1)):
                ax.plot(auto.DATE,auto[col]/s,'-',marker='D',color='#185ABD',lw=3.4,ms=8,mec='white',mew=1.2,label=auto_label if ax is axs[0] else None,zorder=10)
            score=met.loc[(met.window==w)&(met.fluid==fl)&(met.model=='auto_inner'),'WAPE'].iloc[0]
            title=f'{FL[fl]}: окно {w}, прогноз и ошибки · WAPE автовыбора {score:.1f}%'
            axs[0].set_title(title);axs[0].legend(fontsize=8,ncol=2,loc='best')
            if twins: axs[0].text(.01,.02,'Кривая автовыбора совпадает с: '+', '.join(LABELS[n] for n in twins)+' (нарисована поверх)',transform=axs[0].transAxes,fontsize=8,color='#185ABD',bbox=dict(fc='white',ec='#185ABD',alpha=.9))
            for ax,label in zip(axs,(unit,'Абсолютная ошибка, '+unit,'Абс. относительная ошибка, %')): ax.set_ylabel(label);ax.grid(alpha=.2)
            fig.autofmt_xdate();save(fig,f'T{w}_{fl}',f'{FL[fl]}: прогноз и ошибки, окно {w}','Синяя жирная линия с ромбами — автовыбор по истории. Если он совпадает с фиксированным правилом, линии накладываются; это отмечено на графике.')
            tg=tr.loc[(tr.window==w)&(tr.fluid==fl)&(tr.model=='auto_inner')]
            fig,axs=plt.subplots(3,1,figsize=(12,7.5),sharex=True)
            for h,k in tg.groupby('horizon'):
                for ax,col,s in zip(axs,('error','absolute_error','absolute_relative_error_pct'),(scale,scale,1)): ax.plot(k.DATE,k[col]/s,label=f'h={h}',alpha=.7)
            title=f'{FL[fl]}: окно {w}, обучающий период · {auto_label}';axs[0].set_title(title);axs[0].legend(ncol=6)
            for ax,label in zip(axs,('Знаковая ошибка, '+unit,'Абсолютная ошибка, '+unit,'Абс. относительная ошибка, %')): ax.set_ylabel(label);ax.grid(alpha=.2)
            fig.autofmt_xdate();save(fig,f'R{w}_{fl}',f'{FL[fl]}: ошибки на обучающем периоде, окно {w}','Ridge: in-sample подгонка. Для среднего/медианы — исторические ошибки правила. Не оценка будущей точности. Линии — горизонты 1…6.')
    order=['auto_inner','mean6','median6','ridge_a10','ridge_wnf_a10','ridge_wc_a10','well_median6','well_auto','rate6_median_hours','auto_hours','ridge_h_a10','ridge_wnf_h_a10','rate6_actual_hours']
    fig,axs=plt.subplots(1,2,figsize=(15,6.5))
    for ax,fl in zip(axs,('oil','gas')):
        z=summ.loc[(summ.fluid==fl)&(summ.model.isin(order))].drop_duplicates('model').set_index('model').reindex(order)
        ax.barh(range(len(z)),z.RMS_WAPE,color=['#185ABD' if k=='auto_inner' else ('#D9822B' if k in HOURS_MODELS else '#8B99AC') for k in order])
        ax.set_yticks(range(len(z)),[LABELS[k] for k in order],fontsize=8);ax.invert_yaxis();ax.set_title(FL[fl]);ax.set_xlabel('RMS WAPE, %')
        for i,v in enumerate(z.RMS_WAPE): ax.text(v+.4,i,f'{v:.1f}%',va='center')
    save(fig,'S1_summary','Сравнение методов','Серые и синий — только история; оранжевые — модели с фактическими часами месяца прогноза (не прогноз по настоящему плану). Пять окон — контрольная проверка кейса.')
    for fl in ('oil','gas'):
        z=met.loc[(met.fluid==fl)&(met.scope!='known_wells')|(met.fluid==fl)&met.model.isin(['well_auto','well_median6'])].query("model in @order").drop_duplicates(['model','window']).pivot(index='model',columns='window',values='WAPE').reindex(order)
        fig,ax=plt.subplots(figsize=(12,6));im=ax.imshow(z,aspect='auto',cmap='YlOrRd',vmin=0,vmax=100)
        ax.set_yticks(range(len(z)),[LABELS[k] for k in order]);ax.set_xticks(range(5),range(1,6));ax.set_xlabel('Окно');ax.set_title(FL[fl])
        for i in range(len(z)):
            for j in range(5): ax.text(j,i,f'{z.iloc[i,j]:.1f}',ha='center',va='center')
        fig.colorbar(im,ax=ax);save(fig,'S2_'+fl,FL[fl]+': WAPE по окнам','Числа — WAPE, %. Цвет ограничен 100%, значения могут быть выше.')
    def lines(key,names,title,caption):
        fig,axs=plt.subplots(1,2,figsize=(12,5))
        for ax,fl in zip(axs,('oil','gas')):
            for name in names:
                k=met.loc[(met.fluid==fl)&(met.model==name)].drop_duplicates('window').sort_values('window')
                ax.plot(k.window,k.WAPE,'o-',label=LABELS[name],lw=3 if name=='auto_inner' else 1.5,zorder=10 if name=='auto_inner' else 3)
            ax.set_title(FL[fl]);ax.set_xlabel('Окно');ax.set_ylabel('WAPE, %');ax.legend(fontsize=7);ax.grid(alpha=.2)
        save(fig,key,title,caption)
    lines('S3_physical',['ridge_a10','ridge_wnf_a10','ridge_wc_a10','auto_inner'],'Физический признак: ln(ВНФ)','ВНФ = вода/(вода+нефть+газ) за период, по определению наставника; ln с нижней границей 1e-6. Вариант вода/(вода+нефть) — для сравнения.')
    lines('S4_wells',['auto_inner','median6','well_auto','well_median6'],'Скважинное сравнение (дополнительная гипотеза)','Дополнительная гипотеза; в требованиях кейса итоговая оценка — по месторождению.')
    lines('S7_hours',['auto_inner','auto_hours','rate6_median_hours','rate6_actual_hours','ridge_h_a10'],'Класс моделей с фактическими часами','Оранжевые модели используют фактические часы месяца прогноза. Это не прогноз по настоящему плану: показывает, что даёт знание часов.')
    cov=frames['coverage'];cv=[]
    for (w,fl),g in cov.groupby(['window','fluid']): cv.append(dict(window=w,fluid=fl,uncovered_pct=100*g.loc[g.status!='included','test_volume'].sum()/g.test_volume.sum()))
    cv=pd.DataFrame(cv);frames['coverage_summary']=cv
    fig,ax=plt.subplots(figsize=(11,4))
    for fl,shift in [('oil',-.18),('gas',.18)]:
        k=cv.loc[cv.fluid==fl];ax.bar(k.window+shift,k.uncovered_pct,width=.34,label=FL[fl])
    ax.legend();ax.set_xlabel('Окно');ax.set_ylabel('Доля факта вне скважинного прогноза, %')
    save(fig,'S5_coverage','Покрытие скважинного прогноза','Стволы без достаточной истории (cold start) в скважинной сумме не прогнозируются. Это доля факта, а не доказанная доля итоговой ошибки.')
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for ax,fl in zip(axs,('oil','gas')):
        for name in ('auto_inner','mean6','median6','auto_hours'):
            g=pr.loc[(pr.fluid==fl)&(pr.model==name)&(pr.scope=='field')]
            ax.plot(range(1,7),[wape(k.actual,k.pred) for h,k in g.groupby('horizon')],'o-',label=LABELS[name],lw=3 if name=='auto_inner' else 1.5,zorder=10 if name=='auto_inner' else 3)
        ax.set_title(FL[fl]);ax.set_xlabel('Горизонт, мес.');ax.set_ylabel('WAPE по пяти датам, %');ax.legend(fontsize=7)
    save(fig,'S6_horizons','Ошибка по горизонтам','WAPE отдельно по каждому горизонту — другая агрегация, не RMS WAPE по окнам.')
    (dest/'figure_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    with pd.ExcelWriter(dest/'Volve_v3_metrics.xlsx',engine='openpyxl') as writer:
        for name in ('summary','window_metrics','rate_summary','model_choices','coverage','coverage_summary','predictions','inner_validation','well_predictions'): frames[name].to_excel(writer,sheet_name=name[:31],index=False)
    return manifest

def run(path='data/data.xlsx',dest='reports/v3',render=True):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    monthly,field,wells=load_data(path);collected={}
    for w,cut in WINDOWS:
        for name,rows in run_window(field,wells,w,cut).items(): collected.setdefault(name,[]).extend(rows)
        print('Completed window',w,flush=True)
    return finish(collected,field,monthly,path,dest,render)

def finish(collected,field,monthly,path,dest,render=True):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    frames={k:pd.DataFrame(v) for k,v in collected.items()}
    frames['window_metrics'],frames['summary']=summarize(frames['predictions'])
    frames['rate_metrics'],frames['rate_summary']=rate_metrics(frames['predictions'],field)
    for name in ('predictions','train_fitted'):
        df=frames[name];df['error']=df.pred-df.actual;df['absolute_error']=df.error.abs()
        df['absolute_relative_error_pct']=np.where(df.actual!=0,100*df.absolute_error/df.actual.abs(),np.nan)
    if render: artifacts(frames,dest)
    for name,df in frames.items(): df.to_csv(dest/(name+'.csv'),index=False)
    audit={'input_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'monthly_rows':len(monthly),'windows':5,'main_scenario':'history_only','hours_class':'actual_hours (not an operational forecast)','archive_plan_available':False}
    (dest/'execution_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return frames

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/data.xlsx');p.add_argument('--out',default='reports/v3');a=p.parse_args()
    print(run(a.data,a.out)['summary'].to_string(index=False))
