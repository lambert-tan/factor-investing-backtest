"""Strict import and evaluation path for the unchanged WRDS/CRSP specification."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

def run_original_extension(scorer=None,root=Path('aim_extension')):
    root=Path(root);folder=root/'wrds_extension';out=root/'results'
    paths={name:folder/name for name in ['quarterly_panel.csv','monthly_returns.csv','benchmark_monthly.csv']}
    feature_spec=pd.read_csv('output/model_features.csv');features=feature_spec.feature.tolist()
    contract={'quarterly_panel.csv':['formation_date','label_end_date','PERMNO','TICKER','public_date','fwd_ret_3m']+features,'monthly_returns.csv':['PERMNO','date','RETURN'],'benchmark_monthly.csv':['date','total_return'],'notes':['Supply the full eligible quarterly cross-section including stocks whose future outcomes are missing.','Financial ratios must use the same WRDS definitions and units as the original handoff, with public_date strictly before formation and age at most 120 days.','Supply continuous formation quarters through 2026Q3 and outcome data only through the last completed holding quarter.','monthly_returns must include verified total returns and resolved delisting proceeds. Do not fill unknown outcomes with zero.','benchmark_monthly must be actual market-index total returns in decimal units, not price-only returns.']}
    (root/'wrds_extension_requirements.json').write_text(json.dumps(contract,indent=2))
    missing=[name for name,path in paths.items() if not path.exists()]
    if missing:
        status={'status':'pending_source_data','reason':'Matching post-2022 WRDS/CRSP data are not present. Public-data results are a separate specification.','missing_files':missing}
        (out/'original_model_status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2));return status
    if scorer is None:raise RuntimeError('Run the original modelling cells before the unchanged-model extension.')
    new=pd.read_csv(paths['quarterly_panel.csv'],parse_dates=['formation_date','label_end_date','public_date'])
    monthly=pd.read_csv(paths['monthly_returns.csv'],parse_dates=['date'])
    benchmark=pd.read_csv(paths['benchmark_monthly.csv'],parse_dates=['date'])
    for name,df in [('quarterly_panel.csv',new),('monthly_returns.csv',monthly),('benchmark_monthly.csv',benchmark)]:
        missing_cols=set(contract[name])-set(df)
        if missing_cols:raise ValueError(f'{name}: missing columns {sorted(missing_cols)}')
    assert not new.duplicated(['PERMNO','formation_date']).any()
    assert new.formation_date.max()>=pd.Timestamp('2026-09-01')
    assert (new.public_date.dropna()<new.loc[new.public_date.notna(),'formation_date']).all()
    financial=[f for f in features if f not in ['ret_1m','past_ret_3m','past_ret_6m','past_ret_12m','mom_12_2','vol_12m','log_volume','gics_sector','gics_ind_group','gics_industry']]
    stale=(new.formation_date-new.public_date).dt.days.gt(120)|new.public_date.isna()
    assert new.loc[stale,financial].isna().all().all(),'Stale financial information must be blank'
    old=pd.read_csv('output/quarterly_model_panel.csv',parse_dates=['formation_date','label_end_date'])
    overlap=new.merge(old,on=['PERMNO','formation_date'],suffixes=('_new','_old'))
    for f in features+['fwd_ret_3m']:
        assert np.allclose(overlap[f+'_new'],overlap[f+'_old'],equal_nan=True),f'Historical overlap differs: {f}'
    panel=pd.concat([old,new[new.formation_date.gt(old.formation_date.max())]],ignore_index=True)
    monthly['month']=monthly.date.dt.to_period('M');benchmark['month']=benchmark.date.dt.to_period('M')
    assert not monthly.duplicated(['PERMNO','month']).any()
    assert not benchmark.month.duplicated().any()
    returns=monthly.set_index(['PERMNO','month']).RETURN;bench=benchmark.set_index('month').total_return
    all_holdings=[];results=[]
    for t in sorted(new.loc[new.formation_date.ge(pd.Timestamp('2023-12-01')),'formation_date'].unique()):
        scored=scorer(panel,t).sort_values(['pred_ret_3m','PERMNO'],ascending=[False,True])
        assert len(scored)>=60
        scored['basket']='Middle';scored.loc[scored.head(30).index,'basket']='Top';scored.loc[scored.tail(30).index,'basket']='Bottom'
        months=[pd.Timestamp(t).to_period('M')+k for k in [1,2,3]]
        def realised(p):
            values=returns.reindex(pd.MultiIndex.from_tuples([(p,m) for m in months]))
            return (1+values).prod()-1 if values.notna().all() else np.nan
        scored['actual_return']=scored.PERMNO.map(realised)
        scored=scored.merge(new[['PERMNO','formation_date','TICKER']],on=['PERMNO','formation_date'],validate='one_to_one')
        selected=scored[scored.basket.ne('Middle')].copy();selected['initial_weight']=1/30;all_holdings.append(selected)
        b=bench.reindex(months);br=(1+b).prod()-1 if b.notna().all() else np.nan
        strict=lambda v:float(v.mean()) if v.notna().all() else np.nan
        results.append({'formation_date':t,'holding_quarter':str(months[-1].asfreq('Q')),'n_scored':len(scored),'missing_outcomes':int(scored.actual_return.isna().sum()),'top_return':strict(scored.loc[scored.basket.eq('Top'),'actual_return']),'bottom_return':strict(scored.loc[scored.basket.eq('Bottom'),'actual_return']),'ew_return':strict(scored.actual_return),'market_index_return':br})
    pd.concat(all_holdings).to_csv(out/'original_model_extended_holdings.csv',index=False)
    pd.DataFrame(results).to_csv(out/'original_model_extended_results.csv',index=False)
    status={'status':'executed','windows':len(results),'interpretation':'Review missing outcome counts before claiming full evaluation.'}
    (out/'original_model_status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2));return status
