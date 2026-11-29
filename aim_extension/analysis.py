"""Separate public-data Step 4–5 experiment. Never substitutes for the WRDS model."""
from pathlib import Path
import json,hashlib,warnings,gzip
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

AS_OF=pd.Timestamp('2026-11-26')
# Ten predictors = the subset of the Part 2 model that can be rebuilt from public data.
# log_volume is included because it was the most important predictor in the Part 2 backtest.
FEATURES=['ret_1m','past_ret_3m','past_ret_6m','past_ret_12m','mom_12_2','vol_12m','log_volume','sec_annual_roa','sec_liabilities_assets','sec_current_ratio']
# Part 2 (WRDS) counterpart of each public feature; Section 6.2 re-runs the historical backtest with exactly these.
WRDS_EQUIVALENT={'ret_1m':'ret_1m','past_ret_3m':'past_ret_3m','past_ret_6m':'past_ret_6m','past_ret_12m':'past_ret_12m',
                 'mom_12_2':'mom_12_2','vol_12m':'vol_12m','log_volume':'log_volume',
                 'sec_annual_roa':'roa','sec_liabilities_assets':'debt_at','sec_current_ratio':'curr_ratio'}
RATIO_FEATURES=FEATURES[-3:]
MODEL_SETTINGS=dict(n_estimators=300,min_samples_leaf=50,max_features=0.33,n_jobs=-1,random_state=823)


def read_cached_json(path):
    path=Path(path)
    if path.exists():return json.loads(path.read_text())
    with gzip.open(str(path)+'.gz','rt') as handle:return json.load(handle)


def read_prices(path):
    d=read_cached_json(path)['chart']['result'][0]
    q=d['indicators']['quote'][0]
    idx=pd.to_datetime(d['timestamp'],unit='s',utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    adj=d['indicators'].get('adjclose',[{}])[0].get('adjclose')
    if adj is None: raise ValueError('Adjusted close missing: '+str(path))
    a=pd.DataFrame({'date':idx,'adj_close':adj,'close':q['close'],'volume':q['volume']})
    return a[a.date.lt(AS_OF)].drop_duplicates('date').set_index('date').sort_index()


def sec_records(path):
    facts=read_cached_json(path).get('facts',{}).get('us-gaap',{})
    out={}
    for tag in ['Assets','Liabilities','StockholdersEquity','StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest','AssetsCurrent','LiabilitiesCurrent','NetIncomeLoss','ProfitLoss']:
        rows=facts.get(tag,{}).get('units',{}).get('USD',[])
        d=pd.DataFrame(rows)
        if d.empty:out[tag]=d;continue
        for c in ['start','end','filed']:
            if c in d:d[c]=pd.to_datetime(d[c],errors='coerce')
        d=d[d.form.isin(['10-K','10-K/A','10-Q','10-Q/A']) & d.end.notna() & d.filed.notna()].copy()
        out[tag]=d
    return out


def available(facts,tag,t,annual=False):
    d=facts[tag]
    if d.empty:return d
    d=d[d.filed.lt(t)&d.end.le(t)].copy()
    if annual:
        if 'start' not in d:return d.iloc[:0]
        days=(d.end-d.start).dt.days
        d=d[days.between(330,380)&d.form.isin(['10-K','10-K/A'])]
    return d.sort_values(['end','filed','accn']).drop_duplicates('end',keep='last')


def sec_features(facts,t,ticker):
    audit=[];values={k:np.nan for k in RATIO_FEATURES}
    def ratio(name,num,den,max_age):
        if num.empty or den.empty:return
        x=num.merge(den,on='end',suffixes=('_num','_den')).sort_values('end')
        x=x[(t-x.end).dt.days.le(max_age)&x.val_den.gt(0)]
        if x.empty:return
        r=x.iloc[-1];value=float(r.val_num/r.val_den)
        if not np.isfinite(value):return
        values[name]=value
        audit.append(dict(TICKER=ticker,formation_date=t,feature=name,value=value,period_end=r.end,numerator_tag=r.tag_num,denominator_tag=r.tag_den,numerator_value=r.val_num,denominator_value=r.val_den,numerator_filed=r.filed_num,denominator_filed=r.filed_den,numerator_accession=r.accn_num,denominator_accession=r.accn_den))
    def get(tag,annual=False):
        d=available(facts,tag,t,annual).copy()
        if not d.empty:d['tag']=tag
        return d
    assets=get('Assets');liabs=get('Liabilities')
    # Explicit algebraic fallback, using filings available before the signal.
    if liabs.empty:
        eq=get('StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest')
        if eq.empty:eq=get('StockholdersEquity')
        if not assets.empty and not eq.empty:
            z=assets.merge(eq,on='end',suffixes=('_a','_e'))
            liabs=pd.DataFrame({'end':z.end,'val':z.val_a-z.val_e,'filed':z[['filed_a','filed_e']].max(axis=1),'accn':z.accn_a+';'+z.accn_e,'tag':'Assets minus equity'})
    ratio('sec_liabilities_assets',liabs,assets,200)
    ratio('sec_current_ratio',get('AssetsCurrent'),get('LiabilitiesCurrent'),200)
    ni=get('NetIncomeLoss',True)
    if ni.empty:ni=get('ProfitLoss',True)
    ratio('sec_annual_roa',ni,assets,550)
    return values,audit


# ---------------- point-in-time market capitalisation (benchmark only, never a model feature) ----------------
def split_events(price_path):
    """Yahoo split events as a Series (date -> split factor), or None if the cached response holds no events block."""
    res=read_cached_json(price_path)['chart']['result'][0]
    if 'events' not in res:return None
    sp=res['events'].get('splits',{})
    if not sp:return pd.Series(dtype=float)
    return pd.Series({pd.to_datetime(v['date'],unit='s').normalize():v['numerator']/v['denominator'] for v in sp.values()}).sort_index()


def size_records(sec_path):
    """Shares outstanding (dei cover page, else balance sheet) and dei public float, each with filing dates."""
    facts=read_cached_json(sec_path).get('facts',{})
    def frame(ns,tag,unit):
        d=pd.DataFrame(facts.get(ns,{}).get(tag,{}).get('units',{}).get(unit,[]))
        if d.empty:return d
        d['end']=pd.to_datetime(d['end'],errors='coerce');d['filed']=pd.to_datetime(d['filed'],errors='coerce')
        d=d[d.form.isin(['10-K','10-K/A','10-Q','10-Q/A'])&d.end.notna()&d.filed.notna()]
        # dual-class issuers report one cover-page row per share class: add the classes up
        return d.groupby(['accn','end','filed'],as_index=False)['val'].sum()
    shares=frame('dei','EntityCommonStockSharesOutstanding','shares')
    if shares.empty:shares=frame('us-gaap','CommonStockSharesOutstanding','shares')
    floats=frame('dei','EntityPublicFloat','USD')
    return shares,floats


def market_cap_at(t,pr,shares,floats,splits):
    """Market cap in USD at formation date t, using only filings with filed < t.
    Method A (exact): shares x split-adjusted close. Yahoo closes are restated for every later split, so the
      share count dated d is put on the same basis by multiplying by all split factors after d.
    Method B (fallback when split history is not in the cache): last 10-K public float, rolled forward with the
      price change since the float date. Price ratios are split-safe."""
    close=pd.to_numeric(pr['close'],errors='coerce')
    c_t=close.get(t,np.nan)
    if pd.isna(c_t):return np.nan,'no_price'
    if splits is not None and not shares.empty:
        s=shares[shares.filed.lt(t)&(t-shares.end).dt.days.le(200)]
        if not s.empty:
            r=s.sort_values(['end','filed']).iloc[-1]
            factor=float(splits[splits.index>r.end].prod()) if len(splits) else 1.0
            return float(r.val*factor*c_t),'shares_x_price'
    if not floats.empty:
        f=floats[floats.filed.lt(t)&(t-floats.end).dt.days.le(550)]
        if not f.empty:
            r=f.sort_values(['end','filed']).iloc[-1]
            p0=close[:r.end].dropna()
            if len(p0):return float(r.val*c_t/p0.iloc[-1]),'public_float_rolled'
    return np.nan,'missing'


class PublicPreprocessor:
    def fit(self,tr):
        corr=tr[FEATURES].corr().abs();self.keep=[]
        for c in FEATURES:
            if tr[c].notna().any() and all(pd.isna(corr.loc[c,k]) or corr.loc[c,k]<=.95 for k in self.keep):self.keep.append(c)
        self.medians=tr[self.keep].median();self.groups=sorted(tr.gics_ind_group.unique())
        self.bounds=tr.target.quantile([.01,.99]).to_numpy()
        return self
    def transform(self,d):
        a=d[self.keep].fillna(self.medians).copy()
        for g in self.groups:a['industry_'+str(g)]=(d.gics_ind_group==g).astype(float)
        return a


def strict_mean(s):return float(s.mean()) if s.notna().all() else np.nan

def performance(s):
    s=pd.Series(s)
    if s.empty or s.isna().any():return {'periods':len(s),'cumulative_return':None,'CAGR':None,'max_quarter_end_drawdown':None}
    nav=(1+s).cumprod();dd=nav/np.maximum.accumulate(np.r_[1,nav])[1:]-1
    return dict(periods=len(s),cumulative_return=float(nav.iloc[-1]-1),CAGR=float(nav.iloc[-1]**(4/len(s))-1),max_quarter_end_drawdown=float(dd.min()),ann_volatility=float(s.std()*2))


def run_extension(root=Path('aim_extension')):
    root=Path(root);out=root/'results';out.mkdir(exist_ok=True)
    manifest=pd.read_csv(root/'download_manifest.csv',dtype={'cik':str,'PERMNO':str})
    cohort=pd.read_csv(root/'cohort_dec2022.csv')
    cohort=cohort.merge(manifest[['TICKER','price_status','sec_status','cik','price_name','sec_name','currency']],on='TICKER',validate='one_to_one')
    cohort['instrument_type']=cohort.apply(lambda r:read_cached_json(root/'raw_prices'/f'{r.TICKER}.json')['chart']['result'][0]['meta'].get('instrumentType','unknown') if r.price_status=='ok' else 'unavailable',axis=1)
    # Vendor instrumentType can incorrectly say EQUITY for a reused ETF symbol.
    fund_name=cohort.price_name.fillna('').str.contains(r'\bETF\b|\bETN\b',case=False,regex=True)
    identity_ok=cohort.instrument_type.eq('EQUITY')&~fund_name&~cohort.TICKER.isin(['ANSS'])
    cohort['identity_status']=np.where(identity_ok,'equity_name_reviewed_against_source_cohort','excluded_identity_conflict_or_unavailable')
    cohort['research_available']=(cohort.price_status.eq('ok')&cohort.sec_status.eq('ok')&cohort.currency.eq('USD')&identity_ok)
    cohort.to_csv(out/'cohort_coverage.csv',index=False)
    selected=cohort[cohort.research_available].copy()
    benchmark=read_prices(root/'raw_prices/INDEX_SP500TR.json')
    calendar=read_prices(root/'raw_prices/SPY.json')
    benchmark=benchmark[benchmark.adj_close.notna()]
    calendar=calendar[calendar.adj_close.notna()]
    # Dates come from the equity trading calendar, never forward-fill absent stock prices.
    month_ends=calendar.groupby(calendar.index.to_period('M')).apply(lambda d:d.index.max())
    month_ends=month_ends[month_ends.index<AS_OF.to_period('M')]
    quarter_dates=[d for m,d in month_ends.items() if m.month in [3,6,9,12]]
    qdates=[d for d in quarter_dates if d>=pd.Timestamp('2020-01-01')]
    price_map={};rows=[];audit=[]
    def price_at(pr,date):
        return float(pr.loc[date,'adj_close']) if date in pr.index and pd.notna(pr.loc[date,'adj_close']) else np.nan
    for _,stock in selected.iterrows():
        sym=stock.TICKER;pr=read_prices(root/'raw_prices'/f'{sym}.json');price_map[sym]=pr
        assert (pr.adj_close.dropna()>0).all()
        close=pd.Series([price_at(pr,d) for d in month_ends],index=month_ends.index)
        ret=close.pct_change(fill_method=None)
        market=pd.DataFrame({'ret_1m':ret})
        for h in [3,6,12]:market[f'past_ret_{h}m']=close/close.shift(h)-1
        market['mom_12_2']=close.shift(1)/close.shift(12)-1
        market['vol_12m']=ret.rolling(12,min_periods=12).std()*np.sqrt(12)
        # Same definition as Part 2: log(1 + shares traded in month t). Ranked within date, so units do not matter.
        monthly_volume=pd.to_numeric(pr['volume'],errors='coerce').groupby(pr.index.to_period('M')).sum(min_count=1)
        market['log_volume']=np.log1p(monthly_volume.reindex(month_ends.index))
        sec_path=root/'raw_sec'/(str(stock.cik).zfill(10)+'.json')
        facts=sec_records(sec_path)
        shares,floats=size_records(sec_path);splits=split_events(root/'raw_prices'/f'{sym}.json')
        for t in qdates:
            month=t.to_period('M');end_month=month+3
            vals,au=sec_features(facts,t,sym);audit.extend(au)
            r={**stock.to_dict(),'formation_date':t,'holding_quarter':str((month+3).asfreq('Q')),**market.loc[month].to_dict(),**vals}
            end=month_ends.get(end_month,pd.NaT);r['label_end_date']=end
            r['target']=price_at(pr,end)/price_at(pr,t)-1 if pd.notna(end) else np.nan
            next_dates=calendar.index[calendar.index>t];entry=next_dates[0] if len(next_dates) else pd.NaT
            r['delayed_entry_date']=entry
            r['delayed_return']=price_at(pr,end)/price_at(pr,entry)-1 if pd.notna(end) and pd.notna(entry) else np.nan
            r['mcap_usd'],r['mcap_method']=market_cap_at(t,pr,shares,floats,splits)
            r['eligible']=pd.notna(r['ret_1m']) and pd.notna(r['vol_12m']) and any(pd.notna(vals[k]) for k in RATIO_FEATURES)
            rows.append(r)
    panel=pd.DataFrame(rows).sort_values(['formation_date','PERMNO']).reset_index(drop=True)
    panel.to_csv(out/'public_quarterly_panel.csv',index=False)
    provenance=pd.DataFrame(audit)
    assert (pd.to_datetime(provenance.numerator_filed)<pd.to_datetime(provenance.formation_date)).all()
    assert (pd.to_datetime(provenance.denominator_filed)<pd.to_datetime(provenance.formation_date)).all()
    provenance.to_csv(out/'sec_feature_provenance.csv',index=False)
    eligible=panel[panel.eligible].copy()
    eligible[FEATURES]=eligible.groupby('formation_date')[FEATURES].rank(pct=True)-.5
    preds=[];windows=[];importance=[];permutations=[]
    rng=np.random.default_rng(823)
    forecast_dates=[d for d in qdates if d>=pd.Timestamp('2023-12-01')]
    for t in forecast_dates:
        ix=qdates.index(t);train_dates=qdates[ix-12:ix]
        if len(train_dates)!=12:raise ValueError('Need exactly 12 training quarters')
        tr=eligible[eligible.formation_date.isin(train_dates)&eligible.target.notna()&eligible.label_end_date.le(t)]
        te=eligible[eligible.formation_date.eq(t)]
        assert len(te)>=60
        assert (tr.label_end_date<=t).all()
        pp=PublicPreprocessor().fit(tr);X=pp.transform(tr);Xt=pp.transform(te)
        model=RandomForestRegressor(**MODEL_SETTINGS).fit(X,np.clip(tr.target,*pp.bounds))
        prediction=te[['PERMNO','TICKER','COMNAM','sector_name','gics_ind_group','formation_date','label_end_date','delayed_entry_date','holding_quarter']].copy()
        prediction['pred_ret_3m']=model.predict(Xt)
        # Predictions are frozen before outcomes are attached below.
        prediction=prediction.sort_values(['pred_ret_3m','PERMNO'],ascending=[False,True]);prediction['pred_rank']=range(1,len(prediction)+1)
        prediction['basket']=np.where(prediction.pred_rank<=30,'Top',np.where(prediction.pred_rank>len(prediction)-30,'Bottom','Middle'))
        prediction['initial_weight']=np.where(prediction.basket.eq('Middle'),np.nan,1/30)
        prediction['model']='Public RF supplement'
        preds.append(prediction)
        windows.append(dict(formation_date=t,train_start=train_dates[0],train_end=train_dates[-1],latest_label_end=tr.label_end_date.max(),n_train=len(tr),n_scored=len(te),kept_features=';'.join(pp.keep)))
        for f,v in zip(X.columns,model.feature_importances_):importance.append(dict(formation_date=t,feature=f,mdi=v))
        observed=te.target.notna()
        if observed.sum()>30:
            test_x=Xt.loc[observed];test_y=te.loc[observed,'target']
            base=stats.spearmanr(model.predict(test_x),test_y).statistic
            for feature in pp.keep:
                drops=[]
                for _ in range(3):
                    shuffled=test_x.copy();shuffled[feature]=rng.permutation(shuffled[feature].to_numpy())
                    drops.append(base-stats.spearmanr(model.predict(shuffled),test_y).statistic)
                permutations.append(dict(formation_date=t,feature=feature,permutation_ic_drop=float(np.mean(drops))))
    locked=pd.concat(preds,ignore_index=True)
    locked.to_csv(out/'locked_predictions.csv',index=False)
    ev=locked.merge(panel[['formation_date','PERMNO','target','delayed_return','mcap_usd','mcap_method']],on=['formation_date','PERMNO'],validate='one_to_one')
    ev.to_csv(out/'all_predictions_and_outcomes.csv',index=False)
    holds=ev[ev.basket.ne('Middle')];holds.to_csv(out/'holdings_by_quarter.csv',index=False)
    pd.DataFrame(windows).to_csv(out/'window_schedule.csv',index=False)
    pd.DataFrame(importance).to_csv(out/'feature_importance.csv',index=False)
    pd.DataFrame(permutations).to_csv(out/'feature_permutation_by_quarter.csv',index=False)
    qs=[];largest_holds=[]
    for t,g in ev.groupby('formation_date',sort=True):
        top=g[g.basket.eq('Top')];bot=g[g.basket.eq('Bottom')]
        assert len(top)==len(bot)==30 and not set(top.PERMNO)&set(bot.PERMNO)
        end=g.label_end_date.iloc[0];entry=g.delayed_entry_date.iloc[0]
        realised=pd.notna(end) and end<AS_OF
        valid=g.dropna(subset=['target'])
        ic=float(stats.spearmanr(valid.pred_ret_3m,valid.target).statistic) if len(valid)>30 else np.nan
        act=g.sort_values(['target','PERMNO'],ascending=[False,True]) if g.target.notna().all() else None
        index_ret=price_at(benchmark,end)/price_at(benchmark,t)-1 if realised else np.nan
        delayed_index=price_at(benchmark,end)/price_at(benchmark,entry)-1 if realised else np.nan
        r=dict(formation_date=t,holding_quarter=g.holding_quarter.iloc[0],label_end_date=end,delayed_entry_date=entry,n_universe=len(g),n_missing_outcomes=int(g.target.isna().sum()),outcome_complete=realised and g.target.notna().all(),top_pred=top.pred_ret_3m.mean(),bottom_pred=bot.pred_ret_3m.mean(),top_actual=strict_mean(top.target),bottom_actual=strict_mean(bot.target),ew_actual=strict_mean(g.target),index_total_return=index_ret,top_delayed=strict_mean(top.delayed_return),index_delayed=delayed_index,rank_ic=ic,mae=float((valid.pred_ret_3m-valid.target).abs().mean()) if len(valid) else np.nan,top_overlap=len(set(top.PERMNO)&set(act.head(30).PERMNO)) if act is not None else np.nan,bottom_overlap=len(set(bot.PERMNO)&set(act.tail(30).PERMNO)) if act is not None else np.nan,random_expected=900/len(g))
        r['top_minus_index']=r['top_actual']-index_ret;r['top_minus_ew']=r['top_actual']-r['ew_actual'];r['top_minus_bottom']=r['top_actual']-r['bottom_actual'];r['delayed_excess']=r['top_delayed']-delayed_index
        sector_returns=g.groupby('sector_name').target.agg(strict_mean)
        top_weights=top.groupby('sector_name').size()/30
        matched=sector_returns.reindex(top_weights.index)
        r['sector_matched_ew']=float((matched*top_weights).sum()) if matched.notna().all() else np.nan
        r['top_minus_sector_matched']=r['top_actual']-r['sector_matched_ew']
        # Passive size benchmarks on the same eligible stocks: 30 largest by market cap (equal weight) and cap-weighted cohort
        sized=g.dropna(subset=['mcap_usd'])
        largest=sized.sort_values(['mcap_usd','PERMNO'],ascending=[False,True]).head(30)
        largest_holds.append(largest.assign(basket='Largest30',initial_weight=1/30))
        r['n_with_mcap']=len(sized);r['mcap_share_float_method']=float(sized.mcap_method.eq('public_float_rolled').mean()) if len(sized) else np.nan
        r['largest30_actual']=strict_mean(largest.target) if len(largest)==30 else np.nan
        r['capw_actual']=float((sized.mcap_usd*sized.target).sum()/sized.mcap_usd.sum()) if len(sized) and sized.target.notna().all() else np.nan
        r['top_minus_largest30']=r['top_actual']-r['largest30_actual']
        qs.append(r)
    q=pd.DataFrame(qs);q.to_csv(out/'quarterly_results.csv',index=False)
    pd.concat(largest_holds,ignore_index=True).to_csv(out/'largest30_holdings.csv',index=False)
    step4=holds[holds.holding_quarter.eq('2024Q1')].copy();step4.to_csv(out/'step4_holdings.csv',index=False)
    realised=q[q.label_end_date.notna()].copy()
    summaries=[]
    for label,sub in [('2024',realised[realised.holding_quarter.str.startswith('2024')]),('2025',realised[realised.holding_quarter.str.startswith('2025')]),('2026 completed quarters',realised[realised.holding_quarter.str.startswith('2026')]),('2025–2026 completed quarters',realised[realised.holding_quarter.str.startswith(('2025','2026'))]),('2024–2026 completed quarters',realised)]:
        for col in ['top_actual','bottom_actual','ew_actual','largest30_actual','capw_actual','index_total_return','top_delayed','index_delayed']:
            summaries.append(dict(period=label,strategy=col,**performance(sub[col])))
    summary=pd.DataFrame(summaries);summary.to_csv(out/'performance_summary.csv',index=False)
    # Simple full-liquidation/re-entry cost scenario for the delayed-entry strategy.
    cost=[]
    for bps in [0,10,25,50]:
        r=realised.top_delayed-2*bps/10000
        cost.append(dict(one_way_bps=bps,assumed_round_trip_traded_weight=2,**performance(r)))
    pd.DataFrame(cost).to_csv(out/'delayed_round_trip_cost_sensitivity.csv',index=False)
    # Close-to-close portfolios retain positions between quarterly rebalances.
    def turnover(d):
        previous=None;answer={}
        for date,g in d.groupby('formation_date',sort=True):
            current=pd.Series(1/len(g),index=g.PERMNO.to_numpy())
            if previous is None:answer[date]=1.0
            else:
                old_w,old_r=previous
                drifted=old_w*(1+old_r);drifted/=drifted.sum()
                all_ids=current.index.union(drifted.index)
                answer[date]=float((current.reindex(all_ids,fill_value=0)-drifted.reindex(all_ids,fill_value=0)).abs().sum())
            previous=(current,pd.Series(g.target.to_numpy(),index=g.PERMNO.to_numpy()))
        return answer
    realised_ev=ev[ev.label_end_date.notna()]
    trade_top=turnover(realised_ev[realised_ev.basket.eq('Top')]);trade_ew=turnover(realised_ev)
    traded=pd.DataFrame({'formation_date':realised.formation_date,'top_traded_weight':realised.formation_date.map(trade_top),'ew_traded_weight':realised.formation_date.map(trade_ew)})
    traded.to_csv(out/'turnover.csv',index=False)
    cost_rows=[]
    for bps in [0,10,25,50]:
        top_net=realised.top_actual-bps/1e4*traded.top_traded_weight
        ew_net=realised.ew_actual-bps/1e4*traded.ew_traded_weight
        cost_rows.append(dict(one_way_bps=bps,top_CAGR=performance(top_net)['CAGR'],ew_CAGR=performance(ew_net)['CAGR'],mean_quarterly_excess=float((top_net-ew_net).mean())))
    pd.DataFrame(cost_rows).to_csv(out/'close_to_close_cost_sensitivity.csv',index=False)
    diagnostics=[]
    for name,sub in [('2024',realised[realised.holding_quarter.str.startswith('2024')]),('2025–2026 completed quarters',realised[realised.holding_quarter.str.startswith(('2025','2026'))]),('All completed quarters',realised)]:
        for metric in ['rank_ic','top_minus_index','top_minus_ew','top_minus_largest30','top_minus_bottom','top_minus_sector_matched']:
            x=sub[metric].dropna();mean=x.mean();sd=x.std();n=len(x)
            diagnostics.append(dict(period=name,metric=metric,quarters=n,mean=mean,ordinary_t=mean/(sd/np.sqrt(n)) if n>1 and sd>0 else np.nan,share_positive=float((x>0).mean())))
    pd.DataFrame(diagnostics).to_csv(out/'diagnostics.csv',index=False)
    sectors=holds.groupby(['holding_quarter','basket','sector_name']).agg(stocks=('PERMNO','size'),mean_return=('target',strict_mean),forecast=('pred_ret_3m','mean')).reset_index()
    sectors['initial_weight']=sectors.stocks/30;sectors['contribution']=sectors.initial_weight*sectors.mean_return
    sectors.to_csv(out/'sector_contributions.csv',index=False)
    drift=panel[panel.eligible].groupby(panel.formation_date.dt.year)[FEATURES].median();drift.to_csv(out/'feature_medians_by_year.csv')
    missing=panel.groupby(panel.formation_date.dt.year)[FEATURES].agg(lambda x:x.isna().mean());missing.to_csv(out/'feature_missingness_by_year.csv')
    if realised[['top_actual','ew_actual','index_total_return']].notna().all().all():
        fig,ax=plt.subplots(figsize=(9,4))
        for col,label in [('top_actual','Public RF Top 30'),('largest30_actual','Largest 30 by market cap (EW)'),('ew_actual','Eligible cohort EW'),('index_total_return','S&P 500 Total Return')]:
            if realised[col].isna().any():continue
            ax.plot(pd.to_datetime(realised.label_end_date),(1+realised[col]).cumprod(),label=label)
        ax.set_title('Separate public-data experiment: gross close-to-close NAV');ax.set_ylabel('Growth of 1');ax.legend();fig.tight_layout();fig.savefig(out/'public_nav.png',dpi=150);plt.close(fig)
    payload={'as_of':str(AS_OF.date()),'original_model_status':'Pending matching WRDS/CRSP extension; not substituted by this experiment','experiment':'Public RF supplement; availability-selected December 2022 cohort','original_cohort_stocks':len(cohort),'public_available_stocks':len(selected),'excluded_tickers':cohort.loc[~cohort.research_available,'TICKER'].tolist(),'features':FEATURES,'model_settings':MODEL_SETTINGS,'forecast_windows':len(q),'completed_calendar_windows':len(realised),'complete_universe_windows':int(realised.outcome_complete.sum()),'step4':q[q.holding_quarter.eq('2024Q1')].astype(object).where(pd.notna(q[q.holding_quarter.eq('2024Q1')]),None).to_dict('records'),'limitations':['Current ticker/CIK map and successful public downloads select the cohort ex post; survivorship and identity risk remain.','Static 2022 industry labels; no later IPOs or full point-in-time sector universe.','SEC annual ROA, liabilities/assets, and current ratio differ from the WRDS feature definitions.','Yahoo adjusted-price returns are not independently reconciled to CRSP or delisting settlements.','Historical fitted rules are applied retrospectively; this is not a preregistered live test.','Close-to-close results are a research convention; next-session-close sensitivity is reported separately.','2026Q4 predictions have no complete outcome and are excluded from realised performance.']}
    (out/'run_summary.json').write_text(json.dumps(payload,indent=2,default=str))
    print(json.dumps({k:v for k,v in payload.items() if k not in ['step4','limitations']},indent=2))
    print(q[['holding_quarter','n_universe','n_missing_outcomes','n_with_mcap','top_actual','largest30_actual','index_total_return','top_minus_index','top_minus_largest30','rank_ic']].to_string(index=False))
    print('Market-cap method used:',panel.loc[panel.eligible,'mcap_method'].value_counts().to_dict())
    return payload,q,summary

if __name__=='__main__':run_extension()
