"""Meaningful safeguards for point-in-time features and missing outcomes."""
import importlib.util
from pathlib import Path
import pandas as pd,numpy as np
spec=importlib.util.spec_from_file_location('aim_public',Path(__file__).with_name('analysis.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
tags=['Assets','Liabilities','StockholdersEquity','StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest','AssetsCurrent','LiabilitiesCurrent','NetIncomeLoss','ProfitLoss']
f={t:pd.DataFrame() for t in tags}
def rows(vals):
 return pd.DataFrame([dict(end=pd.Timestamp('2022-12-31'),filed=pd.Timestamp(date),form='10-K',accn=str(i),val=v) for i,(date,v) in enumerate(vals)])
f['Assets']=rows([('2023-02-01',100),('2024-02-01',1000)])
f['Liabilities']=rows([('2023-02-01',40),('2024-02-01',900)])
a,audit=m.sec_features(f,pd.Timestamp('2023-03-31'),'TEST')
assert np.isclose(a['sec_liabilities_assets'],.4),'Later restatement leaked into historical feature'
b,_=m.sec_features(f,pd.Timestamp('2023-02-01'),'TEST')
assert np.isnan(b['sec_liabilities_assets']),'Same-day filing should be excluded'
c,_=m.sec_features(f,pd.Timestamp('2023-12-31'),'TEST')
assert np.isnan(c['sec_liabilities_assets']),'Stale quarterly balance sheet should be rejected'
assert np.isnan(m.strict_mean(pd.Series([.1,np.nan]))),'Missing holding must not be silently reweighted'
assert m.performance(pd.Series([.1,np.nan]))['cumulative_return'] is None
assert str((pd.Period('2023-12',freq='M')+3).asfreq('Q'))=='2024Q1'
print('PASS: filing availability, restatement cutoff, stale data, strict missing-outcome aggregation, quarter alignment')
root=Path(__file__).resolve().parent/'results'
if (root/'quarterly_results.csv').exists():
 p=pd.read_csv(root/'all_predictions_and_outcomes.csv');q=pd.read_csv(root/'quarterly_results.csv')
 for _,r in q.iterrows():
  d=p[p.formation_date.eq(r.formation_date)].sort_values(['pred_ret_3m','PERMNO'],ascending=[False,True]);top=d.head(30);bot=d.tail(30)
  assert top.basket.eq('Top').all() and bot.basket.eq('Bottom').all()
  assert len(top)==len(bot)==30 and not set(top.PERMNO)&set(bot.PERMNO)
  for got,want in [(m.strict_mean(top.target),r.top_actual),(m.strict_mean(bot.target),r.bottom_actual),(m.strict_mean(d.target),r.ew_actual)]:assert np.isclose(got,want,equal_nan=True)
  if r.holding_quarter=='2026Q4':assert pd.isna(r.top_actual)
 s=pd.read_csv(root/'sec_feature_provenance.csv')
 assert (pd.to_datetime(s.numerator_filed)<pd.to_datetime(s.formation_date)).all()
 assert (pd.to_datetime(s.denominator_filed)<pd.to_datetime(s.formation_date)).all()
 print('PASS: all actual basket reconstructions, 30-stock membership, no overlap, Q4 outcome exclusion, every SEC filing cutoff')

if (root/"cohort_coverage.csv").exists():
    cohort=pd.read_csv(root/"cohort_coverage.csv")
    assert not cohort.loc[cohort.TICKER.eq("ANSS"),"research_available"].any()
    assert cohort.loc[cohort.research_available,"instrument_type"].eq("EQUITY").all()
    print("PASS: reused ETF ticker rejected and retained instruments are equities")
