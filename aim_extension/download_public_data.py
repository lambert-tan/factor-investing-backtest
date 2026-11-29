"""Download a reproducible public-data research snapshot; no credentials required."""
from pathlib import Path
import csv,json,time,urllib.request,urllib.parse,hashlib,datetime,gzip
ROOT=Path(__file__).resolve().parent
AS_OF='2026-11-26'
START='2018-01-01'
USER_AGENT='AIM academic research contact aim-research@example.com'
def fetch(url,path):
    if path.exists():
        return json.loads(path.read_text()),'cached'
    if Path(str(path)+'.gz').exists():
        with gzip.open(str(path)+'.gz','rt') as handle:return json.load(handle),'cached'
    last=None
    for attempt in range(3):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':USER_AGENT,'Accept-Encoding':'identity'})
            with urllib.request.urlopen(req,timeout=35) as r: raw=r.read()
            data=json.loads(raw)
            path.write_bytes(raw)
            return data,'downloaded'
        except Exception as e:
            last=e
            if attempt<2:time.sleep(1+attempt)
    raise RuntimeError(str(last))
def stamp(s):return int(datetime.datetime.fromisoformat(s).replace(tzinfo=datetime.timezone.utc).timestamp())
def main():
    cohort=list(csv.DictReader((ROOT/'cohort_dec2022.csv').open()))
    tickers,_=fetch('https://www.sec.gov/files/company_tickers.json',ROOT/'sec_company_tickers.json')
    lookup={v['ticker']:v for v in tickers.values()}
    manifest=[]
    for i,row in enumerate(cohort+[{'TICKER':'^SP500TR','PERMNO':'benchmark'},{'TICKER':'SPY','PERMNO':'execution_calendar'}]):
        sym=row['TICKER'];rec={**row,'as_of':AS_OF,'downloaded_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        url='https://query1.finance.yahoo.com/v8/finance/chart/'+urllib.parse.quote(sym,safe='')+'?'+urllib.parse.urlencode({'period1':stamp(START),'period2':stamp(AS_OF),'interval':'1d','events':'div,splits','includeAdjustedClose':'true'})
        rec['price_url']=url;file=ROOT/'raw_prices'/(sym.replace('^','INDEX_')+'.json')
        try:
            data,status=fetch(url,file);d=data['chart']['result'][0]
            assert d['meta']['symbol'].upper()==sym.upper()
            rec.update(price_status='ok',price_symbol=d['meta']['symbol'],price_name=d['meta'].get('longName',d['meta'].get('shortName','')),currency=d['meta'].get('currency'),price_observations=len(d['timestamp']),price_sha256=hashlib.sha256(file.read_bytes() if file.exists() else gzip.decompress(Path(str(file)+'.gz').read_bytes())).hexdigest())
        except Exception as e:rec.update(price_status='failed',price_error=str(e))
        if sym in lookup:
            sec=lookup[sym];cik=str(sec['cik_str']).zfill(10);rec.update(cik=cik,sec_name=sec['title'])
            url='https://data.sec.gov/api/xbrl/companyfacts/CIK'+cik+'.json';rec['sec_url']=url;file=ROOT/'raw_sec'/(cik+'.json')
            try:
                data,status=fetch(url,file);assert str(data['cik']).zfill(10)==cik
                rec.update(sec_status='ok',sec_sha256=hashlib.sha256(file.read_bytes() if file.exists() else gzip.decompress(Path(str(file)+'.gz').read_bytes())).hexdigest())
            except Exception as e:rec.update(sec_status='failed',sec_error=str(e))
            time.sleep(.15)
        else:rec['sec_status']='no_current_ticker_mapping'
        manifest.append(rec)
        (ROOT/'download_manifest.json').write_text(json.dumps(manifest,indent=2))
        if (i+1)%10==0 or i+1==len(cohort)+2:print(f'{i+1}/{len(cohort)+2} processed; prices {sum(x["price_status"]=="ok" for x in manifest)}; SEC {sum(x["sec_status"]=="ok" for x in manifest)}',flush=True)
    keys=list(dict.fromkeys(k for r in manifest for k in r))
    with (ROOT/'download_manifest.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(manifest)
if __name__=='__main__':main()
