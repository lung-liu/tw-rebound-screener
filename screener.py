import os, json, time
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests
import yfinance as yf

OUT="output"
os.makedirs(OUT, exist_ok=True)
TWSE="https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
TPEX="https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"
MIN_TURNOVER=30_000_000
POOL_PATH="data/stock_pool.csv"
BATCH=25
TOP_N=178  # 輸出股池內全部合格標的，不截斷
S=requests.Session()
S.headers.update({"User-Agent":"Mozilla/5.0"})


def official_universe():
    # Strict whitelist: scan only the user's saved 178 common-stock codes.
    pool=pd.read_csv(POOL_PATH,dtype={"code":str})
    pool["code"]=pool["code"].str.strip().str.zfill(4)
    pool["name"]=pool["name"].astype(str).str.strip()
    if len(pool)!=178 or pool["code"].nunique()!=178:
        raise ValueError(f"股池必須為178檔且代碼唯一；目前 {len(pool)} rows / {pool['code'].nunique()} unique")
    rows=[]; errors=[]
    for market,url,code_key,name_key in [
        ("twse",TWSE,"Code","Name"),
        ("tpex",TPEX,"SecuritiesCompanyCode","CompanyName")
    ]:
        try:
            r=S.get(url,timeout=35); r.raise_for_status()
            data=r.json()
            if not isinstance(data,list): raise ValueError("response is not a JSON list")
            for x in data:
                code=str(x.get(code_key,"")).strip().zfill(4)
                if code not in set(pool["code"]): continue
                name=str(x.get(name_key,"")).strip()
                if code.isdigit() and name:
                    rows.append({"code":code,"name":name,"market":market,
                                 "symbol":code+(".TW" if market=="twse" else ".TWO")})
        except Exception as e: errors.append(f"{market}: {e}")
    df=pd.DataFrame(rows).drop_duplicates("code")
    if df.empty: raise RuntimeError("TWSE/TPEx official feeds both failed: "+"; ".join(errors))
    # Retain every pool item for coverage diagnostics; unmatched entries are not silently replaced.
    matched=set(df["code"])
    missing=pool[~pool["code"].isin(matched)].copy()
    if not missing.empty:
        missing["market"]="unknown"
        missing["symbol"]=missing["code"]+".TW"
        df=pd.concat([df,missing[["code","name","market","symbol"]]],ignore_index=True)
    df=df.drop_duplicates("code")
    print(f"178檔股池載入；官方上市/上櫃報價對應 {len(matched)} 檔；未對應 {len(missing)} 檔")
    for e in errors: print("來源警告:",e)
    return df


def frame_for(data,symbol):
    if data is None or data.empty: return pd.DataFrame()
    if isinstance(data.columns,pd.MultiIndex):
        if symbol in data.columns.get_level_values(0): d=data[symbol].copy()
        elif symbol in data.columns.get_level_values(-1): d=data.xs(symbol,axis=1,level=-1).copy()
        else: return pd.DataFrame()
    else: d=data.copy()
    cols=["Open","High","Low","Close","Volume"]
    if not all(c in d.columns for c in cols): return pd.DataFrame()
    for c in cols: d[c]=pd.to_numeric(d[c],errors="coerce")
    return d.dropna(subset=["Close"]).sort_index()


def evaluate(raw):
    d=frame_for(raw,"")
    if d.empty: return None,"行情欄位不足"
    if len(d)<60: return None,"歷史資料不足"
    c,v=d.Close,d.Volume
    d["MA5"]=c.rolling(5).mean(); d["MA10"]=c.rolling(10).mean(); d["MA20"]=c.rolling(20).mean()
    delta=c.diff(); gain=delta.clip(lower=0).rolling(6).mean(); loss=(-delta.clip(upper=0)).rolling(6).mean()
    d["RSI6"]=100-100/(1+gain/loss.replace(0,np.nan))
    d["BIAS20"]=(c/d.MA20-1)*100
    d["VOL_RATIO"]=v/v.rolling(5).mean()
    d["RET3"]=c.pct_change(3)*100
    lo=d.Low.rolling(20).min(); hi=d.High.rolling(20).max()
    d["LOW_POS20"]=(c-lo)/(hi-lo).replace(0,np.nan)*100
    d["AVG_TURNOVER5"]=(c*v).rolling(5).mean()
    d["AVG_TURNOVER20"]=(c*v).rolling(20).mean()
    z=d.iloc[-1]; p=d.iloc[-2]
    if pd.isna(z.AVG_TURNOVER5) or z.AVG_TURNOVER5<MIN_TURNOVER: return None,"5日均成交額不足"
    score=0; oversold=0; confirm=0; why=[]
    def add(cond,pts,kind,label):
        nonlocal score,oversold,confirm
        if cond:
            score+=pts
            if kind=="o": oversold+=pts
            if kind=="c": confirm+=pts
            why.append(label)
    add(pd.notna(z.BIAS20) and z.BIAS20<=-5,3,"o","20日負乖離<-5%")
    add(pd.notna(z.BIAS20) and -5<z.BIAS20<=-3,2,"o","20日負乖離-3~-5%")
    add(pd.notna(p.RSI6) and p.RSI6<=25,3,"o","前日RSI6<=25")
    add(pd.notna(p.RSI6) and 25<p.RSI6<=35,2,"o","前日RSI6 25~35")
    add(pd.notna(z.RET3) and z.RET3<=-5,2,"o","近3日跌幅<=-5%")
    add(pd.notna(z.RET3) and -5<z.RET3<=-2,1,"o","近3日跌幅-2~-5%")
    add(pd.notna(z.LOW_POS20) and z.LOW_POS20<=40,1,"o","近20日相對低檔")
    add(z.Close>z.Open,1,"c","今日收紅")
    add(pd.notna(z.MA5) and z.Close>z.MA5,1,"c","站上MA5")
    add(z.Close>p.High,2,"c","突破昨日高點")
    add(pd.notna(z.VOL_RATIO) and z.VOL_RATIO>=1.2,1,"c","量比>=1.2")
    if score<5 or oversold<2 or confirm<1: return None,"分數或反彈確認不足"
    entry=float(z.Close); stop=float(min(z.Low,entry*.95))
    target1=max(float(z.MA10),entry*1.03)
    # MA20 可能低於 MA10；確保第二目標一定高於第一目標，避免目標倒置。
    target2=max(float(z.MA20),entry*1.06,target1*1.02)
    return {"技術反彈分數(10分制)":round(score/19*10,1),
      "P_v2總分(100分)":None,"市場產業(15)":None,"基本面與下跌原因(15)":None,
      "法人籌碼(20)":None,"價量結構(25)":None,"技術指標(10)":round(score/19*10,1),
      "風險報酬與執行(15)":None,"P_v2評分狀態":"資料未齊，不計總分","入選原因":"、".join(why),"資料日期":str(d.index[-1].date()),
      "進場參考(收盤參考非即時)":round(entry,2),"停損參考(需人工確認)":round(stop,2),
      "目標1參考":round(target1,2),
      "目標2參考":round(target2,2),
      "收盤":round(entry,2),"MA5":round(float(z.MA5),2),
      "MA10":round(float(z.MA10),2),"MA20":round(float(z.MA20),2),
      "BIAS20(%)":round(float(z.BIAS20),2),"RSI6":round(float(p.RSI6),2),
      "量比":round(float(z.VOL_RATIO),2),"近3日漲跌(%)":round(float(z.RET3),2),
      "5日均成交額(萬)":round(float(z.AVG_TURNOVER5)/1e4,1),
      "20日均成交額(億)":round(float(z.AVG_TURNOVER20)/1e8,2)}, "入選"


def download_batch(symbols):
    try:
        data=yf.download(symbols,period="6mo",interval="1d",group_by="ticker",
                         auto_adjust=False,progress=False,threads=True,timeout=25)
    except Exception as e:
        print("Yahoo批次下載失敗:",e); return {},len(symbols)
    found={}
    for sym in symbols:
        d=frame_for(data,sym)
        if len(d)>=60: found[sym]=d
    # Retry symbols missed by the batch request one by one to reduce transient Yahoo gaps.
    for sym in symbols:
        if sym in found: continue
        try:
            single=yf.download(sym,period="6mo",interval="1d",auto_adjust=False,
                               progress=False,threads=False,timeout=25)
            d=frame_for(single,sym)
            if len(d)>=60: found[sym]=d
        except Exception as e:
            print(f"單檔重試失敗 {sym}: {e}")
    return found,len(symbols)-len(found)


def fetch_market_index():
    try:
        raw=yf.download('^TWII',period='3mo',interval='1d',auto_adjust=False,progress=False,threads=False,timeout=25)
        if raw is None or raw.empty: return {'above_ma5':None,'error':'empty index response'}
        if isinstance(raw.columns,pd.MultiIndex):
            cols=[c for c in raw.columns if 'Close' in c]
            if not cols: raise ValueError('Close column missing')
            s=raw[cols[0]]
        else:
            if 'Close' not in raw.columns: raise ValueError('Close column missing')
            s=raw['Close']
        if isinstance(s,pd.DataFrame): s=s.iloc[:,0]
        s=pd.to_numeric(s,errors='coerce').dropna()
        if len(s)<5: return {'above_ma5':None,'error':'fewer than 5 observations'}
        ma=float(s.rolling(5).mean().iloc[-1]); close=float(s.iloc[-1])
        return {'above_ma5':bool(close>ma),'date':str(s.index[-1].date()),'close':round(close,2),'ma5':round(ma,2),'error':None}
    except Exception as e: return {'above_ma5':None,'error':str(e)}

def fetch_api_snapshot(url):
    try:
        r=S.get(url,timeout=25); r.raise_for_status(); data=r.json()
        if isinstance(data,list): return {'available':bool(data),'count':len(data),'sample':data[0] if data else None,'error':None}
        if isinstance(data,dict): return {'available':bool(data.get('data')),'count':len(data.get('data',[])),'fields':data.get('fields',[]),'sample':data.get('data',[None])[0] if data.get('data') else None,'error':data.get('stat')}
        return {'available':False,'count':0,'error':'unexpected response type'}
    except Exception as e: return {'available':False,'count':0,'error':str(e)}

def market_ok():
    return fetch_market_index()['above_ma5']



def fetch_rows(url):
    try:
        r=S.get(url,timeout=35); r.raise_for_status(); d=r.json()
        table_debug=[]
        if isinstance(d,dict):
            fields=d.get("fields",[])
            rows=d.get("data",d.get("aaData",[]))
            # MI_MARGN wraps separate margin/short tables; retain their names.
            if not rows and isinstance(d.get("tables"),list):
                chosen=None
                for ti,table in enumerate(d["tables"]):
                    tf=table.get("fields",[]) if isinstance(table,dict) else []
                    tr=table.get("data",[]) if isinstance(table,dict) else []
                    title=table.get("title",table.get("name",table.get("表名",""))) if isinstance(table,dict) else ""
                    table_debug.append({"index":ti,"title":title,"fields":tf,"sample":tr[0] if tr else None,"count":len(tr)})
                    if "marginTrading/MI_MARGN" in url and ti==1:
                        chosen=(tf,tr)
                    elif tf and tr and any(str(row[0]).strip().isdigit() and len(str(row[0]).strip())==4 for row in tr if row) and chosen is None:
                        chosen=(tf,tr)
                if chosen: fields,rows=chosen
            if isinstance(rows,list) and rows and isinstance(rows[0],list) and fields:
                if "marginTrading/MI_MARGN" in url:
                    d=[]
                    for row in rows:
                        if len(row)>=13:
                            d.append({"代號":row[0],"名稱":row[1],
                                      "融資前日餘額":row[5],"融資今日餘額":row[6],
                                      "融券前日餘額":row[11],"融券今日餘額":row[12]})
                else:
                    d=[dict(zip(fields,row)) for row in rows]
            else:
                d=rows
        if not isinstance(d,list): raise ValueError("非列表JSON")
        return d,{"available":bool(d),"count":len(d),"sample":d[0] if d else None,"tables_debug":table_debug or None,"error":None,"url":url}
    except Exception as e:
        return [],{"available":False,"count":0,"error":str(e),"url":url}

def rowmap(rows):
    out={}
    for x in rows:
        code=next((x.get(k) for k in ("Code","SecuritiesCompanyCode","公司代號","證券代號","股票代號","代號") if x.get(k)),None)
        if code: out[str(code).strip().zfill(4)]=x
    return out

def getnum(x):
    try: return float(str(x).replace(",","").replace("%","").strip())
    except: return None

def first(row,keys):
    return next((row[k] for k in keys if row.get(k) not in (None,"","--")),None)

def fetch_twse_latest(endpoint, max_calendar_days=14):
    # TWSE daily reports return no rows on weekends/holidays. Walk backward
    # until the latest available trading-day payload is found.
    tz=timezone(timedelta(hours=8))
    today=datetime.now(tz).date()
    attempts=[]
    for offset in range(max_calendar_days+1):
        day=today-timedelta(days=offset)
        date_text=day.strftime("%Y%m%d")
        url=f"https://www.twse.com.tw/rwd/zh/{endpoint}?response=json&date={date_text}&selectType=ALL"
        rows,meta=fetch_rows(url)
        attempts.append({"date":date_text,"count":len(rows),"error":meta.get("error")})
        if rows:
            meta["selected_date"]=date_text
            meta["attempts"]=attempts
            return rows,meta
    return [],{"available":False,"count":0,"error":"近14日找不到有資料的交易日",
               "attempts":attempts,"url":endpoint}

def fetch_extra_data():
    urls={
      "twse_revenue":"https://openapi.twse.com.tw/v1/opendata/t187ap05_L",
      "tpex_revenue":"https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O",
      "twse_eps":"https://openapi.twse.com.tw/v1/opendata/t187ap14_L",
      "tpex_eps":"https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap14_O",
      "twse_news":"https://openapi.twse.com.tw/v1/opendata/t187ap04_L",
      "tpex_news":"https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap04_O",
      "tpex_inst":"https://www.tpex.org.tw/openapi/v1/tpex_3insti_daily_trading",
      "tpex_margin":"https://www.tpex.org.tw/openapi/v1/tpex_mainboard_margin_balance"
    }
    raw={}; diag={}
    for k,u in urls.items(): raw[k],diag[k]=fetch_rows(u)
    raw["twse_inst"],diag["twse_inst"]=fetch_twse_latest("fund/T86")
    raw["twse_margin"],diag["twse_margin"]=fetch_twse_latest("marginTrading/MI_MARGN")
    return raw,diag

def merge_extra(results,raw):
    maps={k:rowmap(v) for k,v in raw.items()}
    rev=maps["twse_revenue"]|maps["tpex_revenue"]
    eps=maps["twse_eps"]|maps["tpex_eps"]
    inst=maps["twse_inst"]|maps["tpex_inst"]
    margin=maps["twse_margin"]|maps["tpex_margin"]
    news=maps["twse_news"]|maps["tpex_news"]
    for x in results:
        c=x["股票代號"]; rv=rev.get(c,{}); ep=eps.get(c,{})
        it=inst.get(c,{}); mg=margin.get(c,{})
        x["月營收年增率(%)"]=getnum(first(rv,["營業收入-去年同月增減(%)","營業收入－去年同月增減(%)"]))
        x["EPS資料"]=getnum(first(ep,["基本每股盈餘(元)","每股盈餘","EPS"]))
        x["外資買賣超"]=getnum(first(it,["外陸資買賣超股數(不含外資自營商)","ForeignInvestorDifference","ForeignInvestorsIncludeMainlandAreaInvestors-Difference"]))
        x["投信買賣超"]=getnum(first(it,["投信買賣超股數","InvestmentTrustDifference","SecuritiesInvestmentTrustCompanies-Difference"]))
        x["自營商買賣超"]=getnum(first(it,["自營商買賣超股數","DealerDifference","Dealers-Difference"]))
        x["融資餘額"]=getnum(first(mg,["融資今日餘額","MarginPurchaseBalance"]))
        x["融券餘額"]=getnum(first(mg,["融券今日餘額","ShortSaleBalance"]))
        x["重大訊息資料筆數"]=1 if c in news else 0
        x["官方資料對應狀態"]="逐股資料已對應" if any(z is not None for z in [x["月營收年增率(%)"],x["EPS資料"],x["外資買賣超"],x["投信買賣超"],x["自營商買賣超"],x["融資餘額"],x["融券餘額"]]) else "逐股資料缺漏"
    return {k:len(v) for k,v in maps.items()}



def score_pv2(results, market):
    # Proxy-based dynamic score; this is not the complete original P v2.0 model.
    for x in results:
        earned=0.0; available=0.0
        parts={"市場環境代理(15)":None,"月營收代理(15)":None,
               "單日法人籌碼(20)":None,"價量結構(25)":None,
               "技術指標(10)":None,"風險報酬與執行(15)":None}
        if market.get("above_ma5") is not None:
            available+=15
            parts["市場環境代理(15)"]=15 if market["above_ma5"] else 0
            earned+=parts["市場環境代理(15)"]
        rev=x.get("月營收年增率(%)")
        if rev is not None and np.isfinite(rev):
            available+=15
            val=15 if rev>=20 else 12 if rev>=10 else 9 if rev>=0 else 5 if rev>=-10 else 0
            parts["月營收代理(15)"]=val; earned+=val
        flows=[v for v in [x.get("外資買賣超"),x.get("投信買賣超"),x.get("自營商買賣超")] if v is not None and np.isfinite(v)]
        if flows:
            available+=20*len(flows)/3
            pos=sum(v>0 for v in flows); neg=sum(v<0 for v in flows)
            base=20 if pos>=2 and neg==0 else 15 if pos>neg else 8 if pos==neg else 2
            val=base*len(flows)/3
            parts["單日法人籌碼(20)"]=round(val,2); earned+=val
        # Price-volume subweights enter the denominator only when their inputs exist.
        pv_available=0.0; pv_earned=0.0
        bias=x.get("BIAS20(%)")
        if bias is not None and np.isfinite(bias):
            pv_available+=8; pv_earned+=8 if -8<=bias<=-2 else 5 if bias < -8 else 2 if bias<0 else 0
        vr=x.get("量比")
        if vr is not None and np.isfinite(vr):
            pv_available+=6; pv_earned+=6 if vr>=1.2 else 3 if vr>=0.8 else 0
        ret=x.get("近3日漲跌(%)")
        if ret is not None and np.isfinite(ret):
            pv_available+=5; pv_earned+=5 if -5<=ret<=2 else 3 if ret>2 else 1
        close=x.get("收盤"); ma5=x.get("MA5")
        if close is not None and ma5 is not None and np.isfinite(close) and np.isfinite(ma5):
            pv_available+=6; pv_earned+=6 if close>ma5 else 0
        if pv_available:
            available+=pv_available; parts["價量結構(25)"]=round(pv_earned,2); earned+=pv_earned
        tech=x.get("技術反彈分數(10分制)")
        if tech is not None and np.isfinite(tech):
            available+=10; parts["技術指標(10)"]=float(tech); earned+=float(tech)
        entry=x.get("進場參考(收盤參考非即時)"); stop=x.get("停損參考(需人工確認)"); target=x.get("目標1參考")
        if entry and stop and target and entry>stop>0 and target>entry:
            available+=15
            risk=(entry-stop)/entry+0.006; reward=(target-entry)/entry-0.006
            rr=reward/risk if risk>0 else 0
            val=15 if rr>=2 else 11 if rr>=1.5 else 7 if rr>=1 else 2 if rr>0 else 0
            parts["風險報酬與執行(15)"]=val; earned+=val
        x["P_v2總分(100分)"]=round(earned/available*100,1) if available else None
        x["代理資料可用權重"]=round(available,1)
        x["代理資料覆蓋率(%)"]=round(available,1)
        x["P_v2評分狀態"]="代理資料動態分數；非完整P v2.0，缺項已排除"
        for key,val in parts.items(): x[key]=val
        x["完整P_v2尚缺項目"]="產業相對強弱、EPS/TTM品質、實際下跌原因、5/10日法人累計、融資融券變化、重大訊息語意風險、期貨籌碼、原制度硬性否決與分類門檻"
    return results

def main():
    now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    stocks=official_universe(); names=dict(zip(stocks.symbol,stocks.name))
    symbols=stocks.symbol.tolist()
    stats={"universe":len(symbols),"downloaded":0,"download_missing":0,
           "liquidity_rejected":0,"condition_rejected":0,"qualified_before_top_n":0}
    results=[]
    for i in range(0,len(symbols),BATCH):
        batch=symbols[i:i+BATCH]
        print(f"下載 {min(i+BATCH,len(symbols))}/{len(symbols)}")
        found,missing=download_batch(batch)
        stats["downloaded"]+=len(found); stats["download_missing"]+=missing
        for sym,d in found.items():
            # d already normalized; evaluate uses the same normalized columns
            result,reason=evaluate(d)
            if result is None:
                if reason=="5日均成交額不足":stats["liquidity_rejected"]+=1
                else:stats["condition_rejected"]+=1
                continue
            result.update({"股票代號":sym.split(".")[0],"股票名稱":names.get(sym,""),
                           "市場":"上市" if sym.endswith(".TW") else "上櫃"})
            results.append(result)
        time.sleep(.25)
    raw_extra,extra_diag=fetch_extra_data()
    matched=merge_extra(results,raw_extra)
    market=fetch_market_index()
    score_pv2(results,market)
    stats["qualified_before_top_n"]=len(results)
    cols=["股票代號","股票名稱","市場","P_v2總分(100分)","P_v2評分狀態","代理資料可用權重","代理資料覆蓋率(%)","市場環境代理(15)","月營收代理(15)","單日法人籌碼(20)","價量結構(25)","技術指標(10)","風險報酬與執行(15)","技術反彈分數(10分制)","月營收年增率(%)","EPS資料","外資買賣超","投信買賣超","自營商買賣超","融資餘額","融券餘額","重大訊息資料筆數","官方資料對應狀態","完整P_v2尚缺項目","入選原因","資料日期","進場參考(收盤參考非即時)","停損參考(需人工確認)","目標1參考","目標2參考",
          "收盤","MA5","MA10","MA20","BIAS20(%)","RSI6","量比","近3日漲跌(%)","5日均成交額(萬)","20日均成交額(億)"]
    out=pd.DataFrame(results)
    if out.empty:out=pd.DataFrame(columns=cols)
    else:out=out.sort_values("P_v2總分(100分)",ascending=False,na_position="last").head(TOP_N).reindex(columns=cols)
    twse_t86=fetch_api_snapshot('https://www.twse.com.tw/rwd/zh/fund/T86?response=json&date='+datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d')+'&selectType=ALL')
    tpex_inst=fetch_api_snapshot('https://www.tpex.org.tw/openapi/v1/tpex_3insti_daily_trading')
    tpex_margin=fetch_api_snapshot('https://www.tpex.org.tw/openapi/v1/tpex_mainboard_margin_balance')
    mk=market['above_ma5']; out['大盤站上5日線']=mk
    out.to_csv(os.path.join(OUT,"rebound_candidates.csv"),index=False,encoding="utf-8-sig")
    diag={"generated_at_taipei":now,"sources":{"universe":[TWSE,TPEX],"historical_prices":"Yahoo Finance chart via yfinance"},
          "statistics":stats,"market_above_ma5":mk,
          "market_index":market,
          "official_extra_data":{"matched_rows":matched,"feeds":extra_diag},
          
          "data_completeness":{"price_history":"available" if stats["downloaded"] else "unavailable","market_index":"available" if mk is not None else "unavailable","twse_institutional":"available" if twse_t86.get("available") else "unavailable","tpex_institutional":"available" if tpex_inst.get("available") else "unavailable","tpex_margin":"available" if tpex_margin.get("available") else "unavailable","fundamentals":"official revenue/EPS feeds connected; verify per-stock coverage","event_risk":"announcement feed connected; semantic risk classification pending","futures_positioning":"not_yet_integrated"},
          "stock_pool":"data/stock_pool.csv (178 unique codes; whitelist only)",
          "liquidity_rule":"5-day average turnover >= NT$30m",
          "scoring_status":{"maximum_score":100,"weights":{"market_sector":15,"fundamentals_drop_reason":15,"institutional_chips":20,"price_volume":25,"technical":10,"risk_reward_execution":15},"current_status":"代理資料動態分數，並列出代理資料可用權重；不可視為完整P v2.0分數。原始制度的硬性否決與分類門檻尚未實作。"},
          "output_policy":"輸出股池內全部合格標的，不截斷前30檔。",
          "message":"目前為代理資料動態分數：市場指數、月營收、單日法人及價量技術代理項目按實際可用資料計分；代理資料可用權重與覆蓋率另列。完整P v2.0尚缺產業相對強弱、EPS/TTM品質、下跌原因、5/10日法人、融資融券變化、公告語意、期貨籌碼及原制度硬性否決/分類門檻，不可直接作為買進訊號。"}
    with open(os.path.join(OUT,"scan_diagnostics.json"),"w",encoding="utf-8") as f:json.dump(diag,f,ensure_ascii=False,indent=2)
    print("掃描統計:",json.dumps(stats,ensure_ascii=False))
    print(f"符合條件 {len(results)} 檔；動態可用資料評分已寫入CSV。診斷檔 output/scan_diagnostics.json")
    if stats["downloaded"]==0:print("警告：官方股票清單有資料，但Yahoo歷史行情全部未取得。")
    elif not results:print("本次沒有股票通過篩選；請查看診斷統計。")

if __name__=="__main__":main()

# Manual scan trigger: 2026-12-19 user-requested fresh run.
