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
    liquid=bool(pd.notna(z.AVG_TURNOVER5) and z.AVG_TURNOVER5>=MIN_TURNOVER)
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
    strict=score>=5 and oversold>=2 and confirm>=1
    entry=float(z.Close); stop=float(min(z.Low,entry*.95))
    target1=max(float(z.MA10),entry*1.03)
    target2=max(float(z.MA20),entry*1.06,target1*1.02)
    status="技術反彈初選" if strict and liquid else ("觀察名單" if liquid else "流動性風險")
    return {"初篩狀態":status,"流動性檢查":"通過" if liquid else "未通過：5日均成交額低於3000萬",
      "技術條件檢查":"通過" if strict else "未通過：保留分數供排序",
      "技術條件分數(19分制)":score,"超跌分數":oversold,"反彈確認分數":confirm,
      "技術反彈分數(10分制)":round(score/19*10,1),
      "P_v2總分(100分)":None,"市場產業(15)":None,"基本面與下跌原因(15)":None,
      "法人籌碼(20)":None,"價量結構(25)":None,"技術指標(10)":round(score/19*10,1),
      "風險報酬與執行(15)":None,"P_v2評分狀態":"資料未齊，不計總分",
      "入選原因":"、".join(why),"資料日期":str(d.index[-1].date()),
      "進場參考(收盤參考非即時)":round(entry,2),"停損參考(需人工確認)":round(stop,2),
      "目標1參考":round(target1,2),"目標2參考":round(target2,2),
      "收盤":round(entry,2),"MA5":round(float(z.MA5),2),
      "MA10":round(float(z.MA10),2),"MA20":round(float(z.MA20),2),
      "BIAS20(%)":round(float(z.BIAS20),2),"RSI6":round(float(p.RSI6),2),
      "量比":round(float(z.VOL_RATIO),2),"近3日漲跌(%)":round(float(z.RET3),2),
      "5日均成交額(萬)":round(float(z.AVG_TURNOVER5)/1e4,1),
      "20日均成交額(億)":round(float(z.AVG_TURNOVER20)/1e8,2)}, status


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



def fetch_official_bar_for_stock(code, market, target_date):
    """Fetch explicitly dated monthly official OHLCV; never infer the trade date."""
    ymd = target_date.replace(day=1).strftime("%Y%m%d")
    if market == "twse":
        url = f"https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY?response=json&date={ymd}&stockNo={code}"
    elif market == "tpex":
        url = f"https://www.tpex.org.tw/www/zh-tw/afterTrading/tradingStock?code={code}&date={ymd}&response=json"
    else:
        return None, "unknown market"
    try:
        r=S.get(url,timeout=20); r.raise_for_status(); payload=r.json()
        fields=payload.get("fields",[]); rows=payload.get("data",payload.get("aaData",[]))
        if rows and isinstance(rows[0],list) and fields:
            rows=[dict(zip(fields,row)) for row in rows]
        for row in rows if isinstance(rows,list) else []:
            raw=first(row,["日期","資料日期","Date","date"])
            if not raw: continue
            ds=str(raw).strip().replace("/","")
            if len(ds)==7 and ds[:3].isdigit(): ds=str(int(ds[:3])+1911)+ds[3:]
            try: day=pd.to_datetime(ds,format="%Y%m%d").date()
            except Exception: continue
            if day != target_date: continue
            op=getnum(first(row,["開盤價","開盤","Open"]))
            hi=getnum(first(row,["最高價","最高","High"]))
            lo=getnum(first(row,["最低價","最低","Low"]))
            cl=getnum(first(row,["收盤價","收盤","Close"]))
            vol=getnum(first(row,["成交股數","成交量","Volume"]))
            if cl is not None and vol is not None:
                return {"Open":op if op is not None else cl,"High":hi if hi is not None else cl,
                        "Low":lo if lo is not None else cl,"Close":cl,"Volume":vol},None
        return None,payload.get("stat","target date row not found")
    except Exception as e: return None,str(e)


def overlay_target_official_bars(price_frames, stocks, target_date):
    updated,failures=0,[]
    for r in stocks.itertuples():
        code=str(r.code); market=str(r.market)
        bar,err=fetch_official_bar_for_stock(code,market,target_date)
        if bar is None:
            failures.append({"code":code,"market":market,"error":err}); continue
        d=price_frames.get(code,pd.DataFrame()).copy()
        if d.empty:
            failures.append({"code":code,"market":market,"error":"no history for indicators"}); continue
        ix=pd.to_datetime(d.index)
        if getattr(ix,"tz",None) is not None: ix=ix.tz_localize(None)
        d.index=ix; day=pd.Timestamp(target_date)
        d=d[~d.index.normalize().isin([day])]
        d=pd.concat([d,pd.DataFrame([bar],index=[day])]).sort_index()
        price_frames[code]=d; updated+=1
    return {"target_date":str(target_date),"updated_symbols":updated,
            "verified_codes":[str(r.code) for r in stocks.itertuples() if str(r.code) in price_frames and str(r.code) not in {f["code"] for f in failures}],
            "failed_count":len(failures),"failures":failures[:40]}


def fetch_official_daily_quotes():
    """Latest official daily OHLCV snapshot; used to replace stale Yahoo last bars."""
    specs=[
      ("twse",TWSE,["Code"],["TradeVolume"],["OpeningPrice"],["HighestPrice"],["LowestPrice"],["ClosingPrice"]),
      ("tpex",TPEX,["SecuritiesCompanyCode"],["成交股數","TradeVolume","TradingShares"],["開盤","OpeningPrice","Open"],["最高","HighestPrice","High"],["最低","LowestPrice","Low"],["收盤","ClosingPrice","Close"])
    ]
    rows=[]; meta={}
    for market,url,ck,vk,ok,hk,lk,cl in specs:
        try:
            r=S.get(url,timeout=35); r.raise_for_status(); data=r.json()
            if not isinstance(data,list): raise ValueError("非列表行情")
            n=0            for x in data:
                code=first(x,ck)
                if not code: continue
                vals=[getnum(first(x,k)) for k in (ok,hk,lk,cl,vk)]
                op,hi,lo,close,vol=vals
                if close is None or vol is None: continue
                rows.append({"code":str(code).strip().zfill(4),"market":market,
                    "Open":op if op is not None else close,"High":hi if hi is not None else close,
                    "Low":lo if lo is not None else close,"Close":close,"Volume":vol})
                n+=1
            meta[market]={"available":n>0,"count":n,"error":None}
        except Exception as e: meta[market]={"available":False,"count":0,"error":str(e)}
    return rows,meta

def overlay_official_quotes(price_frames, stocks):
    quotes,meta=fetch_official_daily_quotes()
    qmap={q["code"]:q for q in quotes}
    symbol_by_code={str(r.code):r.symbol for r in stocks.itertuples()}
    today=pd.Timestamp(datetime.now(timezone(timedelta(hours=8))).date())
    updated=0
    for code,q in qmap.items():
        sym=symbol_by_code.get(code)
        key=code
        if not sym or key not in price_frames: continue
        d=price_frames[key].copy()
        ix=pd.to_datetime(d.index)
        if getattr(ix,"tz",None) is not None: ix=ix.tz_localize(None)
        d.index=ix
        bar=pd.DataFrame([{k:q[k] for k in ["Open","High","Low","Close","Volume"]}],index=[today])
        d=d[~d.index.normalize().isin([today])]
        price_frames[key]=pd.concat([d,bar]).sort_index()
        updated+=1
    return updated,meta

def fetch_official_taiex_history():
    """Fetch official monthly TAIEX daily closes from TWSE."""
    today=datetime.now(timezone(timedelta(hours=8))).date()
    collected=[]
    for back in range(6):
        month=(today.replace(day=1)-timedelta(days=back*28)).replace(day=1)
        url=f"https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_HIST?response=json&date={month.strftime('%Y%m01')}"
        try:
            r=S.get(url,timeout=25); r.raise_for_status(); payload=r.json()
            fields=payload.get("fields",[]); data=payload.get("data",[])
            for row in data:
                x=dict(zip(fields,row)) if isinstance(row,list) else row
                dv=first(x,["日期","Date"]); cv=getnum(first(x,["收盤指數","Closing Index","Close"]))
                if dv and cv is not None:
                    ds=str(dv).replace("/","")
                    if len(ds)==7: ds=str(int(ds[:3])+1911)+ds[3:]
                    if len(ds)==8: collected.append((pd.to_datetime(ds,format="%Y%m%d"),cv))
        except Exception: continue
    if not collected: return None
    out=pd.Series(dict(collected)).sort_index()
    return out[~out.index.duplicated(keep="last")]


def fetch_market_index():
    try:
        series=fetch_official_taiex_history()
        source="TWSE official TAIEX"
        if series is None or series.empty:
            raw=yf.download("^TWII",period="6mo",interval="1d",auto_adjust=False,progress=False,threads=False,timeout=25)
            if raw is None or raw.empty: return {"above_ma5":None,"error":"official and Yahoo index data empty"}
            if isinstance(raw.columns,pd.MultiIndex):
                cols=[c for c in raw.columns if "Close" in c]
                if not cols: raise ValueError("Close column missing")
                series=raw[cols[0]]
            else: series=raw["Close"]
            if isinstance(series,pd.DataFrame): series=series.iloc[:,0]
            source="Yahoo Finance fallback"
        series=pd.to_numeric(series,errors="coerce").dropna().sort_index()
        if len(series)<20: return {"above_ma5":None,"error":"fewer than 20 observations","source":source}
        ma5=float(series.rolling(5).mean().iloc[-1]); ma20=float(series.rolling(20).mean().iloc[-1])
        close=float(series.iloc[-1]); ret5=float(series.pct_change(5).iloc[-1]*100)
        return {"above_ma5":bool(close>ma5),"above_ma20":bool(close>ma20),
            "return_5d_pct":round(ret5,2),"date":str(series.index[-1].date()),
            "close":round(close,2),"ma5":round(ma5,2),"ma20":round(ma20,2),
            "source":source,"error":None}
    except Exception as e: return {"above_ma5":None,"error":str(e)}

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

def fetch_twse_inst_history(max_calendar_days=24, trading_days=10):
    # Collect the latest 10 actual TWSE trading-day T86 reports.
    tz=timezone(timedelta(hours=8))
    day=datetime.now(tz).date()
    daily=[]; attempts=[]
    for offset in range(max_calendar_days+1):
        date_text=(day-timedelta(days=offset)).strftime("%Y%m%d")
        url=f"https://www.twse.com.tw/rwd/zh/fund/T86?response=json&date={date_text}&selectType=ALL"
        rows,meta=fetch_rows(url)
        attempts.append({"date":date_text,"count":len(rows),"error":meta.get("error")})
        if rows:
            daily.append((date_text,rows))
            if len(daily)>=trading_days: break
        time.sleep(.08)
    daily=list(reversed(daily))
    return daily,{"available":bool(daily),"trading_dates":[d for d,_ in daily],
                  "day_count":len(daily),"attempts":attempts,
                  "complete_10_days":len(daily)>=trading_days}

def fetch_tpex_revenue_csv():
    # TPEx official CSV mirror; OpenAPI JSON may intermittently return 525.
    url="https://mopsfin.twse.com.tw/opendata/t187ap05_O.csv"
    try:
        r=S.get(url,timeout=35); r.raise_for_status()
        from io import StringIO
        df=pd.read_csv(StringIO(r.content.decode("utf-8-sig")),dtype=str)
        rows=df.where(pd.notna(df),None).to_dict("records")
        if not rows: raise ValueError("CSV回傳空資料")
        return rows,{"available":True,"count":len(rows),"sample":rows[0],"error":None,"url":url,"fallback":"official_csv"}
    except Exception as e:
        return [],{"available":False,"count":0,"error":str(e),"url":url,"fallback":"official_csv"}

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
    if not raw.get("tpex_revenue"):
        raw["tpex_revenue"],diag["tpex_revenue"]=fetch_tpex_revenue_csv()
    raw["twse_inst"],diag["twse_inst"]=fetch_twse_latest("fund/T86")
    raw["twse_inst_history"],diag["twse_inst_history"]=fetch_twse_inst_history()
    raw["twse_margin"],diag["twse_margin"]=fetch_twse_latest("marginTrading/MI_MARGN")
    return raw,diag

def merge_extra(results,raw):
    maps={k:rowmap(v) for k,v in raw.items() if isinstance(v,list) and k != "twse_inst_history"}
    rev=maps.get("twse_revenue",{})|maps.get("tpex_revenue",{})
    eps=maps.get("twse_eps",{})|maps.get("tpex_eps",{})    inst=maps.get("twse_inst",{})|maps.get("tpex_inst",{})
    margin=maps.get("twse_margin",{})|maps.get("tpex_margin",{})
    news=maps.get("twse_news",{})|maps.get("tpex_news",{})
    history=raw.get("twse_inst_history",[])
    foreign_key=["外陸資買賣超股數(不含外資自營商)","外陸資買賣超股數","ForeignInvestorDifference","ForeignInvestorsIncludeMainlandAreaInvestors-Difference"]
    for x in results:
        c=x["股票代號"]; rv=rev.get(c,{}); ep=eps.get(c,{})
        it=inst.get(c,{}); mg=margin.get(c,{})
        x["月營收年增率(%)"]=getnum(first(rv,["營業收入-去年同月增減(%)","營業收入－去年同月增減(%)"]))
        x["EPS資料"]=getnum(first(ep,["基本每股盈餘(元)","每股盈餘","EPS"]))
        f1=getnum(first(it,foreign_key))
        x["外資1日買賣超(張)"]=f1/1000 if f1 is not None else None
        daily_values=[]
        for date_text,rows in history:
            row=rowmap(rows).get(c)
            value=getnum(first(row or {},foreign_key))
            daily_values.append((date_text, value/1000 if value is not None else None))
        last5=daily_values[-5:]
        last10=daily_values[-10:]
        valid5=len(last5)==5 and all(v is not None for _,v in last5)
        valid10=len(last10)==10 and all(v is not None for _,v in last10)
        x["外資5日資料筆數"]=sum(v is not None for _,v in last5)
        x["外資10日資料筆數"]=sum(v is not None for _,v in last10)
        x["外資5日買賣超(張)"]=round(sum(v for _,v in last5),2) if valid5 else None
        x["外資10日買賣超(張)"]=round(sum(v for _,v in last10),2) if valid10 else None
        x["外資累計資料日期"]= "、".join(d for d,_ in last10) if x.get("市場")=="上市" else ""
        x["外資5日狀態"]=("完整" if valid5 else "資料不足") if x.get("市場")=="上市" else "上櫃歷史序列未整合"
        x["外資10日狀態"]=("完整" if valid10 else "資料不足") if x.get("市場")=="上市" else "上櫃歷史序列未整合"
        x["投信買賣超(張)"]=(getnum(first(it,["投信買賣超股數","InvestmentTrustDifference","SecuritiesInvestmentTrustCompanies-Difference"]))/1000 if getnum(first(it,["投信買賣超股數","InvestmentTrustDifference","SecuritiesInvestmentTrustCompanies-Difference"])) is not None else None)
        x["自營商買賣超(張)"]=(getnum(first(it,["自營商買賣超股數","DealerDifference","Dealers-Difference"]))/1000 if getnum(first(it,["自營商買賣超股數","DealerDifference","Dealers-Difference"])) is not None else None)
        x["融資餘額"]=getnum(first(mg,["融資今日餘額","MarginPurchaseBalance"]))
        x["融券餘額"]=getnum(first(mg,["融券今日餘額","ShortSaleBalance"]))
        x["重大訊息資料筆數"]=1 if c in news else 0
        x["官方資料對應狀態"]="逐股資料已對應" if any(z is not None for z in [x["月營收年增率(%)"],x["EPS資料"],f1,x["投信買賣超(張)"],x["自營商買賣超(張)"],x["融資餘額"],x["融券餘額"]]) else "逐股資料缺漏"
    return {k:len(v) for k,v in maps.items()}

def score_pv2(results, market):
    # Proxy score only; unavailable institutional windows are excluded, never treated as zero.
    missing="產業相對強弱、EPS/TTM品質、實際下跌原因、融資融券變化、公告語意風險、期貨籌碼、第一壓力位、原制度硬性否決與分類門檻"
    for x in results:
        earned=0.0; available=0.0
        parts={"市場環境代理(15)":None,"月營收代理(15)":None,"外資1/5/10日籌碼代理(20)":None,"價量結構(25)":None,"技術指標(10)":None,"風險報酬與執行(15)":None}
        if market.get("above_ma5") is not None:
            available+=15; parts["市場環境代理(15)"]=15 if market["above_ma5"] else 0; earned+=parts["市場環境代理(15)"]
        rev=x.get("月營收年增率(%)")
        if rev is not None and np.isfinite(rev):
            available+=15; val=15 if rev>=20 else 12 if rev>=10 else 9 if rev>=0 else 5 if rev>=-10 else 0
            parts["月營收代理(15)"]=val; earned+=val
        flow_values=[x.get("外資1日買賣超(張)"),x.get("外資5日買賣超(張)"),x.get("外資10日買賣超(張)")]
        flow_scores=[]
        for v in flow_values:
            if v is not None and np.isfinite(v):
                flow_scores.append(20 if v>0 else 0 if v<0 else 10)
        if flow_scores:
            available+=20*len(flow_scores)/3
            val=sum(flow_scores)/len(flow_scores)*len(flow_scores)/3
            parts["外資1/5/10日籌碼代理(20)"]=round(val,2); earned+=val
        pva=pve=0.0
        bias=x.get("BIAS20(%)")
        if bias is not None and np.isfinite(bias): pva+=8; pve+=8 if -8<=bias<=-2 else 5 if bias < -8 else 2 if bias<0 else 0
        vr=x.get("量比")
        if vr is not None and np.isfinite(vr): pva+=6; pve+=6 if vr>=1.2 else 3 if vr>=0.8 else 0
        ret=x.get("近3日漲跌(%)")
        if ret is not None and np.isfinite(ret): pva+=5; pve+=5 if -5<=ret<=2 else 3 if ret>2 else 1
        close=x.get("收盤"); ma5=x.get("MA5")
        if close is not None and ma5 is not None and np.isfinite(close) and np.isfinite(ma5): pva+=6; pve+=6 if close>ma5 else 0
        if pva: available+=pva; parts["價量結構(25)"]=round(pve,2); earned+=pve
        tech=x.get("技術反彈分數(10分制)")
        if tech is not None and np.isfinite(tech): available+=10; parts["技術指標(10)"]=float(tech); earned+=float(tech)
        entry=x.get("進場參考(收盤參考非即時)"); stop=x.get("停損參考(需人工確認)"); target=x.get("目標1參考")
        if entry and stop and target and entry>stop>0 and target>entry:
            available+=15; risk=(entry-stop)/entry+0.006; reward=(target-entry)/entry-0.006; rr=reward/risk if risk>0 else 0
            val=15 if rr>=2 else 11 if rr>=1.5 else 7 if rr>=1 else 2 if rr>0 else 0
            parts["風險報酬與執行(15)"]=val; earned+=val
        # Partial proxy inputs must never be normalized into a misleading 0-100 score.
        x["代理參考分數(非P_v2)"]=None
        x["代理資料可用權重"]=round(available,1)
        x["代理資料覆蓋率(%)"]=None
        x["代理評分說明"]="已停用部分資料正規化分數；缺少正式制度欄位，不產生百分制代理分"
        x["正式P_v2硬性否決狀態"]="無法判定：必要風險資料未完整"
        x["正式P_v2分類門檻狀態"]="未通過驗證：原始分類門檻所需資料不足"
        x["正式P_v2資格"]="不列入正式合格名單"
        x["P_v2總分(100分)"]=None
        x["P_v2評分狀態"]="未計正式分：缺少必要資料；代理分數僅供研究排序"
        for key,val in parts.items(): x[key]=val
        x["完整P_v2尚缺項目"]=missing
        # Research ranking is separate from an actionable next-session entry gate.
        market_risk = (market.get("above_ma5") is False or market.get("above_ma20") is False
                       or (market.get("return_5d_pct") is not None and market["return_5d_pct"] <= -2))
        x["大盤風險狀態"]="高風險" if market_risk else ("資料不足" if market.get("above_ma5") is None else "未觸發大盤風險")
        close=x.get("收盤"); ma5=x.get("MA5"); ma10=x.get("MA10")
        vol=x.get("量比"); ret=x.get("近3日漲跌(%)")
        trend_ok=all(v is not None and np.isfinite(v) for v in [close,ma5,ma10]) and close>ma5 and ma5>=ma10
        volume_ok=vol is not None and np.isfinite(vol) and vol>=1.0
        not_chasing=ret is not None and np.isfinite(ret) and ret<=5
        x["反彈確認狀態"]="已確認" if trend_ok and volume_ok and not_chasing else "未確認"
        x["隔日風險等級"]="高" if market_risk or (ret is not None and ret<=-7) else ("中" if not trend_ok or not volume_ok else "低")
        x["隔日進場狀態"]="不買" if market_risk or not (trend_ok and volume_ok and not_chasing) else "等待盤中確認"
        x["進場確認條件"]="大盤未觸發風險；收盤>MA5>=MA10；量比>=1；近3日漲幅<=5%；次日盤中確認支撐與量價"
    return results

def backtest_entry_gate(price_frames, market_series=None, cost_pct=0.006):
    # Signal at close t; enter next open. Conservative intraday tie-break: stop first.
    trades=[]
    if market_series is not None:
        ms=pd.to_numeric(market_series,errors="coerce").dropna().sort_index()
        m5=ms.rolling(5).mean(); m20=ms.rolling(20).mean(); mr5=ms.pct_change(5)*100
    else:
        ms=pd.Series(dtype=float); m5=m20=mr5=ms
    for code,d0 in price_frames.items():
        d=frame_for(d0,"")
        if len(d)<80: continue
        c,v=d.Close,d.Volume
        ma5=c.rolling(5).mean(); ma10=c.rolling(10).mean()
        vr=v/v.rolling(5).mean(); ret3=c.pct_change(3)*100
        turnover=(c*v).rolling(5).mean()
        for i in range(60,len(d)-16):
            signal=(c.iloc[i]>ma5.iloc[i]>=ma10.iloc[i] and pd.notna(vr.iloc[i]) and vr.iloc[i]>=1
                and pd.notna(ret3.iloc[i]) and ret3.iloc[i]<=5
                and pd.notna(turnover.iloc[i]) and turnover.iloc[i]>=MIN_TURNOVER)
            if not signal: continue
            day=d.index[i]
            mc=ms.asof(day) if len(ms) else np.nan
            m5v=m5.asof(day) if len(ms) else np.nan
            m20v=m20.asof(day) if len(ms) else np.nan
            mrv=mr5.asof(day) if len(ms) else np.nan
            gate=(pd.notna(mc) and pd.notna(m5v) and pd.notna(m20v) and mc>m5v and mc>m20v and pd.notna(mrv) and mrv>-2)
            entry=float(d.Open.iloc[i+1])
            if not np.isfinite(entry) or entry<=0: continue
            stop=min(float(d.Low.iloc[i]),entry*0.95)
            stop=min(stop,entry*0.97) if stop>=entry else stop
            # Avoid unrealistically wide stops; 5% cap is the defined risk boundary.
            stop=max(stop,entry*0.95)
            for horizon in (3,5,10,15):
                future=d.iloc[i+1:i+1+horizon]
                if len(future)<horizon: continue
                target=entry*1.05
                exit_px=float(future.Close.iloc[-1]); exit_day=future.index[-1]
                exit_reason="期限收盤"
                for _,bar in future.iterrows():
                    if float(bar.Open)<=stop:
                        exit_px=float(bar.Open); exit_day=bar.name; exit_reason="跳空跌破停損"; break
                    hit_stop=float(bar.Low)<=stop
                    hit_target=float(bar.High)>=target
                    if hit_stop:
                        exit_px=stop; exit_day=bar.name; exit_reason="停損"; break
                    if hit_target:
                        exit_px=target; exit_day=bar.name; exit_reason="達5%目標"; break
                net=(exit_px/entry-1-cost_pct)*100
                adverse=(float(future.Low.min())/entry-1)*100
                trades.append({"代號":code,"訊號日":str(day.date()),"進場日":str(d.index[i+1].date()),
                    "持有上限":horizon,"市場閘門":bool(gate),"進場價":round(entry,2),
                    "停損價":round(stop,2),"目標價":round(target,2),"出場日":str(exit_day.date()),
                    "出場原因":exit_reason,"淨報酬(%)":round(net,2),
                    "持有期最低價回撤(%)":round(adverse,2)})
    td=pd.DataFrame(trades)
    def stats(frame):
        if frame.empty: return {"筆數":0,"勝率(%)":None,"平均淨報酬(%)":None,"中位數淨報酬(%)":None,"平均最大不利幅度(%)":None}
        return {"筆數":len(frame),"勝率(%)":round(float((frame["淨報酬(%)"]>0).mean()*100),2),
            "平均淨報酬(%)":round(float(frame["淨報酬(%)"].mean()),2),
            "中位數淨報酬(%)":round(float(frame["淨報酬(%)"].median()),2),
            "平均最大不利幅度(%)":round(float(frame["持有期最低價回撤(%)"].mean()),2)}
    summary={}
    if not td.empty:
        for h in (3,5,10,15):
            part=td[td["持有上限"]==h]
            summary[str(h)+"日"]={"未套用大盤閘門":stats(part),"套用大盤閘門":stats(part[part["市場閘門"]])}
    summary["規則"]="訊號日收盤、次日開盤進場；停損為訊號日低點與5%風險界線中較接近者；目標+5%；同日同時觸及停損/目標採保守停損先；跳空停損按開盤價；成本0.6%。"
    return td,summary


def main():
    now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    stocks=official_universe(); names=dict(zip(stocks.symbol,stocks.name))
    symbols=stocks.symbol.tolist()
    stats={"universe":len(symbols),"downloaded":0,"download_missing":0,
           "liquidity_rejected":0,"condition_rejected":0,"qualified_before_top_n":0}
    results=[]; price_frames={}
    for i in range(0,len(symbols),BATCH):
        batch=symbols[i:i+BATCH]
        print(f"下載 {min(i+BATCH,len(symbols))}/{len(symbols)}")
        found,missing=download_batch(batch)
        stats["downloaded"]+=len(found); stats["download_missing"]+=missing
        for sym,d in found.items():
            price_frames[sym.split(".")[0]]=d
            # d already normalized; evaluate uses the same normalized columns
            result,reason=evaluate(d)
            if result is None:
                stats["condition_rejected"]+=1
                continue
            if result["流動性檢查"]!="通過": stats["liquidity_rejected"]+=1
            if result["技術條件檢查"]!="通過": stats["condition_rejected"]+=1
            result.update({"股票代號":sym.split(".")[0],"股票名稱":names.get(sym,""),
                           "市場":"上市" if sym.endswith(".TW") else "上櫃"})
            results.append(result)
        time.sleep(.25)
    # Exact historical target: only official rows carrying the requested date are accepted.
    target_date = datetime(2026, 12, 23).date()
    official_quote_diag = overlay_target_official_bars(price_frames, stocks, target_date)
    official_quote_count = official_quote_diag["updated_symbols"]
    verified_codes=set(official_quote_diag.get("verified_codes", []))
    # Fail closed: no official bar for the exact target date means the stock is excluded.
    unverified_codes=set(price_frames)-verified_codes
    for code in unverified_codes:
        price_frames.pop(code, None)
    stats["official_verified"]=len(verified_codes)
    stats["official_unverified_excluded"]=len(unverified_codes)
    results=[]
    name_by_code=dict(zip(stocks["code"],stocks["name"]))
    market_by_code=dict(zip(stocks["code"],stocks["market"]))
    for code,d in price_frames.items():
        result,reason=evaluate(d)
        if result is None:
            stats["condition_rejected"]+=1
            continue
        if result["流動性檢查"]!="通過": stats["liquidity_rejected"]+=1
        if result["技術條件檢查"]!="通過": stats["condition_rejected"]+=1
        result.update({"股票代號":code,"股票名稱":name_by_code.get(code,""),
                       "市場":"上市" if market_by_code.get(code)=="twse" else "上櫃"})
        results.append(result)
    index_raw=yf.download("^TWII",period="6mo",interval="1d",auto_adjust=False,progress=False,threads=False,timeout=30)
    if isinstance(index_raw.columns,pd.MultiIndex):
        index_cols=[c for c in index_raw.columns if "Close" in c]
        market_series=index_raw[index_cols[0]] if index_cols else None
    else:
        market_series=index_raw["Close"] if "Close" in index_raw.columns else None
    if isinstance(market_series,pd.DataFrame): market_series=market_series.iloc[:,0]
    bt_rows,bt_summary=backtest_entry_gate(price_frames,market_series)
    bt_rows.to_csv(os.path.join(OUT,"backtest_trades.csv"),index=False,encoding="utf-8-sig")
    raw_extra,extra_diag=fetch_extra_data()
    matched=merge_extra(results,raw_extra)
    market=fetch_market_index()
    score_pv2(results,market)
    stats["qualified_before_top_n"]=len(results)
    cols=["股票代號","股票名稱","市場","初篩狀態","流動性檢查","技術條件檢查","技術條件分數(19分制)","超跌分數","反彈確認分數","P_v2總分(100分)","代理參考分數(非P_v2)","正式P_v2硬性否決狀態","正式P_v2分類門檻狀態","正式P_v2資格","P_v2評分狀態","代理資料可用權重","代理資料覆蓋率(%)","代理評分說明","市場環境代理(15)","月營收代理(15)","外資1/5/10日籌碼代理(20)","價量結構(25)","技術指標(10)","風險報酬與執行(15)","技術反彈分數(10分制)","月營收年增率(%)","EPS資料","外資1日買賣超(張)","外資5日買賣超(張)","外資10日買賣超(張)","外資5日資料筆數","外資10日資料筆數","外資5日狀態","外資10日狀態","外資累計資料日期","投信買賣超(張)","自營商買賣超(張)","融資餘額","融券餘額","重大訊息資料筆數","官方資料對應狀態","完整P_v2尚缺項目","大盤風險狀態","反彈確認狀態","隔日風險等級","隔日進場狀態","進場確認條件","入選原因","資料日期","進場參考(收盤參考非即時)","停損參考(需人工確認)","目標1參考","目標2參考",
          "收盤","MA5","MA10","MA20","BIAS20(%)","RSI6","量比","近3日漲跌(%)","5日均成交額(萬)","20日均成交額(億)"]
    out=pd.DataFrame(results)
    if out.empty:out=pd.DataFrame(columns=cols)
    else:out=out.sort_values(["技術條件分數(19分制)","超跌分數","反彈確認分數"],ascending=[False,False,False],na_position="last").head(TOP_N).reindex(columns=cols)
    twse_t86=extra_diag.get("twse_inst",{})
    tpex_inst=extra_diag.get("tpex_inst",{})
    tpex_margin=extra_diag.get("tpex_margin",{})
    mk=market['above_ma5']; out['大盤站上5日線']=mk
    out.to_csv(os.path.join(OUT,"rebound_candidates.csv"),index=False,encoding="utf-8-sig")
    diag={"generated_at_taipei":now,"sources":{"universe":[TWSE,TPEX],"historical_prices":"Yahoo Finance lookback plus explicitly dated official TWSE/TPEx monthly OHLCV for 2026-12-23"},
          "statistics":stats,"market_above_ma5":mk,
          "backtest_5d_next_open":{"summary":bt_summary,"trade_log":"output/backtest_trades.csv"},
          "market_index":market,"official_daily_quotes":{"updated_symbols":official_quote_count,"feeds":official_quote_diag},
          "entry_gate_policy":{"rule":"market above MA5 and MA20; 5-day index return > -2%; stock close > MA5 >= MA10; volume ratio >=1.0; 3-day return <=5%; otherwise no buy / wait for intraday confirmation","note":"close-only research gate, not a prediction or automatic order"},
          "official_extra_data":{"matched_rows":matched,"feeds":extra_diag},
          
          "data_completeness":{"price_history":"available" if stats["downloaded"] else "unavailable","market_index":"available" if mk is not None else "unavailable","twse_institutional":"available" if twse_t86.get("available") else "unavailable","tpex_institutional":"available" if tpex_inst.get("available") else "unavailable","tpex_margin":"available" if tpex_margin.get("available") else "unavailable","fundamentals":"official revenue/EPS feeds connected; verify per-stock coverage","event_risk":"announcement feed connected; semantic risk classification pending","futures_positioning":"not_yet_integrated"},
          "stock_pool":"data/stock_pool.csv (178 unique codes; whitelist only)",
          "liquidity_rule":"5-day average turnover >= NT$30m",
          "scoring_status":{"maximum_score":100,"weights":{"market_sector":15,"fundamentals_drop_reason":15,"institutional_chips":20,"price_volume":25,"technical":10,"risk_reward_execution":15},"current_status":"正式P_v2總分暫不計算；缺少必要資料及硬性否決證據一律標示無法判定，不列正式合格。另提供代理參考分數供研究排序。"},
          "output_policy":"輸出股池內全部合格標的，不截斷前30檔。",
          "message":"正式P_v2總分暫不計算。隔日進場另設風險閘門，未確認一律不買或等待盤中確認。缺少產業相對強弱、EPS/TTM品質、實際下跌原因、5/10日法人累計、融資融券變化、公告語意風險、期貨籌碼、第一壓力位及硬性否決證據時，一律標示無法判定並排除正式合格名單。代理參考分數僅供研究排序，不能作為買進訊號。"}
    with open(os.path.join(OUT,"scan_diagnostics.json"),"w",encoding="utf-8") as f:json.dump(diag,f,ensure_ascii=False,indent=2)
    print("掃描統計:",json.dumps(stats,ensure_ascii=False))
    print("五日回測摘要:",json.dumps(bt_summary,ensure_ascii=False))
    print(f"符合條件 {len(results)} 檔；動態可用資料評分已寫入CSV。診斷檔 output/scan_diagnostics.json")
    if stats["downloaded"]==0:print("警告：官方股票清單有資料，但Yahoo歷史行情全部未取得。")
    elif not results:print("本次沒有股票通過篩選；請查看診斷統計。")

if __name__=="__main__":main()

# Manual scan trigger: 2026-12-19 user-requested fresh run.