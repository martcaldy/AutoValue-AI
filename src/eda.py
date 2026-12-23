"""Aggregate-only profile of the Drom export. Run from the project root."""
import os
os.environ.setdefault("POLARS_MAX_THREADS","3")
from pathlib import Path
import polars as pl
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"docs/reports/eda"
C=pl.col

def compact(df):
    num=lambda key:C(key).cast(pl.Float64,strict=False)
    url=C("Ссылка")
    date=C("Дата размещения объявления").str.to_date("%Y-%m-%d",strict=False)
    d=df.select(
        (~C("Макро-регион").is_in(["Беларусь","Казахстан"])).alias("ru"),
        date.alias("date"),num("Год").cast(pl.Int16,strict=False).alias("made"),
        num("Цена").alias("price"),num("Пробег").cast(pl.Float32).alias("km"),
        url.str.extract(r"/(\d+)\.html").cast(pl.UInt64,strict=False).alias("id"),
        url.str.contains(r"^https?://auto\.drom\.ru/").fill_null(False).alias("auto"),
        url.str.extract(r"/([^/]+)/[^/]+/\d+\.html").cast(pl.Categorical).alias("brand"),
        C("Название машины").cast(pl.Categorical).alias("model"),
        C("Регион").replace({"Екатеринбург":"Свердловская область","Новосибирск":"Новосибирская область","Казань":"Республика Татарстан"}).cast(pl.Categorical).alias("region"),
        C("Регион").is_in(["Свердловская область","Екатеринбург"]).fill_null(False).alias("sv"),
        (C("Город")=="Екатеринбург").fill_null(False).alias("ekb"),
        (num("Объем двигателя")>10).alias("engine_flag")
    ).with_columns(year=C("date").dt.year().cast(pl.Int16),
                   age=(C("date").dt.year()-C("made")).cast(pl.Int16))
    return d.with_columns(ok=(C("ru") & C("auto") & C("id").is_not_null() &
        C("age").is_between(0,40) & C("price").is_between(50000,30000000) &
        C("km").is_between(1,1000000) & C("region").is_not_null() &
        C("model").is_not_null()).fill_null(False))

def stats(d,k):
    return d.group_by(k).agg(pl.len().alias("rows"),C("price").count().alias("priced"),
        C("price").mean().round(0).alias("mean_rub"),
        C("price").median().alias("median_rub")).sort("rows",descending=True)

def save(d,name):
    d.write_csv(OUT/(name+".csv"),include_bom=True)

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    reader=pl.read_csv_batched(ROOT/"data/raw/drom_archive_2007-2025_full_27-07-2025.csv",
        infer_schema_length=0,batch_size=40000,n_threads=3)
    miss=Counter()
    frames=[]
    n=0
    while batches:=reader.next_batches(1):
        raw=batches[0]
        miss.update(raw.null_count().row(0,named=True))
        frames.append(compact(raw))
        n+=len(raw)
        if len(frames)%50==0: print(n,flush=True)
    d=pl.concat(frames)
    del frames,raw
    fields=[]
    for i,(key,v) in enumerate(miss.items()):
        kind="date" if i==3 else "number" if i in (1,4,5,6,7,9,12,14,15) else "text"
        fields.append(dict(field=key,read_as="String",analysis_type=kind,missing=v,pct=round(v*100/n,3)))
    save(pl.DataFrame(fields),"fields")
    assert stats(d,"year")["rows"].sum()==n
    for name,flag in [("archive",None),("oblast","sv"),("ekb","ekb")]:
        x=d if not flag else d.filter(C(flag))
        save(stats(x,"year").sort("year"),name)
    save(stats(d,"region"),"regions_raw")
    assert not d.filter(C("ekb") & ~C("sv")).height
    save(stats(d.filter(C("ru")),"year").sort("year"),"ru_all")
    ids=d["id"].drop_nulls()
    p=d["price"]
    k=d["km"]
    info=dict(ru=d["ru"].sum(),rows=n,start=str(d["date"].min()),end=str(d["date"].max()),
        missing_date=d["date"].null_count(),missing_id=n-len(ids),
        duplicate_id_excess=len(ids)-ids.n_unique(),not_auto=n-d["auto"].sum(),
        low_price=(p<50000).sum(),high_price=(p>30000000).sum(),
        min_price=p.min(),max_price=p.max(),max_km=k.max(),km_zero=(k==0).sum(),
        km_over=(k>1000000).sum(),future=(d["age"]<0).sum(),
        large_engine=d["engine_flag"].sum(),oblast=d["sv"].sum(),ekb=d["ekb"].sum(),
        eligible=d["ok"].sum(),mean=p.mean(),median=p.median())
    del ids,p,k
    save(pl.DataFrame([info]),"summary")
    print(info,flush=True)
    d=d.filter(C("ok") & (C("year")>=2023)).select("date","year","id","sv","ekb","price","region","brand","model","km","age")
    d=d.unique("id",keep="first",maintain_order=True)
    save(d.group_by(C("date").dt.truncate("1mo").alias("month")).agg(
        pl.len().alias("rows"),C("sv").sum().alias("oblast"),C("ekb").sum().alias("ekb")
        ).sort("month"),"months")
    d=d.filter(C("date")<pl.date(2025,6,1))
    for name,flag in [("recent",None),("sv_recent","sv"),("city_recent","ekb")]:
        x=d if not flag else d.filter(C(flag))
        save(stats(x,"year").sort("year"),name)
        save(stats(x.with_columns(pl.lit(name).alias("area")),"area"),name+"_total")
    for key in ("brand","model","region","age"):
        save(stats(d,key),key)
    save(stats(d.with_columns(km_from=(C("km")//50000*50000).cast(pl.Int32)),"km_from"),"km")
    save(stats(d.filter(C("sv")),"model"),"oblast_models")
    save(stats(d.filter(C("ekb")),"model"),"city_models")
    print("recent unique",len(d),flush=True)

if __name__=="__main__":
    with pl.StringCache():
        run()

