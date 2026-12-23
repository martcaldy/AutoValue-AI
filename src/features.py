"""Stateless features. Run python -m src.features from the project root."""
from datetime import date
import json, math, os
from pathlib import Path
from tempfile import TemporaryDirectory
os.environ.setdefault('POLARS_MAX_THREADS','3')
import polars as p
from src.clean import BODY, ENGINE, DRIVE, GEAR, REG, REASONS

ROOT=Path(__file__).resolve().parents[1]
C=p.col
RAW=("brand","model","made","km","region","city","engine","power","liters",
     "transmission","drive","body","steering","color","generation","restyling")
DERIVED=("vehicle_age","annual_mileage","power_per_liter","listing_year","listing_month",
         "listing_quarter","is_electric","is_hybrid","is_automatic","is_4wd")
MODEL=("brand","model","region","vehicle_age","km","engine","power","liters",
       "transmission","drive","body","steering","generation","restyling",
       "annual_mileage","power_per_liter","listing_year","listing_month")
ANALOGS=("brand","model","made","region","city","km","generation","transmission",
         "drive","body","engine","liters","power","vehicle_condition","date")
SERVICE=("id","row","date","repeat_group","extra_id","seller","vehicle_condition","low_mileage")
RISK=(*REASONS,"new_word","review")
SCHEMA={k:p.String for k in RAW}
SCHEMA.update(made=p.Int16,**{k:p.Float64 for k in ("power","liters","km","generation","restyling")})
MAPS={"engine":ENGINE,"transmission":GEAR,"drive":DRIVE,"body":BODY,
      "steering":{"левый":"left","правый":"right","правый, левый":"ambiguous"}}
REQUIRED={"brand","model","made","region","date","km"}

def transform(frame,*,keep_id=False):
    """Accept normalized fields only. Works on a Polars DataFrame or LazyFrame."""
    keys=["id"] if keep_id else []
    x=frame.select(keys+[C(k).cast(t) for k,t in SCHEMA.items()]+[C("date").cast(p.Date)])
    year=C("date").dt.year()
    age=year-C("made")
    k=C("km")
    e=C("engine")
    cc=C("liters")
    hp=C("power")
    box=C("transmission")
    drive=C("drive")
    return x.with_columns(
        vehicle_age=p.when(age>=0).then(age),
        annual_mileage=p.when((age>0)&(k>=0)).then(k/age),
        power_per_liter=p.when((cc>0)&(hp>0)&e.is_in(["petrol","diesel","gas","gas_petrol","lpg_equipment"])).then(hp/cc),
        listing_year=year,listing_month=C("date").dt.month(),listing_quarter=C("date").dt.quarter(),
        is_electric=p.when(e!="unknown").then(e=="electric"),
        is_hybrid=p.when(e!="unknown").then(e=="hybrid"),
        is_automatic=p.when(~box.is_in(["unknown","reducer"])).then(box=="automatic"),
        is_4wd=p.when(drive!="unknown").then(drive=="4wd")
    ).select(*keys,*RAW,*DERIVED)

def model_matrix(frame):
    """Only this projection is intended for the future estimator."""
    return frame.select(*MODEL)

def manual(payload):
    """A single record from a form. Keep the asking price outside this call."""
    extra=set(payload)-set(RAW)-{"date"}
    if extra or REQUIRED-set(payload):
        raise ValueError(f"Лишние поля {sorted(extra)}, отсутствуют {sorted(REQUIRED-set(payload))}")
    day=payload["date"]
    if isinstance(day,str):
        day=date.fromisoformat(day)
    if type(day) is not date:
        raise ValueError("Укажите дату оценки")
    item={}
    for key,typ in SCHEMA.items():
        value=payload.get(key)
        if typ==p.String:
            if value is not None and not isinstance(value,str):
                raise ValueError(key)
            value=" ".join((value or "").split()) or None
            if key in REQUIRED and not value:
                raise ValueError(key)
            if key in MAPS:
                mapping=MAPS[key]
                value=mapping.get(value,value or "unknown")
                if value not in {*mapping.values(),"unknown"} and not (key=="body" and value=="ambiguous"):
                    raise ValueError(key)
            if key=="brand":
                value={"лада":"lada","аурус":"aurus"}.get(value.lower(),value.lower().replace(" ","_"))
            if key=="region":
                value=REG.get(value,value)
            if key=="color" and value:
                value=value.lower()
        elif value is not None:
            if type(value) not in (float,int) or not math.isfinite(value) or value<0:
                raise ValueError(key)
            if key=="power" and value==0:
                raise ValueError(key)
        item[key]=value
    if type(item["made"]) is not int or not 1886<=item["made"]<=day.year:
        raise ValueError("Проверьте год выпуска")
    if item["liters"]==0 and item["engine"]!="electric":
        raise ValueError("Проверьте объём двигателя")
    return transform(p.DataFrame([{**item,"date":day}],schema={**SCHEMA,"date":p.Date}))

def run():
    out=ROOT/"data/processed"
    docs=ROOT/"docs/reports/features"
    for folder in [out,docs]:
        folder.mkdir(exist_ok=True,parents=True)
    files=[ROOT/"data/interim"/(s+".parquet") for s in ["normalized","suspicious"]]
    src=p.scan_parquet(files)
    assert not set(MODEL).intersection((*SERVICE,*RISK,"price"))
    assert set(src.collect_schema())==set(RAW)|set(SERVICE)|set(RISK)|{"price"}
    with TemporaryDirectory(dir=out) as folder:
        tmp=Path(folder)/"features.parquet"
        # Keep id as join key in storage, but never in model_matrix.
        raw=src.select("id","date",*RAW)
        frame=transform(raw,keep_id=True)
        frame.sink_parquet(tmp,compression="zstd",row_group_size=65536)
        saved=p.scan_parquet(tmp)
        assert saved.collect_schema().names()==["id",*RAW,*DERIVED]
        ids=saved.select("id").collect()["id"]
        assert len(ids)==ids.n_unique()==3979541 and ids.null_count()==0
        assert ids.sort().equals(src.select("id").collect()["id"].sort())
        stats=saved.select(p.all().null_count()).collect().row(0,named=True)
        bad=saved.select(p.selectors.float().is_finite().not_().sum()).collect().row(0)
        assert not any(bad)
        assert not saved.select((C("vehicle_age")<0).any()).collect().item()
        assert saved.select(C("vehicle_age").is_null().sum()).collect().item()==src.select(
            ((C("date").dt.year()<C("made"))|C("made").is_null()).sum()).collect().item()
        sample=p.read_parquet(files[0],columns=["id","date",*RAW],n_rows=100)
        actual=saved.filter(C("id").is_in(sample["id"].to_list())).collect().sort("id")
        for row,stored in zip(sample.sort("id").to_dicts(),actual.to_dicts(),strict=True):
            assert row.pop("id")==stored.pop("id")
            assert manual(row).row(0,named=True)==stored
        contract=dict(version="7.3",target="price",join_key="id",raw=RAW,derived=DERIVED,
                      model=MODEL,analogs=ANALOGS,risk=RISK,service=SERVICE,
                      candidates=[k for k in RAW+DERIVED if k not in MODEL],
                      dtypes={k:str(v) for k,v in saved.collect_schema().items()})
        tmp.replace(out/tmp.name)
    (ROOT/"config/features.json").write_text(json.dumps(contract,indent=2),encoding="utf8")
    summary=dict(rows=len(ids),bytes=(out/"features.parquet").stat().st_size,
                 nulls=stats,parity_records=len(sample))
    (docs/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(summary)
if __name__=="__main__":
    run()

