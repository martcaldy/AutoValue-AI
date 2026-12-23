"""Task 7.2. Run python -m src.clean from the repository root."""
import os
os.environ.setdefault("POLARS_MAX_THREADS","3")
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import ExitStack
import hashlib,json
import polars as p
import pyarrow.parquet as pq
from src.quality import flags
C=p.col
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/drom_archive_2007-2025_full_27-07-2025.csv'
SHA="f4b8d4fbb08aa90cfdad59125b146cd34a7ce94de863112816cfddbc6a970e45"
OUT=ROOT/'data/interim'
REPORT=ROOT/'docs/reports/clean'
KEY=["brand","model","made","city","km","color","power","liters","engine",
     "transmission","drive","body","generation"]
BODY={"седан":"sedan","джип/suv 5 дв.":"suv_5","джип/suv 3 дв.":"suv_3",
"хэтчбек":"hatchback","хэтчбек 5 дв.":"hatchback_5","хэтчбек 3 дв.":"hatchback_3",
"универсал":"wagon","пикап":"pickup","минивэн":"minivan","лифтбек":"liftback",
"купе":"coupe","открытый":"open","открытый кузов":"open","автобус":"bus",
"бортовой грузовик":"truck","цельнометаллический фургон":"van"}
ENGINE={"бензин":"petrol","дизель":"diesel","электро":"electric","газ":"gas",
        "газ/бензин":"gas_petrol","ГБО":"lpg_equipment","гибрид":"hybrid"}
GEAR={"АКПП":"automatic","МКПП":"manual","CVT":"cvt","РКПП":"robot","редуктор":"reducer"}
DRIVE={"передний":"front","задний":"rear","4WD":"4wd"}
REG={"Екатеринбург":"Свердловская область","Новосибирск":"Новосибирская область","Казань":"Республика Татарстан"}
REASONS=["bad_age","missing_km","suspect_km","price_flag","engine_flag",
         "commercial","repair","docs","accident","parts","order","missing_identity"]

def normalize(raw):
    dt=C("Дата размещения объявления").str.to_date("%Y-%m-%d")
    raw=raw.filter(dt.is_between(p.date(2023,1,1),p.date(2025,5,31)) &
                   ~C("Макро-регион").is_in(["Беларусь","Казахстан"]))
    def txt(s): return C(s).str.strip_chars().str.replace_all(r"\s+"," ").replace("",None)
    def num(s): return C(s).cast(p.Float64,strict=False).fill_nan(None)
    def cat(s,m): return txt(s).replace_strict(m,default="unknown")
    owner=txt("Владелец")
    prefix=txt("Метка").str.replace_all("_"," ").replace({"lada":"лада","aurus":"аурус"})
    name=txt("Название машины")
    d=raw.select(C("row"),id=C("Ссылка").str.extract(r"/(\d+)\.html").cast(p.UInt64),
        date=dt,brand=txt("Метка"),model=p.when(name.str.to_lowercase().str.starts_with(prefix+" "))
            .then(name.str.slice(prefix.str.len_chars()+1)),
        made=num("Год").cast(p.Int16,strict=False),price=num("Цена"),km=num("Пробег"),
        region=txt("Регион").replace(REG),city=txt("Город"),
        engine=cat("Тип двигателя",ENGINE),power=num("Мощность"),liters=num("Объем двигателя"),
        transmission=cat("Коробка передач",GEAR),drive=cat("Привод",DRIVE),
        body=p.when(txt("Тип кузова").str.contains("//")).then(p.lit("ambiguous")).otherwise(cat("Тип кузова",BODY)),
        steering=cat("Руль",{"левый":"left","правый":"right","правый, левый":"ambiguous"}),
        color=txt("Цвет").str.to_lowercase(),generation=num("Поколение"),restyling=num("Рестайлинг"),
        seller=p.when(owner.str.starts_with("Частное лицо")).then(p.lit("private"))
        .when(owner.str.starts_with("Собственник")).then(p.lit("owner"))
        .when(owner.str.starts_with("Фирма")).then(p.lit("firm")).otherwise(p.lit("unknown")),
        vehicle_condition=p.lit("unknown"),**flags())
    age=C("date").dt.year()-C("made")
    k=C("km")
    d=d.with_columns(
        bad_age=(~age.is_between(0,40)).fill_null(True),
        missing_km=k.is_null(),
        suspect_km=((~k.is_between(0,1_000_000))|((age>=1)&(k>age*100000))|
                    ((age>10)&(k<=1000))|((age>=2)&(k==0))).fill_null(False),
        low_mileage=(age.is_between(0,1)&k.is_between(0,100)).fill_null(False),
        price_flag=(~C("price").is_between(50000,30000000)).fill_null(True),
        engine_flag=((C("power")<=0)|(C("liters")>10)|(C("liters")<0)|
                     ((C("liters")==0)&(C("engine")!="electric"))).fill_null(False),
        commercial=C("body").is_in(["bus","truck","van"]),
        missing_identity=p.any_horizontal([C(c).is_null() for c in ["brand","model","city","region"]]))
    return d.with_columns(review=p.any_horizontal(REASONS))

def duplicates(d):
    s=d.sort("id","date","row")
    return s.filter(C("id")==C("id").shift()).select("row")

def classify_pairs(d):
    # Verify each field, not just the preliminary hash.
    s=d.sort(KEY+["date","id"])
    link=(p.all_horizontal([C(k)==C(k).shift() for k in KEY]) &
          (C("date").diff().dt.total_days()<=30)&(C("id")!=C("id").shift())).fill_null(False)
    return (s.with_columns(link.alias("link"))
        .with_columns(p.when(~C("link")).then(C("row")).forward_fill().alias("repeat_group"))
        .filter(C("link")|C("link").shift(-1).fill_null(False)).select("row","repeat_group","link"))

def digest():
    with RAW.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def write_batches(parts,path):
    with ExitStack() as stack:
        writer=None
        for d in parts:
            table=d.to_arrow()
            if writer is None:
                writer=stack.enter_context(pq.ParquetWriter(path,table.schema,compression="zstd"))
            writer.write_table(table)

def chunks():
    reader=p.read_csv_batched(RAW,infer_schema_length=0,n_threads=3,batch_size=40000)
    offset=0
    while batch:=reader.next_batches(1):
        raw=batch[0]
        d=normalize(raw.with_row_index("row",offset=offset))
        offset+=len(raw)
        if len(d): yield d
    assert offset==12147688

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    REPORT.mkdir(exist_ok=True,parents=True)
    names=["normalized","suspicious","duplicates"]
    assert digest()==SHA
    with TemporaryDirectory(dir=OUT) as temp:
        tmp=Path(temp)
        stage=tmp/"stage.parquet"
        write_batches(chunks(),stage)
        scan=p.scan_parquet(stage)
        base=scan.select("row","id","date").collect(engine="streaming")
        assert len(base)==3979541 and not base["id"].null_count()
        extras=duplicates(base)
        n=base["id"].n_unique()
        del base
        print("Rows",n,flush=True)
        good=p.all_horizontal([C(k).is_not_null() for k in KEY]) & (C("km")>0)
        for key in ["body","drive","engine","transmission"]:
            good=good & ~C(key).is_in(["ambiguous","unknown"])
        hashes=(scan.filter(good).select("row",p.struct(KEY).hash(seed=42).alias("fp"))
                .collect(engine="streaming").join(extras,on="row",how="anti"))
        hits=hashes.filter(C("fp").is_duplicated()).select("row")
        del hashes
        cand=scan.select("row","date","id",*KEY).join(hits.lazy(),on="row",how="semi").collect(engine="streaming")
        groups=classify_pairs(cand)
        del cand,hits
        print("Repeat candidates",len(groups),flush=True)
        with ExitStack() as stack:
            writers={}
            for batch in pq.ParquetFile(stage).iter_batches(batch_size=80000):
                d=(p.from_arrow(batch).join(groups.drop("link"),on="row",how="left")
                    .join(extras.with_columns(extra_id=p.lit(True)),on="row",how="left")
                    .with_columns(C("extra_id").fill_null(False)))
                masks=[~C("review")&~C("extra_id"),C("review")&~C("extra_id"),
                       C("extra_id")|C("repeat_group").is_not_null()]
                for name,mask in zip(names,masks):
                    t=d.filter(mask).to_arrow()
                    if name not in writers:
                        writers[name]=stack.enter_context(pq.ParquetWriter(tmp/(name+".parquet"),t.schema,compression="zstd"))
                    if len(t): writers[name].write_table(t)
        def read(name): return p.scan_parquet(tmp/(name+".parquet"))
        master=p.concat([read(k) for k in names[:2]])
        ids=master.select("id").collect(engine="streaming")["id"]
        assert len(ids)==ids.n_unique()==n
        assert n+len(extras)==3979541
        counts={k:pq.ParquetFile(tmp/(k+".parquet")).metadata.num_rows for k in names}
        assert counts["duplicates"]==len(groups)+len(extras)
        def totals(s):
            return s.select([C(c).sum() for c in REASONS+["review","low_mileage","new_word","extra_id"]]+
                [(C("km")==0).sum().alias("zero"),C("km").is_null().sum().alias("null_km"),
                 C("model").null_count().alias("unknown_model")]).collect(engine="streaming").row(0,named=True)
        stats={k:totals(read(k)) for k in names}
        assert stats["normalized"]["review"]==0 and stats["suspicious"]["review"]==counts["suspicious"]
        assert stats["duplicates"]["extra_id"]==len(extras)
        assert digest()==SHA
        report=dict(input_rows=3979541,sha256=SHA,counts=counts,extra_id=len(extras),
                    groups=groups["repeat_group"].n_unique(),pairs=groups["link"].sum(),stats=stats)
        for k in names: (tmp/(k+".parquet")).replace(OUT/(k+".parquet"))
        (REPORT/"counts.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        print(report)

if __name__=="__main__":
    run()

