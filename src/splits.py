"""Reproducible temporal ID partitions. Run python -m src.splits."""
from datetime import date
from pathlib import Path
import hashlib, json, os, sys
from tempfile import TemporaryDirectory
os.environ.setdefault("POLARS_MAX_THREADS","3")
import polars as p
from src.features import MODEL, model_matrix

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"
DIR=DATA/"processed/splits"
FEATURES=DATA/"processed/features.parquet"
INPUT=[DATA/"interim"/(k+".parquet") for k in ("normalized","suspicious")]
C=p.col
SEED=42
AB=3200
SIZES=(5000,30000,100000)
FLAGS=("bad_age","missing_km","suspect_km","engine_flag","commercial","repair","docs",
       "accident","parts","order","missing_identity")
WINDOWS={"train_initial":("2023-01-01","2023-09-30"),
         "reference":("2023-10-01","2023-12-31"),
         "control":("2023-10-01","2023-12-31"),
         "current":("2024-01-01","2024-12-31"),
         "validation":("2025-01-01","2025-02-28"),
         "calibration":("2025-03-01","2025-03-31"),
         "catalog":("2025-04-01","2025-04-30"),
         "ab_test":("2025-05-01","2025-05-31")}
AUDIT=("repeat","quality","unused_may")
PARENTS=("train_initial","current")

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def source():
    return p.scan_parquet(INPUT).select("id","row","date","repeat_group",*FLAGS).collect(engine="streaming")

def window(k):
    lo,hi=WINDOWS[k]
    return C("date").is_between(date.fromisoformat(lo),date.fromisoformat(hi))

def classify(x,ab_size=AB):
    # Keep even group zero. The group namespace uses the original CSV row number.
    x=x.select("id","date",p.coalesce("repeat_group","row").alias("group"),
               p.any_horizontal([C(f).fill_null(True) for f in FLAGS]).alias("reject"))
    require(not any(x.select("date","id","group").null_count().row(0)),"Missing key")
    x=x.sort("date","id").with_columns(
        p.when(~C("group").is_first_distinct()).then(p.lit("repeat"))
        .when(C("reject")).then(p.lit("quality"))
        .when(window("train_initial")).then(p.lit("train_initial"))
        .when(window("reference")).then(p.lit("reference"))
        .when(window("current")).then(p.lit("current"))
        .when(window("validation")).then(p.lit("validation"))
        .when(window("calibration")).then(p.lit("calibration"))
        .when(window("catalog")).then(p.lit("catalog"))
        .when(window("ab_test")).then(p.lit("unused_may")).alias("role")
    ).drop("reject")
    require(x["role"].null_count()==0,"Outside time windows")
    def ranked(role):
        return x.filter(C("role")==role).select("id","date").with_columns(
            C("id").cast(p.UInt64).hash(seed=SEED).alias("score"))
    may=ranked("unused_may").sort("score","id")
    require(len(may)>=ab_size,"Insufficient A/B reserve")
    control=ranked("reference").sort("date","score","id")["id"][1::2]
    return x.with_columns(p.when(C("id").is_in(control.implode())).then(p.lit("control"))
        .when(C("id").is_in(may["id"].head(ab_size).implode())).then(p.lit("ab_test"))
        .otherwise(C("role")).alias("role"))

def check_roles(x,n=AB):
    require(x["id"].n_unique()==len(x),"Repeated ID")
    used=x.filter(C("role").is_in(list(WINDOWS)))
    require(used["group"].n_unique()==len(used),"Repeated group")
    counts=dict(x.group_by("role").len().rows())
    require(set(WINDOWS)<=set(counts)<=set(WINDOWS)|set(AUDIT),"Missing/invalid role")
    require(counts["ab_test"]==n,"Bad reserve size")
    require(abs(counts["control"]-counts["reference"])<=1,"Uneven control")
    for k in WINDOWS:
        require(x.filter((C("role")==k)&~window(k)).is_empty(),k+" out of window")

def subsets(x,sizes=SIZES):
    # Systematic sampling from month, brand and region order. Add only unused IDs.
    z=x.with_columns(C("date").dt.truncate("1mo").alias("month"),
        C("id").cast(p.UInt64).hash(seed=SEED).alias("score")).sort("month","brand","region","score","id")
    selected=x.select("id","date").head(0)
    for size in sizes:
        delta=size-len(selected)
        require(0<delta<=len(z),"Bad subset size")
        idx=[(2*i+1)*len(z)//(2*delta) for i in range(delta)]
        part=z[idx].select("id","date")
        selected=p.concat([selected,part]).sort("date","id")
        yield selected
        z=z.join(part,on="id",how="anti",maintain_order="left")

def load_features(role,size=None):
    """Only pre-experiment inputs. Returns keys separately from model features."""
    require(role in WINDOWS and role!="ab_test","Unavailable role")
    if size is not None:
        require(role in PARENTS and size in SIZES,"Unknown sample")
        role=f"{role}_{size}"
    path=DIR/(role+".parquet")
    manifest=json.loads((DIR/"data_manifest.json").read_text(encoding="utf8"))
    require(sha(path)==manifest["files"][role]["sha256"],"Split changed")
    require(sha(FEATURES)==manifest["inputs"]["data/processed/features.parquet"],"Features changed")
    keys=p.read_parquet(path)
    z=keys.lazy().join(p.scan_parquet(FEATURES).select("id",*MODEL),on="id",how="inner",
        maintain_order="left").collect(engine="streaming")
    require(keys["id"].equals(z["id"]),"Feature join mismatch")
    return keys,model_matrix(z)

def build(folder):
    x=classify(source())
    check_roles(x)
    manifest=dict(version="7.4.1",seed=SEED,polars=p.__version__,python=sys.version.split()[0],
        windows=WINDOWS,rejection_flags=FLAGS,source_rows=len(x),ab_size=AB,
        inputs={f.relative_to(ROOT).as_posix():sha(f) for f in
                [*INPUT,FEATURES,ROOT/"config/features.json",Path(__file__).resolve()]},files={})
    def save(z,k,parent=None):
        path=folder/(k+".parquet")
        z.write_parquet(path,compression="zstd")
        manifest["files"][k]=dict(rows=len(z),start=str(z["date"].min()),end=str(z["date"].max()),
            sha256=sha(path),parent=parent,kind="subset" if parent else ("audit" if k in AUDIT else "role"))
    for k in (*WINDOWS,*AUDIT):
        z=x.filter(C("role")==k).select("id","date")
        save(z,k)
        if k in PARENTS:
            j=z.lazy().join(p.scan_parquet(FEATURES).select("id","brand","region"),on="id").collect(engine="streaming")
            require(len(j)==len(z),"Join mismatch")
            for small in subsets(j): save(small,f"{k}_{len(small)}",k)
            del j
    (folder/"data_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")

def verify(folder=DIR):
    m=json.loads((folder/"data_manifest.json").read_text(encoding="utf8"))
    for f,h in m["inputs"].items(): require(sha(ROOT/f)==h,f+" changed")
    require(m["source_rows"]==3979541 and m["ab_size"]==AB,"Source changed")
    def read(k):
        f=folder/(k+".parquet")
        info=m["files"][k]
        require(sha(f)==info["sha256"],"Bad checksum "+k)
        z=p.read_parquet(f)
        require(z.columns==["id","date"] and len(z)==info["rows"],"Bad keys "+k)
        require(z["date"].is_sorted() and z["id"].n_unique()==len(z),"Bad order or duplicates")
        return z
    ids=p.concat([read(k).with_columns(role=p.lit(k)) for k in (*WINDOWS,*AUDIT)])
    require(len(ids)==m["source_rows"],"Accounting error")
    truth=classify(source())
    require(ids.sort("id").equals(truth.select(ids.columns).sort("id")),"ID, date or role mismatch")
    check_roles(truth)
    for k in PARENTS:
        prev=read(k)
        for size in reversed(SIZES):
            z=read(f"{k}_{size}")
            require(len(z)==size and z.join(prev,on=["date","id"],how="anti").is_empty(),"Subset overlap error")
            prev=z
    print({k:v["rows"] for k,v in m["files"].items()})

def run():
    if (DIR/"data_manifest.json").exists():
        verify()
        return
    require(not DIR.exists(),"Unexpected split directory")
    with TemporaryDirectory(dir=DIR.parent) as td:
        temp=Path(td)/"splits"
        temp.mkdir()
        build(temp)
        verify(temp)
        temp.rename(DIR)

if __name__=="__main__":
    run()

