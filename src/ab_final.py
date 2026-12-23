"""Final analysis for the frozen car-ab-v1 protocol."""
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import norm, fisher_exact
from src.splits import ROOT, require, sha

OUT = ROOT / "docs/reports/ab_final"
RESULT = OUT / "result.json"
CLOSURE = "aebd1b40c5aeaac3586f4a5354ae0088da1418602d9f114012e6224bbd33ac92"


def wilson(rate, n):
    z = norm.ppf(.975)
    denom = 1 + z*z/n
    center = (rate + z*z/(2*n))/denom
    half = z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/denom
    return center-half, center+half


def compare(a,b,n):
    require(n>0 and 0<=a<=n and 0<=b<=n, "invalid counts")
    pa,pb = a/n,b/n
    delta = pb-pa
    la,ua = wilson(pa,n)
    lb,ub = wilson(pb,n)
    pool = (a+b)/(2*n)
    smallest = min(a+b,2*n-a-b)/2
    if smallest<5:
        method,z = "fisher",None
        p = fisher_exact([[a,n-a],[b,n-b]],alternative="two-sided")[1]
    else:
        method = "z"
        z = delta/math.sqrt(pool*(1-pool)*2/n)
        p = 2*norm.sf(abs(z))
    return dict(method=method,z=z,p=float(p),min_expected=smallest,
                delta=delta,relative=delta/pa if pa else None,
                low=delta-math.hypot(pb-lb,ua-pa),
                high=delta+math.hypot(ub-pb,pa-la),
                decision="PROMOTE_B" if delta>0 and p<.05 else "KEEP_A")


def arrays(y,x):
    y,x = np.asarray(y,float),np.asarray(x,float)
    require(y.ndim==1 and y.shape==x.shape and y.size>0 and
            all(np.all(np.isfinite(v) & (v>0)) for v in (y,x)), "invalid prices")
    return y,x


def metrics(y,x):
    y,x = arrays(y,x)
    err = abs(y-x)
    hits = int((err<=.15*y).sum())
    return dict(n=len(y),hits=hits,rate=hits/len(y),mae=float(err.mean()),
                rmse=float(np.sqrt(np.mean(err**2))),medape=float(100*np.median(err/y)))


def verify_prices(y,logged,fresh):
    y,x = arrays(y,logged)
    _,f = arrays(y,fresh)
    maximum = float(abs(f-x).max())
    require(maximum<=.01 and np.array_equal(abs(y-x)<=.15*y,abs(y-f)<=.15*y),
            "recomputed forecasts disagree")
    return maximum


def segments(names,arms,errors):
    grouped = {}
    for name,arm,e in zip(names,arms,errors,strict=True):
        grouped.setdefault(str(name or "Не указано"),{"A":[],"B":[]})[arm].append(e)
    result = []
    for name,groups in grouped.items():
        item = {"name":name}
        for a,v in groups.items():
            item[a] = dict(n=len(v),mae=float(np.mean(v)) if v else None)
        result.append(item)
    return sorted(result,key=lambda r:(-r["A"]["n"]-r["B"]["n"],r["name"]))


def save_once(path,data):
    text = json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf8") as stream:
        stream.write(text)


def snapshot(replay,rows,labels,closed):
    with TemporaryDirectory() as tmp:
        copy = Path(tmp)/"snapshot.sqlite"
        with closing(sqlite3.connect(replay.DB.as_uri()+"?mode=ro",uri=True)) as src, \
                closing(sqlite3.connect(copy)) as dest:
            src.backup(dest)
            require(dest.execute("pragma integrity_check").fetchall()==[("ok",)]
                    and not dest.execute("pragma foreign_key_check").fetchall(),"SQLite integrity")
        audit = replay.audit(copy,rows,labels)
        require(all(closed[k]==v for k,v in audit.items()),"sealed log mismatch")
        with closing(sqlite3.connect(copy)) as db:
            require(db.execute("select * from series").fetchall()==[
                (replay.EXP,50,replay.encode(replay.PAIR))],"series mismatch")
            obs = db.execute("""select p.arm,p.price_rub,p.created_at,f.created_at
                from predictions p join assignments a using(experiment_id,user_id)
                join feedback f using(experiment_id,request_id) order by a.position""").fetchall()
            require(max(v[2] for v in obs)<min(v[3] for v in obs),"early feedback")
            return np.array([v[0] for v in obs]),np.array([v[1] for v in obs])


def check():
    import polars as pl
    from threadpoolctl import threadpool_limits
    from pycaret.regression import RegressionExperiment
    from src import ab_replay as replay
    from src.plan_ab import verify_plan
    from src.pycaret_compare import forecast
    plan,digest = verify_plan()
    require(digest==replay.PLAN and sha(replay.REPORT)==CLOSURE,"changed plan or closure")
    closed = json.loads(replay.REPORT.read_text("utf8"))
    require(closed["plan_sha256"]==digest and closed["models"]==plan["models"]
            and closed["status"]=="COLLECTED" and closed["counts"]=={"A":1600,"B":1600}
            and closed["labels"]==3200 and closed["experiment_id"]==plan["experiment_id"],
            "incomplete experiment")
    models = replay.registry(plan)
    keys,rows,schema = replay.cohort()
    labels = replay.targets(keys)
    arms,x = snapshot(replay,rows,labels,closed)
    y = np.array([r["actual_price"] for r in labels])
    frame = pl.DataFrame([r["features"] for r in rows],schema=schema).to_pandas()
    diff = {}
    with threadpool_limits(limits=1):
        for arm,model in models.items():
            mask = arms==arm
            require(mask.sum()==1600,"wrong arm size")
            fresh = forecast(RegressionExperiment(),model,frame.loc[mask].reset_index(drop=True))
            diff[arm] = verify_prices(y[mask],x[mask],fresh)
    replay.registry(plan,False)
    print("Verified 3200 forecasts, maximum differences:",diff)
    return plan,closed,arms,x,y,frame,diff


def main():
    from src.car_api import now
    require(not RESULT.exists(),"Already analysed. Open report.html.")
    plan,closed,arms,x,y,frame,diff = check()
    groups = {k:metrics(y[arms==k],x[arms==k]) for k in "AB"}
    test = compare(groups["A"]["hits"],groups["B"]["hits"],1600)
    cuts = {k:segments(frame[k],arms,abs(y-x)) for k in ("brand","region")}
    result = dict(experiment_id=plan["experiment_id"],protocol=plan["protocol"],
                  plan_sha256=closed["plan_sha256"],closure_sha256=CLOSURE,
                  records_sha256=closed["records_sha256"],models=plan["models"],
                  verified_max_diff_rub=diff,created_at=now(),groups=groups,test=test,
                  segments=cuts,stage_change_performed=False)
    save_once(RESULT,result)
    print(groups,test)


if __name__=="__main__":
    main()
