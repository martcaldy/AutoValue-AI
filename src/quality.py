"""Read-only quality profile. All exports are aggregates."""
import os
os.environ.setdefault("POLARS_MAX_THREADS","3")
from pathlib import Path
import polars as p
C=p.col
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/reports/quality'
def mileage():
    k=C('km')
    return (p.when(k.is_null()).then(0).when(k<0).then(1).when(k==0).then(2)
            .when(k<=100).then(3).when(k<=500).then(4).when(k<=1000).then(5).otherwise(6))

def flags():
    patterns=dict(repair="требуется ремонт|не на ходу",docs="документ|запрет|ограничени|нет птс",
        accident=r"\bдтп\b|авари|битый|битая|поврежд",parts="на запчасти|на разбор",
        order=r"под\s*заказ",new_word=r"\bновый\b|\bбез пробега\b")
    return {k:C("Особые отметки").fill_null("").str.contains("(?i)"+v) for k,v in patterns.items()}

def pairs(d):
    s=d.sort("key","day","id")
    return s.select(((C("key")==C("key").shift()) & (C("day").diff()<=30) &
                     (C("id")!=C("id").shift())).sum()).item()

def save(d,f):
    d.write_csv(OUT/(f+".csv"),include_bom=True)

def group(d,keys):
    return d.group_by(keys).agg(p.len().alias("rows"),C("price").median().alias("median"),
        C("repair").sum(),C("docs").sum(),(C("seller")=="firm").sum().alias("firms")).sort(keys)

def project(raw):
    def num(c): return C(c).cast(p.Float64,strict=False)
    owner=C("Владелец").fill_null("")
    dt=C("Дата размещения объявления").str.to_date("%Y-%m-%d")
    keys=["Название машины","Год","Город","Пробег","Цвет","Мощность","Объем двигателя",
          "Тип двигателя","Коробка передач","Привод","Тип кузова","Поколение"]
    return raw.select(day=dt.cast(p.Int32),year=dt.dt.year(),age=dt.dt.year()-num("Год"),
        km=num("Пробег"),price=num("Цена"),state=C("Состояние").is_not_null(),
        dealer=owner.str.contains("(?i)дилер"), notes=C("Особые отметки").is_not_null(),
        seller=p.when(owner.str.starts_with("Частное лицо")).then(p.lit("private"))
        .when(owner.str.starts_with("Собственник")).then(p.lit("owner"))
        .when(owner.str.starts_with("Фирма")).then(p.lit("firm"))
        .when(owner=="").then(p.lit("missing")).otherwise(p.lit("other")),
        recent=(dt.is_between(p.date(2023,1,1),p.date(2025,5,31)) &
                ~C("Макро-регион").is_in(["Беларусь","Казахстан"])),
        id=C("Ссылка").str.extract(r"/(\d+)\.html").cast(p.UInt64),
        key=p.when(p.all_horizontal([C(c).is_not_null() for c in keys])).then(p.struct(keys).hash(seed=42)),
        cohort=p.struct("Название машины","Год","Город","Коробка передач","Тип двигателя","Мощность").hash(seed=42),
        **flags()).with_columns(bucket=mileage(),
        ages=p.when(C("age").is_null() | (C("age")<0)).then(-1).when(C("age")<=1).then(1)
        .when(C("age")<=3).then(3).when(C("age")<=10).then(10).otherwise(11))

def audit(x):
    return x.select(p.len().alias('rows'),*[C(c).sum() for c in ['state','dealer','notes',*flags()]],
        low=(C('price')<50000).sum(),one=(C('price')==1).sum(),
        high=(C('price')>30000000).sum(),km_high=(C('km')>1000000).sum(),
        intensity=((C("age")>=1)&(C("km")>100000*C("age"))).sum(),
        zero_old=((C("km")==0)&(C("age")>10)).sum(),
        near=((C('age').is_between(0,1)) & C('km').is_between(0,100)).sum(),
        discount_flag=((C('price')<50000)&(C('repair')|C('docs'))).sum())

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    r=p.read_csv_batched(ROOT/'data/raw/drom_archive_2007-2025_full_27-07-2025.csv',
                         infer_schema_length=0,batch_size=40000,n_threads=3)
    tables={}
    rep=[]; comp=[]
    while bs:=r.next_batches(1):
        d=project(bs[0])
        for name,x in [('all',d),('ru',d.filter('recent'))]:
            for label,z in [('audit',audit(x)),('seller',x.group_by('seller').len(name='rows')),
                    ('age',x.group_by('bucket','ages').len(name='rows'))]:
                tables.setdefault(name+'_'+label,[]).append(z)
        rep.append(x.filter(C("key").is_not_null()&(C("km")>0)).select("key","id","day"))
        comp.append(x.select("bucket","price","repair","docs","seller","ages","year","cohort","km"))
    for name,ls in tables.items():
        t=p.concat(ls)
        by=t.columns[:-1]
        if name.endswith('audit'): t=t.sum()
        else: t=t.group_by(by).agg(C("rows").sum()).sort(by)
        save(t,name)
        assert t["rows"].sum()==(12147688 if name.startswith("all") else 3979541)
    a=p.concat(rep)
    save(p.DataFrame(dict(eligible=[len(a)],adjacent_pairs=[pairs(a)])),"repeat")
    del a,rep
    s=p.concat(comp)
    save(group(s,"bucket"),"mileage")
    save(group(s,["year","bucket"]),"years")
    save(group(s,["bucket","ages"]),"ages")
    save(group(s,["bucket","seller"]),"sellers")
    z=s.filter((C("ages")==1)&~C("repair")&~C("docs")&(C("price")>=50000)&(C("price")<=30000000))
    med=lambda lo,hi:C("price").filter(C("km").is_between(lo,hi))
    m=z.group_by("year","cohort").agg(a=med(0,100).len(),b=med(1001,30000).len(),
        low_km=med(0,100).median(),higher_km=med(1001,30000).median()).filter((C("a")>=5)&(C("b")>=5))
    save(m.select(p.len().alias("groups"),C("a").sum(),C("b").sum(),
         gap_pct=((C("low_km")/C("higher_km")-1)*100).median()),"comparison")
    print("Profile complete",len(s))
if __name__=='__main__':
    run()


