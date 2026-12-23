import polars as p
from pathlib import Path
base=Path('data/interim')
for f in base.glob('*.parquet'): print(f.name,f.stat().st_size)
d=p.scan_parquet([base/'normalized.parquet',base/'suspicious.parquet'])
a=d.select("id","repeat_group","row").collect(engine="streaming")
b=p.scan_csv(next(Path('data/raw').glob("*.csv")),infer_schema=False).filter(p.col("Дата размещения объявления").is_between(p.lit("2023-01-01"),p.lit("2025-05-31")) & ~p.col("Макро-регион").is_in(["Беларусь","Казахстан"])).select(p.col("Ссылка").str.extract(r"/(\d+)\.html").cast(p.UInt64).alias("id")).collect(engine="streaming")
assert a['id'].sort().equals(b['id'].sort())
assert a.filter(p.col("repeat_group").is_not_null()).sort('row').equals(p.read_parquet(base/'duplicates.parquet',columns=a.columns).select(a.columns).sort('row'))
print('all IDs OK')
z=p.scan_parquet(base/'normalized.parquet')
print(z.group_by(p.col("date").dt.year()).agg(p.len(),(p.col("city")=="Екатеринбург").sum(),(p.col("region")=="Свердловская область").sum(),p.col("low_mileage").sum()).collect(engine="streaming").to_dicts())
print(z.select(p.col('brand').n_unique(),(p.col('body')=='ambiguous').sum(),(p.col('body')=='unknown').sum().alias('missing'),p.col("price").median(),p.col('km').median(),p.col("model").eq("").sum()).collect(engine='streaming').to_dicts())
print(z.filter(p.col('date')>=p.date(2025,5,1)).select(p.len(),(p.col("city")=="Екатеринбург").sum()).collect().to_dicts())
