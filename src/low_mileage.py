import polars as p
from pathlib import Path
root=Path(__file__).resolve().parents[1]
c=p.col
x=p.scan_csv(next((root/"data/raw").glob("*.csv")),infer_schema=False).filter(
    c("Дата размещения объявления").is_between(p.lit("2023-01-01"),p.lit("2025-05-31")) &
    ~c("Макро-регион").is_in(["Беларусь","Казахстан"])).select(
    km=c("Пробег").cast(p.Float64),
    age=c("Дата размещения объявления").str.slice(0,4).cast(p.Int32)-c("Год").cast(p.Float64))
z=x.filter((c("age")>10)&c("km").is_between(1,1000)).group_by("km").len().sort("len",descending=True).collect(engine="streaming")
print(z.head(10).to_dicts())
z.write_csv(root/"docs/reports/quality/older_low_km.csv",include_bom=True)
