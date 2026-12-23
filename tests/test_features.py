from datetime import date
import pytest
import polars as pl
from src.features import manual, transform, model_matrix, MODEL, RAW, DERIVED

CAR=dict(brand="toyota", model="Camry", date="2024-04-17", made=2019,
         km=105000, liters=2.5, power=181, region="Свердловская область",
         city="Екатеринбург", engine="petrol", transmission="automatic", drive="4wd")

def test_calendar_and_units():
    x=manual(CAR).row(0,named=True)
    assert [x[k] for k in DERIVED]==[5,21000,72.4,2024,4,2,False,False,True,True]

def test_unknown_zero_and_electric():
    x=manual(dict(CAR,made=2024,km=0,engine="electric",liters=0,transmission="reducer"))
    assert x["annual_mileage"][0] is None and x["power_per_liter"][0] is None
    assert x["is_automatic"][0] is None and x["is_electric"][0]
    y=manual(dict(CAR,engine="unknown",drive="unknown",km=None))
    assert all(y[k][0] is None for k in ["annual_mileage","is_electric","is_hybrid","is_4wd","power_per_liter"])
    assert manual(dict(CAR,km=0))["annual_mileage"][0]==0

@pytest.mark.parametrize("change",[{"made":2025},{"km":-1},{"km":float("nan")},
    {"power":float("inf")},{"date":"2024-02-31"},{"engine":"oops"},{"model":" "},
    {"made":2019.5},{"price":500000},{"id":77},{"liters":0}])
def test_bad_input(change):
    with pytest.raises(ValueError):
        manual(dict(CAR,**change))

def test_parity_and_leaks():
    src=manual(CAR).select(RAW).with_columns(date=pl.lit(date(2024,4,17)))
    a=transform(src.with_columns(price=pl.lit(1),id=pl.lit(9),review=pl.lit(True)))
    b=transform(src.with_columns(price=pl.lit(2200000),repeat_group=pl.lit(2)))
    assert a.equals(b) and a.equals(manual(CAR))
    assert a.schema==manual(CAR).schema
    assert model_matrix(a.with_columns(price=pl.lit(1))).columns==list(MODEL)
    assert not set(MODEL)&{"id","row","price","review","date","price_flag","repeat_group"}

def test_local_categories():
    x=manual(dict(CAR,brand="Toyota",engine="бензин",drive="4WD",transmission="АКПП",region="Екатеринбург"))
    assert x.equals(manual(CAR))
    assert manual(dict(CAR,transmission="CVT"))["is_automatic"][0] is False

