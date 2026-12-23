import polars as p
from src.quality import mileage, flags, pairs

def test_limits():
    d=p.DataFrame({"km":[None,-1,0,1,100,101,500,501,1000,1001]})
    assert d.select(mileage()).to_series().to_list()==[0,1,2,3,3,4,4,5,5,6]

def test_flags():
    d=p.DataFrame({"Особые отметки":[None,"требуется ремонт или не на ходу","после ДТП, на запчасти"]})
    x=d.select(**flags())
    assert x['repair'].to_list()==[False,True,False]
    assert x['accident'].to_list()==[False,False,True]
    assert x['parts'].sum()==1

def test_repeat():
    d=p.DataFrame(dict(key=[1,1,1,2],day=[1,31,62,1],id=[1,2,3,4]))
    assert pairs(d)==1

