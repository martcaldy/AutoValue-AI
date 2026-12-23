from datetime import date
import polars as p
import pytest
from src.splits import classify, FLAGS, subsets, check_roles, load_features

def sample():
    days=['2023-09-30','2023-10-01','2023-12-31','2024-01-01','2024-12-31',
          '2025-01-01','2025-02-28','2025-03-01','2025-04-01','2025-05-01',
          '2025-05-31','2025-05-04','2025-05-05']
    return p.DataFrame([dict(id=i+100,row=i,date=date.fromisoformat(day),
        repeat_group=0 if i in [0,11] else None,price=1,review=True,price_flag=True,
        **{f:(i==12 and f=='repair') for f in FLAGS}) for i,day in enumerate(days)])

def test_time_and_leakage():
    x=sample()
    a=classify(x,1)
    b=classify(x.reverse().with_columns(price=p.lit(1e6),review=p.lit(False),price_flag=p.lit(False)),1)
    assert a.sort('id').equals(b.sort('id'))
    assert not {'price','review','price_flag'} & set(a.columns)
    roles=a.sort('id')['role'].to_list()
    assert roles[0]=='train_initial' and set(roles[1:3])=={'reference','control'}
    assert roles[3:9]==['current']*2+['validation']*2+['calibration','catalog']
    assert set(roles[9:11])=={'ab_test','unused_may'}
    assert roles[11:]==['repeat','quality']
    check_roles(a,1)
    with pytest.raises(ValueError): classify(x,3)
    with pytest.raises(ValueError): check_roles(p.concat([a,a.head(1)]),1)
    with pytest.raises(ValueError): check_roles(a.with_columns(group=p.lit(0)),1)

def test_subsets():
    x=sample().select('id','date').with_columns(brand=p.lit("a"),region=p.lit("b"))
    groups=list(subsets(x,[2,5,10]))
    assert [len(z) for z in groups]==[2,5,10]
    assert set(groups[0]['id'])<set(groups[1]['id'])<set(groups[2]['id'])
    assert all(a.equals(b) for a,b in zip(groups,subsets(x.reverse(),[2,5,10])))

def test_reserve_guard():
    for name in ('ab_test','unused_may','../ab_test'):
        with pytest.raises(ValueError): load_features(name)

