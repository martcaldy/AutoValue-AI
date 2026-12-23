import polars as p
from src.clean import normalize, classify_pairs, duplicates

def fixture():
    r={"Название машины":"Land Rover Discovery","Дата размещения объявления":"2024-03-01",
       "Год":"2023.0","Метка":"land_rover","Ссылка":"https://auto.drom.ru/a/b/99.html",
       "Тип двигателя":"бензин","Мощность":"250","Объем двигателя":"2.0","Пробег":"0",
       "Коробка передач":"АКПП","Тип кузова":"джип/suv 5 дв.","Цена":"50000",
       "Привод":"4WD","Цвет":"черный","Руль":"левый","Регион":"Екатеринбург",
       "Город":" Екатеринбург ","Владелец":"Фирма","Поколение":"2","Рестайлинг":"1",
       "Особые отметки":None,"Макро-регион":"Екатеринбург","row":1}
    return r

def make(*changes):
    return normalize(p.DataFrame([{**fixture(),**d} for d in changes]))

def test_normal():
    x=make({},{"Макро-регион":"Беларусь"},{"Дата размещения объявления":"2025-06-01"})
    assert len(x)==1
    a=x.row(0,named=True)
    assert a["model"]=="Discovery" and a["brand"]=="land_rover"
    assert a["low_mileage"] and not a["review"]
    assert a["region"]=="Свердловская область" and a["city"]=="Екатеринбург"
    assert a["transmission"]=="automatic" and a["body"]=="suv_5"
    assert not {"Ссылка","VIN","Особые отметки"}.intersection(x.columns)

def test_risk():
    x=make({"Пробег":None},{"Год":"2008","Пробег":"1000"},{"Особые отметки":"после ДТП"},
        {"Цена":"49999"},{"Год":"2025"},{"Пробег":"100"},{"Пробег":"101"},
        {"Тип кузова":"седан//универсал","Привод":"двигатель посередине (MID)"})
    assert x["review"].to_list()==[True]*5+[False]*3
    assert x["low_mileage"].to_list()[5:7]==[True,False]
    assert x["km"][0] is None and x["body"][-1]=="ambiguous" and x["drive"][-1]=="unknown"

def test_repeats():
    x=make(*[{"row":i,"Пробег":"7000","Цена":str(60000+i),
              "Ссылка":f"https://auto.drom.ru/a/{max(1,i)}.html",
              "Дата размещения объявления":day} for i,day in enumerate(
              ["2024-03-05","2024-03-01","2024-03-31","2024-05-01"])])
    assert duplicates(x)["row"].to_list()==[0]
    assert sorted(classify_pairs(x.slice(1))["row"].to_list())==[1,2]

