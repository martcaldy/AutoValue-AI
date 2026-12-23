import polars as pl
from src.eda import compact, stats

def test_boundaries():
    df = pl.DataFrame({
        "Название машины":["A B"]*3, "Год":["2019.0","2026","2020"],
        "Ссылка":["https://auto.drom.ru/x/a/b/12.html"]*2+[None],
        "Дата размещения объявления":["2024-01-02","2024-02-01","bad"],
        "Цена":["500000","1",None], "Пробег":["80000","0","?"],
        "Макро-регион":["Екатеринбург","УрФО","Беларусь"],
        "Регион":["Екатеринбург","Свердловская область","Минск"], "Город":["Екатеринбург"]*3,
        "Метка":["a"]*3, "Объем двигателя":["2.0"]*3})
    d = compact(df)
    assert d["ok"].to_list() == [True,False,False]
    assert d["id"].drop_nulls().n_unique() == 1
    assert stats(d,"year")["rows"].sum()==3
    assert d["sv"].to_list()==[True, True, False]
    assert d["ru"].sum()==2

