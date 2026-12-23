"""Сопоставление четырёх сохранённых наборов прогнозов на validation."""
import base64
from datetime import datetime, timezone

from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from src.evaluate_mlp import add_cities, add_price_groups
from src.mlp_store import REPORT, REFERENCE, align
from src.persistence import validation, write_json
from src.splits import ROOT, require, sha
from src.train_mlp import score

FILES = {
    "Ridge": ROOT/"artifacts/baseline/validation_predictions.parquet",
    "Ridge Log": ROOT/"artifacts/ridge_log/validation_predictions.parquet",
    "MLP v1": ROOT/"artifacts/mlp_validation/20261223_001603_179668/validation_predictions.parquet",
    "MLP-F": REFERENCE,
}
COLORS = ["#6b8295","#24619b","#bc6237","#0c7869"]
RANK = {"MAE":True, "RMSE":True, "R2":False, "MedAPE":True, "HitRate_15":False}


def ranking(y, predictions):
    rows = []
    for name, pred in predictions.items():
        values = score(y,pred)
        rows.append(dict(model=name, **values, hits=int((abs(pred-y)<=.15*y).sum())))
    table = pd.DataFrame(rows)
    for metric, ascending in RANK.items():
        table["rank_"+metric] = table[metric].rank(method="min",ascending=ascending)
    return table


def select_candidate(table):
    valid = table[table.NonPositiveCount==0]
    require(not valid.empty, "Нет допустимых моделей")
    return valid.sort_values("MAE").iloc[0].model


def figures(all_rows, city, segments):
    fig = Figure(figsize=(15,8),layout="constrained")
    fig.suptitle("AutoValue AI   /   Январь и февраль 2025", fontsize=19, weight="bold")
    axes = fig.subplots(2,3)
    for group, data, place in zip(axes, [all_rows,city],["Россия","Екатеринбург"]):
        for ax,(col,title,scale) in zip(group,[
            ("MAE","MAE, тыс. ₽",1000),("HitRate_15","Попадания в ±15%, %",1),
            ("Bias","Смещение, тыс. ₽",1000)]):
            values = data[col]/scale
            bars = ax.barh(data.model, values,color=COLORS,height=.6)
            ax.bar_label(bars,fmt="%.2f",padding=4,fontsize=11)
            ax.set_title(f"{place}  ·  {title}",fontsize=12,loc="left")
            ax.invert_yaxis()
            ax.margins(x=.24)
            ax.set_axisbelow(True)
            ax.grid(axis="x",alpha=.18)
            ax.spines[["top","right","left"]].set_visible(False)
    fig.supxlabel("Россия — 207 195 объявлений    /    Екатеринбург — 6 094    /    Ridge включает неположительные оценки",fontsize=12)
    fig.savefig(REPORT/"dashboard.png",dpi=145)
    fig = Figure(figsize=(15,8),layout="constrained")
    fig.suptitle("Качество по цене объявления   /   Россия",fontsize=18,weight="bold")
    for ax,col,title in zip(fig.subplots(1,2),["MAE","HitRate_15"],
                             ["MAE, тыс. ₽  ·  меньше лучше","Попадания в ±15%, %  ·  больше лучше"]):
        table = segments.pivot(index="segment",columns="model",values=col)
        table = table.loc[segments.segment.unique(),list(FILES)]
        if col=="MAE":
            table = table/1000
        ranks = table.rank(axis=1,ascending=col=="MAE",method="min")
        ax.imshow(ranks,cmap="Blues_r",vmin=0,vmax=4.5,aspect="auto")
        ax.set_xticks(range(4),table.columns)
        ax.set_yticks(range(len(table)),table.index)
        ax.set_title(title,pad=16)
        for i,row in enumerate(table.values):
            for j,val in enumerate(row):
                ax.text(j,i,f"{val:.2f}",ha="center",va="center",fontsize=12,
                        color="white" if ranks.iloc[i,j] <= 2 else "#10293d")
    fig.supxlabel("Темнее — лучшее место внутри одной ценовой категории. Показаны все четыре модели.",fontsize=12)
    fig.savefig(REPORT/"segments.png",dpi=145)


def number(v):
    return f"{v:,.0f}".replace(","," ")


def table_html(frame):
    t = frame[["model","MAE","RMSE","R2","MedAPE","HitRate_15","hits","Bias","NonPositiveCount"]].copy()
    for c in ["MAE","RMSE","hits","Bias","NonPositiveCount"]:
        t[c]=t[c].map(number)
    for c in ["R2","MedAPE","HitRate_15"]:
        t[c]=t[c].map(lambda v: f"{v:.3f}".replace(".",","))
    t.columns=["Модель","MAE, ₽","RMSE, ₽","R²","MedAPE, %","±15%, %","Попаданий","Смещение, ₽","Оценок ≤ 0"]
    return t.to_html(index=False,border=0)


def html(all_rows, city, by_price, capped):
    def pair(table):
        indexed = table.set_index("model")
        return indexed.loc["MLP-F"], indexed.loc["Ridge Log"]

    def image(name):
        data = base64.b64encode((REPORT/name).read_bytes()).decode()
        return f'<img alt="Сравнение моделей" src="data:image/png;base64,{data}">'

    f, r = pair(all_rows)
    fc, rc = pair(capped)
    best = select_candidate(all_rows)
    body = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<title>AutoValue AI · Сравнение моделей</title>
<style>
body{{font:17px/1.55 Segoe UI,Arial,sans-serif;color:#18354b;max-width:1140px;margin:40px auto;padding:0 3%}}
header{{color:#12685e;font-weight:bold;letter-spacing:.1em}} h1,h2{{line-height:1.2}}
table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:right;padding:9px 5px;border-bottom:1px solid #cbdce2}}
th:first-child,td:first-child{{text-align:left}}th{{background:#e9f1f5}}img{{width:100%;margin:18px auto}}
aside{{border-left:5px solid #0c7869;background:#eff8f6;padding:16px}}
section{{overflow:auto}} @media print{{img,table{{break-inside:avoid}}}}
</style><body><header>AUTOVALUE AI  /  8.2.6</header>
<h1>Сравнение четырёх моделей оценки автомобилей</h1>
<p>Обучение на 5 000 объявлениях января–сентября 2023 года. Временная валидация на
207 195 объявлениях января–февраля 2025 года. Цель — цена предложения в рублях.</p>
<aside><b>По правилу R3 выбран кандидат {best}.</b> Из моделей с положительными
прогнозами он показал минимальную MAE. У MLP-F средняя ошибка на
{number(r.MAE-f.MAE)} ₽ ниже, чем у Ridge Log. При этом у Ridge Log на
{number(r.hits-f.hits)} больше попаданий в допуск ±15%. Ridge исключена из отбора
из-за неположительных оценок.</aside>
<h2>Россия</h2><section>{table_html(all_rows)}</section>
<h2>Екатеринбург · 6 094 объявления</h2><section>{table_html(city)}</section>
{image("dashboard.png")}
<h2>Как стоимость автомобиля влияет на сравнение</h2>
<p>На объявлениях до 5 млн ₽ включительно MAE равна {number(fc.MAE)} ₽ у MLP-F
и {number(rc.MAE)} ₽ у Ridge Log. Дорогие автомобили оказывают сильное влияние
на общую ошибку в рублях. Для расчёта общего рейтинга сохранены все цены.</p>
{image("segments.png")}
<h2>Ограничения</h2><p>MLP-F даёт оценку ниже цены объявления в
{f.UnderpredictionRate:.2f}% случаев. Для поиска выгодных предложений нужно
проверять аналоги и диапазон оценки. Результаты относятся к архиву объявлений.
Суммы сделок и действия пользователей здесь не измерялись. Для подбора MLP-F
использовались данные 2023 года. Это повторная оценка на уже исследованном
периоде. Закрытая выборка A/B не использована.</p>
<h2>Как читать результаты</h2><p>MAE — средняя абсолютная ошибка, RMSE сильнее
учитывает большие ошибки. MedAPE — медиана абсолютной процентной ошибки.
Смещение — прогноз минус цена объявления в среднем. В допуске учтены обе границы.
Для MAE, RMSE и MedAPE лучше меньшее значение, для R² и доли попаданий — большее.</p>
<p>Все модели сопоставлены по ID и цене. Версии прогнозов и контрольные суммы
записаны в sources.json. Места по пяти метрикам и показатели восьми сегментов
доступны в CSV рядом с отчётом. Отбор кандидата не меняет стадию в MLflow.</p></body></html>"""
    (REPORT/"report.html").write_text(body,encoding="utf8")


def main():
    keys, _, y = validation()
    ids = keys["id"].to_numpy()
    reference = add_cities(add_price_groups(pd.DataFrame(dict(id=ids,actual_price=y))),keys)
    np.testing.assert_array_equal(reference.id,ids)
    preds, sources = {}, {}
    for name,path in FILES.items():
        frame = pd.read_parquet(path,columns=["id","actual_price","predicted_price"])
        preds[name] = align(frame, ids, y)
        sources[name] = dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path))

    def subset(mask):
        return ranking(y[mask],{n:p[mask] for n,p in preds.items()})

    ekb = reference.city.eq("Екатеринбург").to_numpy()
    require(ekb.sum()==6094,"Проверьте охват Екатеринбурга")
    total, city, capped = ranking(y,preds), subset(ekb), subset(y<=5000000)
    groups = reference.price_group
    segments = pd.concat([subset((groups==g).to_numpy()).assign(segment=g)
                          for g in groups.cat.categories],ignore_index=True)
    require(segments.Count.sum()==4*len(y),"Охват групп")
    REPORT.mkdir(parents=True,exist_ok=True)
    for name,df in [("ranking",total),("ekaterinburg",city),("price_groups",segments),
                    ("up_to_5m",capped)]:
        df.to_csv(REPORT/(name+".csv"),index=False,sep=";",decimal=",",encoding="utf-8-sig")
    write_json(REPORT/"sources.json",dict(created_utc=datetime.now(timezone.utc).isoformat(),
        files=sources,selected=select_candidate(total),criterion="MAE",rows=len(y)))
    figures(total,city,segments)
    html(total,city,segments,capped)
    for data in (total,city):
        print(data[["model","MAE","RMSE","R2","MedAPE","HitRate_15","hits","Bias","NonPositiveCount"]].round(3).to_string(index=False))
    print(REPORT)


if __name__=="__main__":
    main()

