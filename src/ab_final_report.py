"""Render the sealed analysis without rerunning inference or the statistical test."""
import json
from html import escape
from src.ab_final import RESULT,OUT,sha

DIGEST = "34fe1907a547e4b2c480662b186789558364097af8838f932f4c319a410d954a"


def num(v,d=2):
    return "—" if v is None else f"{v:,.{d}f}".replace(","," ").replace(".",",")


def table(rows):
    return "<table><thead><tr>" + "".join(f"<th>{x}</th>" for x in rows[0]) + \
        "</tr></thead><tbody>"+"".join("<tr>"+"".join(f"<td>{x}</td>" for x in row)+
        "</tr>" for row in rows[1:])+"</tbody></table>"


def breakdown(title,items):
    rows = [[title,"n A","MAE A, ₽","n B","MAE B, ₽"]]
    for r in items:
        rows.append([escape(r["name"]),r["A"]["n"],num(r["A"]["mae"],0),
                     r["B"]["n"],num(r["B"]["mae"],0)])
    return f"<details><summary>{title} · {len(items)}</summary>{table(rows)}</details>"


def chart(title,values,scale,labels):
    bars = "".join(f'<div class="bar"><b>{a}</b><div class="track"><i class="{a}" '
                   f'style="width:{v/scale*100:.5f}%"></i></div><strong>{s}</strong></div>'
                   for a,v,s in zip("AB",values,labels))
    return f"<section><h3>{title}</h3>{bars}</section>"


def main():
    if sha(RESULT)!=DIGEST:
        raise ValueError("Unexpected final analysis")
    data = json.loads(RESULT.read_text("utf8"))
    a,b,t = data["groups"]["A"],data["groups"]["B"],data["test"]
    reduction = 100*(1-b["mae"]/a["mae"])
    hits = chart("Попадания в ±15% · шкала до 100%",[a["rate"],b["rate"]],1,
                 [num(g["rate"]*100)+"%" for g in (a,b)])
    errors = chart("Средняя ошибка · шкала до 350 тыс. ₽",[a["mae"],b["mae"]],350000,
                   [num(g["mae"],0)+" ₽" for g in (a,b)])
    summary = table([["Показатель","A · версия 1","B · версия 2"],
        ["Попадания",f'{a["hits"]} из 1 600',f'{b["hits"]} из 1 600'],
        ["MAE, ₽",num(a["mae"]),num(b["mae"])],
        ["RMSE, ₽",num(a["rmse"]),num(b["rmse"])],
        ["Медианная абсолютная ошибка, %",num(a["medape"]),num(b["medape"])]])
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AutoValue AI · Итоги car-ab-v1</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f1f5f8;color:#152d44;font:17px/1.5 'Segoe UI',sans-serif}}
main{{margin:auto;max-width:1080px;padding:26px}}header,section,article{{border-radius:16px;padding:22px 26px;background:white}}
header{{background:#112e45;color:white}}small{{color:#8ce6dc;font-weight:bold;letter-spacing:1px}}
h1{{font-size:clamp(25px,4vw,39px);line-height:1.15;margin:12px 0}}h2,h3,p{{margin:0 0 12px}}p:last-child{{margin:0}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}}article{{margin:16px 0}}
.bar{{display:grid;grid-template-columns:16px 1fr 100px;align-items:center;gap:8px;margin-top:8px}}
.track{{background:#edf1f5}}i{{display:block;height:18px}}.A{{background:#547699}}.B{{background:#008579}}
strong,td,th{{text-align:right;font-variant-numeric:tabular-nums}}table{{width:100%;border-collapse:collapse}}
td,th{{padding:7px;border-bottom:1px solid #dce5ee}}td:first-child,th:first-child{{text-align:left}}th{{color:#49617a}}
summary{{cursor:pointer;font-weight:bold;padding:10px;color:#00645a}}details{{overflow:auto}}code{{overflow-wrap:anywhere}}
@media(max-width:780px){{.grid{{grid-template-columns:1fr}}main{{padding:8px}}article,section{{padding:14px}}table{{font-size:14px}}}}
</style><main><header><small>AUTOVALUE AI　 /　 CAR-AB-V1　 /　 МАЙ 2025</small>
<h1>Модель B чаще попадает в диапазон ±15%</h1>
<p>Прирост <b>+{num(t["delta"]*100)} п. п.</b>　·　95% ДИ от +{num(100*t["low"])} до +{num(100*t["high"])} п. п.</p>
<p>Модель B прошла критерий выпуска. На момент анализа A в Production, B в Staging.</p></header>
<div class="grid">{hits}{errors}</div>
<article><h2>Сравнение на 3 200 объявлениях</h2>{summary}
<p>Относительный прирост доли попаданий составил {num(t["relative"]*100)}%. Средняя абсолютная ошибка снизилась на {num(a["mae"]-b["mae"],0)} ₽ ({num(reduction)}%).</p></article>
<article><h2>Как принято решение</h2>
<p>Протокол 12.1.1 задаёт одно сравнение двух независимых долей. Нулевая гипотеза предполагает равенство долей. Порог α = 0,05. Для выпуска требуются положительный эффект B − A и p &lt; α.</p>
<p>Двусторонний z-тест с объединённой оценкой доли дал z = {num(t["z"],3)} и <b>p = {t["p"]:.4e}</b>. Минимальная ожидаемая частота {num(t["min_expected"],1)} превышает 5. Интервал разности рассчитан методом Ньюкомба по интервалам Уилсона.</p>
<p>При мощности 80% и минимальном обнаруживаемом эффекте 5 п. п. консервативный расчёт дал 1 570 заявок на группу. Собрано по 1 600 за восемь моделируемых суток по 400 заявок. В каждом блоке из 20 объявлений случайно распределено по 10 на вариант.</p></article>
<article><h2>Что влияет на выводы</h2>
<p>Для Mercedes-Benz V-Class с ценой объявления 54 млн ₽ модель A дала 6,77 млн ₽. На это наблюдение пришлось 84,18% суммы квадратов ошибок A. Объявление сохранено. RMSE особенно чувствителен к таким значениям. В главной метрике каждый промах имеет одинаковый вес.</p>
<p>В каждой группе свои автомобили. Продавцы указали цены в мае 2025 года. Реакция смоделирована по формуле |прогноз − цена| ≤ 0,15 × цена. Для оценки конверсии, прибыли или цен сделок нужны дополнительные данные.</p></article>
<article><h2>Ошибки по маркам и регионам</h2>
<p>Строки отсортированы по общему числу объявлений. Прочерк означает отсутствие наблюдений. Срезы описательные, малые группы дают нестабильные оценки.</p>
<p>В Московской области, Санкт-Петербурге и Республике Хакасия MAE у B выше, чем у A. В каждом из этих срезов есть хотя бы 20 объявлений на вариант.</p>
{breakdown("Марка",data["segments"]["brand"])}{breakdown("Регион",data["segments"]["region"])}</article>
<article><h2>Проверка данных</h2><p>Все 3 200 прогнозов из MLflow совпали с журналом. Проверены исходные признаки, версии, группы, даты и обратная связь. Стадии при анализе не менялись.</p>
<p>SHA-256 журнала наблюдений<br><code>{data["records_sha256"]}</code></p>
<a href="result.json">Итоговые данные JSON</a> · <a href="../ab_planning/report.html">Расчёт объёма выборки</a></article></main></html>"""
    (OUT/"report.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    main()
