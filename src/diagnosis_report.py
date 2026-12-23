"""Сверка таблиц и графики диагностики. Передать папку запуска аргументом."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.diagnose_mlp import CODES, SEEDS, LIMIT, select


def report(folder):
    info = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    df = pd.read_csv(folder/"cv.csv")
    octo = pd.read_csv(folder/"october.csv")
    ranking = select(df)
    assert len(df) == len(CODES)*len(SEEDS)*3*LIMIT
    assert ranking.iloc[0].code == info["winner"]
    assert octo.key.is_unique
    with np.load(folder/"predictions.npz") as preds:
        y = preds["actual"]
        assert len(y)==info["october_rows"]
        for r in octo.itertuples():
            p = preds[r.key]
            e = p-y
            np.testing.assert_allclose(
                [r.mae,r.bias,r.hit,r.under],
                [abs(e).mean(),e.mean(),100*(abs(e)/y<=.15).mean(),100*(p<y).mean()])
    # Дополнительное описание колебаний после первых 9 эпох, не критерий отбора.
    paths = df[df.epoch >= 10].groupby(["code","month","seed"]).mae.std()
    stability = paths.groupby("code").mean()
    stability.to_csv(folder/"epoch_variability.csv",header=["mean_sd_rub"])
    panel = Figure(figsize=(12,5),layout="constrained")
    ax, bx = panel.subplots(1,2)
    for c,color in zip("ABEF",["#c24532","#176392","#94529b","#07866e"]):
        series = df[(df.code==c)&(df.seed==73)&(df.month==8)]
        ax.plot(series.epoch,series.mae/1000,label=c,color=color)
    ax.legend(ncol=4)
    ax.set_title("Пример · август, seed 73, шаг 0,0005")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("MAE, тыс. ₽")
    bars=bx.bar(list(CODES),stability/1000,color=["#da7947","#156a81"]*4)
    bx.bar_label(bars,fmt="%.1f",padding=3)
    bx.set_ylim(0,stability.max()/850)
    bx.set_title("Среднее стандартное отклонение MAE по эпохам 10–30")
    bx.set_ylabel("Тыс. ₽ · 9 траекторий на вариант")
    bx.set_xlabel("Синим отмечены варианты с перемешиванием")
    panel.savefig(folder/"stability.png",dpi=150)
    fixed = df[df.epoch == 15]
    control = octo[octo.chosen]
    summary = control.groupby(["code","size"]).agg(epoch=("epoch","first"),
        mae=("mae","mean"),worst=("mae","max"),sd=("mae","std"),hit=("hit","mean"),
        bias=("bias","mean"),year_abs=("year_abs","mean"),bad=("bad","sum"))
    assert summary.shape[0] == 16 and control.shape[0]==48
    summary.to_csv(folder/"control_summary.csv")
    print("October",summary.round(2).to_string())
    # Каждый контраст измеряется при одной эпохе, месяце, seed и остальных факторах.
    contrasts = []
    for label, pairs in [("shuffle",["AB","CD","EF","GH"]),
                         ("lower_rate",["AC","BD","EG","FH"]),
                         ("drop_year",["AE","BF","CG","DH"])]:
        for data, group, index in [(fixed,"inner",["month","seed"]),
                                   (octo[octo.epoch==15],"october",["size","seed"])]:
            table = data.pivot(index=index, columns="code",values="mae")
            changes = np.concatenate([(table[b]-table[a]).to_numpy() for a,b in pairs])
            contrasts.append(dict(effect=label,group=group,n=len(changes),
                                  wins=int(sum(changes<0)),delta=changes.mean(),
                                  median=np.median(changes)))
    pd.DataFrame(contrasts).to_csv(folder/"contrasts.csv",index=False)
    print(pd.DataFrame(contrasts).round(2))
    print("fixed",fixed.groupby("code").mae.agg(["mean","std","max"]).round())
    print("A and winner",octo[(octo.code.isin(["A",info["winner"]])) &
          (octo["size"]==5000)].round(2).to_string(index=False))

    colors=["#be4823","#156a81","#8c4b9c","#188158"]
    fig = Figure(figsize=(16,11),layout="constrained")
    axes = fig.subplots(2,2)
    fig.suptitle("AutoValue AI   /   Устойчивость MLP на данных 2023 года",fontsize=18)
    for j, group in enumerate(("ABCD","EFGH")):
        ax = axes[0,j]
        for c,color in zip(group,colors):
            g = df[df.code==c].groupby("epoch").mae.mean()/1000
            ax.plot(g.index, g, label=c, color=color,lw=2)
        ax.set_title("Год включён" if j==0 else "Год исключён")
        ax.set_xlabel("Эпоха")
        ax.set_ylabel("Средняя MAE за июль–сентябрь, тыс. ₽")
        ax.axvline(15,ls=":",color="#53677a")
        ax.legend(ncol=4)
    axes[0,1].sharey(axes[0,0])
    axes[0,0].set_ylim(0,df.groupby(["code","epoch"]).mae.mean().max()/900)
    ax=axes[1,0]
    x=np.arange(8)
    ax.boxplot([fixed[fixed.code==c].mae/1000 for c in CODES],
               positions=x,labels=list(CODES),medianprops=dict(color="#bd4020",linewidth=2))
    ax.set_title("Разброс на 15-й эпохе · 3 месяца × 3 начальных состояния")
    ax.set_ylabel("MAE, тыс. ₽")
    ax=axes[1,1]
    for k, size in enumerate([4485,5000]):
        v=summary.xs(size,level="size").mae/1000
        bars=ax.bar(x+(k-.5)*.4,v,width=.39,color=["#9ac8ce","#15536d"][k],
                    label=f"Обучение на {size}")
        ax.bar_label(bars,fmt="%.0f",fontsize=8,padding=3)
    ax.set_xticks(x,[f"{c}\n{int(summary.loc[(c,5000),'epoch'])} эп." for c in CODES])
    ax.set_title("Октябрь · выбранные эпохи · среднее по трём запускам")
    ax.set_ylabel("MAE, тыс. ₽")
    ax.margins(y=.26)
    ax.legend(ncol=2)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.2)
    fig.supxlabel("A/B и E/F — шаг 0,0005      •      C/D и G/H — шаг 0,0001      •      B, D, F, H — перемешивание внутри обучения",fontsize=12)
    fig.savefig(folder/"dashboard.png",dpi=145)


if __name__=="__main__":
    report(Path(sys.argv[1]))

