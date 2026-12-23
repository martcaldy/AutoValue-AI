"""Render the EDA figures after src/eda.py."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parents[1]/"docs/reports/eda"
def read(name):
    return pd.read_csv(out/(name+".csv"))

def render():
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout="constrained")
    fig.suptitle("Дром   /   Российские объявления в архиве",fontsize=19,weight="bold")
    a,b,c,d=axes.flat
    m=read("months")
    a.bar(range(len(m)),m.rows/1000,color=["#19796c"]*(len(m)-2)+["#c2410c"]*2)
    a.set_xticks([0,6,12,18,24,30],["янв 23","июл 23","янв 24","июл 24","янв 25","июл 25"])
    a.set_title("Объём выборки по месяцам, тыс. объявлений")
    a.text(.98,.92,"Июнь и июль 2025 исключены из сравнения",ha="right",transform=a.transAxes,fontsize=9)
    a.set_ylim(0,210)
    for ax,f,x,scale,end,title in [(b,"age","age",1,30,"Возраст на дату публикации, лет"),(c,"km","km_from",1000,350,"Начало интервала пробега, тыс. км (шаг 50)")]:
        z=read(f).sort_values(x)
        z=z[z[x]/scale<=end]
        ax.plot(z[x]/scale,z.median_rub/1000,"o-",color="#19796c",markersize=4)
        ax.set_title(title)
        ax.set_ylabel("Медиана цены, тыс. ₽")
    z=read("city_models").head(7).iloc[::-1]
    d.barh(z.model,z.rows,color="#244c78")
    d.set_title("Екатеринбург · число объявлений по моделям")
    for ax in axes.flat:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.15)
    fig.supxlabel("После фильтров и удаления повторов ID   •   Цены и модели за январь 2023 — май 2025   •   Цены предложения",fontsize=10)
    fig.savefig(out/"overview.png",dpi=145)
    fig.savefig(out/"overview.pdf")
    plt.close(fig)
if __name__=="__main__":
    render()
