from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parents[1]/"docs/reports/quality"
def render():
    a=pd.read_csv(out/"ru_age.csv")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    fig.suptitle("Российские объявления   /   январь 2023 — май 2025", weight="bold", fontsize=16)
    def bars(ax,s,labels,title):
        vals=[s.get(i,0) for i in labels]
        bars=ax.barh(list(labels.values()),vals,color=["#126960","#3d847f","#4277a1","#375579","#263552"][:len(vals)])
        ax.bar_label(bars,labels=[f"{n:,}".replace(","," ") for n in vals],padding=5)
        ax.invert_yaxis()
        ax.set_xlim(0,max(vals)*1.29)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.set_title(title,pad=12)
    bars(ax,a.groupby("bucket").rows.sum(),{2:"0",3:"1–100",4:"101–500",5:"501–1 000"},"Объявления по пробегу, км")
    bars(bx,a[a.bucket==2].set_index("ages").rows,{1:"0–1",3:"2–3",10:"4–10",11:"Старше 10",-1:"Ошибка года"},"Возраст при нулевом пробеге, лет")
    fig.supxlabel("Числа обозначают количество объявлений. Нулевой пробег не подтверждает статус нового автомобиля.",fontsize=10)
    for ext in ["pdf","png"]:
        fig.savefig(out/("mileage."+ext),dpi=145)
    plt.close(fig)
if __name__=="__main__":
    render()
