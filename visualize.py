"""Построение графиков по сохраненным замерам."""

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator
import numpy as np

from plot_data import (DATASETS, RESULTS, SEGMENTS, SIZES, break_even,
                       export_tables, load_sample)

OUTPUT = RESULTS / "plots"
VOLUMES = ("100 тыс.", "1 млн", "10 млн")
KINDS = ("Существующие ключи", "Отсутствующие ключи")
GROUPS = {"data": "Данные", "search": "Поиск", "build": "Построение",
          "memory": "Память", "model": "Модель", "relations": "Связи показателей"}
INK, MUTED, GRID = "#162f45", "#486076", "#dce6ee"
TREE, TEAL, BLUE = "#b34318", "#00776b", "#265499"
COLORS = (TREE, "#6753ac", BLUE, "#008896", "#08754f", "#b07a05", "#b43875")
MARKERS = ("D", "o", "s", "^", "v", "P", "X")
VOLUME_COLORS = (TEAL, BLUE, "#9d3c83")
METHOD_LABELS = ("B-tree", *(f"LI {s}" for s in SEGMENTS))
MIB = 1024**2


def num(x, decimals=0):
    return f"{x:,.{decimals}f}".replace(",", " ").replace(".", ",")


def tick(x, _):
    return num(x, 0) if x == int(x) else f"{x:.4g}".replace(".", ",")


def log_axis(ax, axis="y"):
    target = getattr(ax, axis + "axis")
    getattr(ax, "set_" + axis + "scale")("log")
    low, high = target.get_view_interval()
    if high / low < 200:
        target.set_major_locator(LogLocator(subs=(1, 2, 5)))
    target.set_major_formatter(FuncFormatter(tick))
    target.set_minor_locator(mpl.ticker.NullLocator())


def key(label, color, marker="o", style="-"):
    return Line2D([], [], label=label, color=color, marker=marker, markersize=6,
                  ls=style, lw=1.8)


def methods_legend(tree=True, dots=False):
    return [key(label, COLORS[j], MARKERS[j], "none" if dots else "-")
            for j, label in enumerate(METHOD_LABELS) if tree or j]


def sizes_legend():
    return [key(label, VOLUME_COLORS[j], MARKERS[j+1]) for j, label in enumerate(VOLUMES)]


def canvas(number, title, group, note, rows, cols, legend=(), height=3.12, width=13):
    top = 1.86 if legend else 1.45
    h = top + rows * height + .6
    fig, axes = plt.subplots(rows, cols, figsize=(width, h), squeeze=False)
    fig.subplots_adjust(left=.085, right=.966, top=1-top/h, bottom=.72/h,
                        hspace=.55 if rows > 1 else .2, wspace=.28)
    fig.text(.044, 1-.27/h, f"{number:02}   /   {GROUPS[group].upper()}", color=TEAL,
             weight="bold", fontsize=10)
    fig.text(.044, 1-.67/h, title, weight="bold", fontsize=19)
    fig.text(.044, 1-1.00/h, note, color=MUTED, fontsize=10.4)
    if legend:
        fig.legend(handles=legend, ncol=len(legend), frameon=False, loc="center left",
                   bbox_to_anchor=(.034, 1-1.34/h), columnspacing=1.65, fontsize=9.6)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.yaxis.set_major_formatter(FuncFormatter(tick))
        ax.xaxis.set_major_formatter(FuncFormatter(tick))
        ax.margins(x=.07, y=.12)
    return fig, axes


def panel(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontsize=11, weight="bold", color=INK, pad=9)
    if ylabel:
        ax.set_ylabel(ylabel)


def line(ax, x, y, j):
    ax.plot(x, y, color=COLORS[j], marker=MARKERS[j], ms=5, lw=2.3 if j == 0 else 1.65)


def by_keys(samples, number, title, group):
    notes = {
        1: "Горизонталь — значение ключа в указанном масштабе. Вертикаль — позиция его первого вхождения в массиве.",
        2: "Интервалы от 2ᵏ до 2ᵏ⁺¹ без правой границы. Число пар с нулевым зазором указано отдельно. Шкала частот логарифмическая.",
        3: "Ключи приведены к диапазону от 0 до 1 по минимуму и максимуму выборки. Позиция делится на длину массива.",
    }
    norm = number == 3
    legend = [key(d, c, "", "-") for d, c in zip(DATASETS.values(), (TEAL, BLUE))] if norm else []
    fig, axes = canvas(number, title, group, notes[number], 1 if norm else 2, 3, legend, height=3.65)
    for i, (d, label) in enumerate(DATASETS.items()):
        for j, n in enumerate(SIZES):
            a = samples[d, n]
            ax = axes[0 if norm else i, j]
            color = (TEAL, BLUE)[i]
            if norm:
                k = a.keys
                ax.plot((k-k[0])/float(k[-1]-k[0]), a.positions/n, c=color, lw=1.9)
                ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Нормализованный ключ")
                panel(ax, VOLUMES[j]+" ключей", "Доля массива" if j == 0 else None)
            elif number == 1:
                scale = (9, 18)[i]
                ax.plot(a.keys/10**scale, a.positions, color=color, lw=1.8)
                ax.set_xlabel(f"Значение ключа / $10^{{{scale}}}$")
                ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
                panel(ax, label+" · "+VOLUMES[j], "Позиция" if j == 0 else None)
            else:
                last = np.flatnonzero(a.gaps)[-1]
                ax.bar(np.arange(1, last+1), a.gaps[1:last+1], color=color, width=.9)
                log_axis(ax)
                ax.set_ylim(.65, max(a.gaps)*4)
                ticks = list(range(1, last+1, 5 if i == 0 else 12))
                ax.set_xticks(ticks, [f"$2^{{{t-1}}}$" for t in ticks])
                ax.set_xlabel("Нижняя граница интервала")
                ax.text(.98, .94, "Нулевой зазор · "+num(a.gaps[0]), ha="right", va="top",
                        transform=ax.transAxes, fontsize=9, bbox=dict(fc="white", ec="none", alpha=.85))
                panel(ax, label+" · "+VOLUMES[j], "Число пар" if j == 0 else None)
    return fig


def by_size(samples, number, title, group):
    """Зависимость от размера выборки при фиксированном S."""
    note, unit = {
        4: ("Медиана восьми повторов. Время включает выбор участка, прогноз и точный поиск.", "нс / запрос"),
        9: ("От готового массива до готового индекса. Медиана восьми повторов, логарифмическая шкала.", "Время, мс"),
        12: ("Дополнительная структура без исходного массива. Логарифмическая шкала. Линии LI могут совпадать.", "Размер, КиБ"),
        13: ("B-tree с длиной массива или модель с массивом ключей. Масштаб логарифмический, линии LI почти совпадают.", "Размер, МиБ"),
        17: ("Размер B-tree делится на размер модели вместе с массивом ключей. Единица соответствует равному объёму.", "Отношение объёмов"),
    }[number]
    timed = number == 4
    fig, axes = canvas(number, title, group, note, 2 if timed else 1, 2,
                       methods_legend(number != 17), height=3.5 if timed else 4.5)
    for c, (d, label) in enumerate(DATASETS.items()):
        for row, ax in enumerate(axes[:, c]):
            def values(a):
                if timed:
                    return a.times[row]
                if number == 9:
                    return a.builds
                if number == 12:
                    return a.memory["index_bytes"]/1024
                lookup = a.memory["lookup_bytes"]
                return lookup/MIB if number == 13 else lookup[0]/lookup

            lines = np.array([values(samples[d, n]) for n in SIZES]).T
            for j, y in enumerate(lines):
                if j or number != 17:
                    line(ax, range(3), y, j)
            if number in (9, 12, 13):
                log_axis(ax)
            ax.set_xticks(range(3), VOLUMES)
            ax.set_xlabel("Число ключей")
            panel(ax, label+(" · "+KINDS[row].lower() if timed else ""), unit)
    return fig


BY_SEGMENT = {
    5: ("Медиана поиска. Пунктир — B-tree того же объёма. Цвет линии задаёт число ключей.", "нс / запрос", False),
    6: ("Медиана B-tree / медиана LI. Пунктир на уровне 1 соответствует равному времени поиска.", "Отношение времён", False),
    10: ("Время от готового массива до готовой модели, включая расчёт ошибок. Масштаб логарифмический.", "Время, мс", True),
    11: ("Время построения B-tree / время обучения LI. Пунктир на уровне 1 означает равное время.", "Отношение времён", True),
    15: ("Медиана пика RSS с запуска процесса до снимка после построения. Пунктир — B-tree того же объёма.", "Пик RSS, МиБ", False),
    18: ("Среднее абсолютное отклонение от истинной позиции до уточнения. Логарифмическая шкала.", "MAE, позиций", True),
    19: ("Наибольшая абсолютная ошибка прогноза по серии до уточнения. Логарифмическая шкала.", "Ошибка, позиций", True),
    21: ("Число элементов в первом окне до расширения. Учитываются запросы с открытием окна. Логарифмическая шкала.", "Элементов", True),
    23: ("Средняя абсолютная ошибка / число ключей × 100 %. Логарифмическая шкала.", "NMAE, %", True),
}


def by_segment(samples, number, title, group):
    note, unit, log = BY_SEGMENT[number]
    rows = 1 if number in (10, 11, 15) else 2
    fig, axes = canvas(number, title, group, note, rows, 2, sizes_legend(), height=3.55 if rows == 2 else 4.2)
    for c, (d, label) in enumerate(DATASETS.items()):
        for row, ax in enumerate(axes[:, c]):
            for j, n in enumerate(SIZES):
                a = samples[d, n]
                color = VOLUME_COLORS[j]
                if number in (5, 6, 10, 11, 15):
                    values = a.times[row] if number in (5, 6) else a.builds
                    if number == 15:
                        values = a.memory["median_peak_rss_through_build_bytes"]/MIB
                    y = values[0]/values[1:] if number in (6, 11) else values[1:]
                    if number in (5, 15):
                        ax.axhline(values[0], ls="--", color=color, lw=1.25)
                else:
                    field = {18:"mae", 19:"max_error", 21:"mean_window", 23:"nmae_pct"}[number]
                    y = a.quality[field][row]
                ax.plot(range(6), y, marker=MARKERS[j+1], ms=5, lw=2, c=color)
            if number in (6, 11):
                ax.axhline(1, color=MUTED, ls="--", lw=1.25)
            if log:
                log_axis(ax)
            ax.set_xticks(range(6), SEGMENTS)
            ax.set_xlabel("Число участков S")
            panel(ax, label+(" · "+KINDS[row].lower() if rows == 2 else ""), unit)
    return fig


def comparison(samples, number, title, group):
    legend = [key(s, c, marker, "none") for s, c, marker in zip(KINDS, (TEAL, BLUE), ("o", "s"))]
    fig, axes = canvas(number, title, group, "Медианы в нс на запрос. Подписи справа показывают значения для существующих и отсутствующих ключей.",
                       2, 3, legend, height=3.65, width=14)
    for i, (d, label) in enumerate(DATASETS.items()):
        for j, n in enumerate(SIZES):
            ax = axes[i, j]
            hits, misses = samples[d, n].times
            y = np.arange(7)
            ax.grid(False)
            ax.grid(axis="x", color=GRID)
            ax.scatter(hits, y-.11, s=22, c=TEAL)
            ax.scatter(misses, y+.11, s=19, c=BLUE, marker="s")
            for h, m, k in zip(hits, misses, y):
                ax.text(1.02, k, f"{h:.0f} / {m:.0f}", transform=ax.get_yaxis_transform(),
                        va="center", color=MUTED, fontsize=8)
            ax.set_yticks(y, METHOD_LABELS, fontsize=8)
            ax.set_ylim(6.6, -.6)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.set_xlabel("нс / запрос")
            panel(ax, label+" · "+VOLUMES[j])
    fig.subplots_adjust(left=.085, right=.921, wspace=.81)
    return fig


def grid_panels(axes, samples):
    for i, (d, label) in enumerate(DATASETS.items()):
        for s, kind in enumerate(KINDS):
            for c, n in enumerate(SIZES):
                ax = axes[2*i+s, c]
                panel(ax, f"{label} · {VOLUMES[c]} · {('hits','misses')[s]}")
                yield ax, samples[d, n], s


def variation(samples, number, title, group):
    note = "Точки — 8 повторов. Ящик охватывает средние 50 % наблюдений, черта — медиана. Усы в пределах 1,5 межквартильного размаха."
    fig, axes = canvas(number, title, group, note, 4, 3, height=3.15, width=14)
    for ax, a, s in grid_panels(axes, samples):
        runs = a.trials[s]
        boxes = ax.boxplot(runs.T, widths=.6, showfliers=False, patch_artist=True,
                           medianprops={"color":INK, "lw":1.5},
                           whiskerprops={"color":MUTED}, capprops={"color":MUTED})
        for j, (patch, series) in enumerate(zip(boxes["boxes"], runs)):
            patch.set(facecolor=COLORS[j], alpha=.22, edgecolor=COLORS[j])
            ax.scatter(j+1+np.linspace(-.2,.2,len(series)), series, color=COLORS[j],
                       s=14, edgecolor="white", lw=.4, zorder=3)
        ax.set_xticks(range(1,8), ["B-tree", *SEGMENTS], fontsize=8)
        ax.set_xlabel("B-tree и LI с числом участков S")
        ax.set_ylabel("нс / запрос")
    return fig


def model_size(samples, number, title, group):
    sizes = np.array([a.memory["index_bytes"][1:] for a in samples.values()])
    if not np.all(sizes == sizes[0]):
        raise ValueError("Размеры моделей на разных выборках различаются. Нужно сравнить их отдельно")
    note = "Все шесть выборок. Четыре числовых массива занимают 32 байта на участок. Подписи над столбцами — полный размер."
    legend = [Patch(color=TEAL, label="Числовые параметры"), Patch(color=BLUE, label="Обёртки и заголовки")]
    fig, axes = canvas(number, title, group, note, 1, 1, legend, height=4.3, width=12.4)
    ax = axes[0,0]
    params = np.array(SEGMENTS)*32/1024
    total = sizes[0]/1024
    ax.bar(range(6), params, color=TEAL, width=.63)
    ax.bar(range(6), total-params, bottom=params, color=BLUE, width=.63)
    for i, y in enumerate(total):
        ax.text(i, y+1.35, num(y,2), ha="center", weight="bold")
    ax.set_xticks(range(6), SEGMENTS)
    ax.set(xlabel="Число участков S", ylabel="Размер модели, КиБ", ylim=(0, max(total)*1.13))
    return fig


def memory_deltas(samples, number, title, group):
    palette = (BLUE, TEAL, "#b36b16")
    legend = [Patch(color=c, label=l) for c,l in zip(palette, ("Размер структуры", "Медиана ΔRSS", "Медиана ΔUSS"))]
    note = "Дерево слева в МиБ, модель справа в КиБ. Изменения памяти процесса равны разности снимков после и до построения."
    fig, axes = canvas(number, title, group, note, 3, 2, legend, height=3.45, width=14)
    for c, (d, label) in enumerate(DATASETS.items()):
        for row, n in enumerate(SIZES):
            host = axes[row,c]
            host.set_axis_off()
            tree = host.inset_axes([0, 0, .195, 1])
            model = host.inset_axes([.39, 0, .61, 1])
            mem = samples[d,n].memory
            panel(tree, label+" · "+VOLUMES[row], "МиБ")
            model.set_ylabel("КиБ")
            for ax in (tree, model):
                ax.set_axisbelow(True)
                ax.grid(axis="y", color=GRID)
                ax.axhline(0, color=MUTED, lw=.8)
                ax.yaxis.set_major_formatter(FuncFormatter(tick))
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.tick_params(labelsize=8)
            for i, field in enumerate(("index_bytes", "median_rss_delta_bytes", "median_uss_delta_bytes")):
                values = mem[field]
                tree.bar((i-1)*.26, values[0]/MIB, width=.24, color=palette[i])
                model.bar(np.arange(6)+(i-1)*.26, values[1:]/1024, width=.24, color=palette[i])
            tree.set_xticks([0], ["B-tree"])
            model.set_xticks(range(6), SEGMENTS)
            model.set_xlabel("LI · число участков S")
    return fig


def percentages(samples, number, title, group):
    exact = number == 20
    field = "exact_prediction_pct" if exact else "expansion_pct"
    note = ("Доля запросов с точным прогнозом до уточнения, %. Цветовая шкала нелинейная, в ячейках указаны проценты."
            if exact else "Доля запросов с расширением окна среди открывших окно, %. В ячейках указаны проценты, включая нули.")
    fig, axes = canvas(number, title, group, note, 2, 2, height=2.7)
    vmax = max(a.quality[field].max() for a in samples.values())
    norm = mpl.colors.PowerNorm(.35 if exact else 1, vmin=0, vmax=vmax or 1)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("ocean", ["#f1f6fa","#9cded2",TEAL,"#123957"])
    for c, (d, label) in enumerate(DATASETS.items()):
        for s, ax in enumerate(axes[:,c]):
            z = np.array([samples[d,n].quality[field][s] for n in SIZES])
            ax.grid(False)
            ax.imshow(z, aspect="auto", cmap=cmap, norm=norm)
            ax.set_xticks(range(6), SEGMENTS)
            ax.set_yticks(range(3), VOLUMES)
            ax.set_xlabel("Число участков S")
            panel(ax, label+" · "+KINDS[s].lower())
            for (i,j), v in np.ndenumerate(z):
                ax.text(j, i, num(v,3) if v else "0", va="center", ha="center",
                        fontsize=9, color="white" if norm(v)>.58 else INK)
    return fig


def scatter(samples, number, title, group):
    xlabel = {24:"MAE, позиций", 25:"Размер окна, элементов",
              26:"Размер структуры, КиБ", 27:"Построение, мс"}[number]
    note = "Одна точка — одна конфигурация. По горизонтали логарифмическая шкала. По вертикали медиана полного поиска."
    fig, axes = canvas(number, title, group, note, 4, 3, methods_legend(number>=26, dots=True),
                       height=3.1, width=14)
    for ax, a, s in grid_panels(axes, samples):
        if number in (24,25):
            field = "mae" if number == 24 else "mean_window"
            values = a.quality[field][s]
        else:
            values = a.memory["index_bytes"]/1024 if number == 26 else a.builds
        times = a.times[s]
        for j, x in enumerate(values, start=int(number<26)):
            ax.scatter(x, times[j], marker=MARKERS[j], s=55, c=COLORS[j],
                       lw=.6, edgecolor="white", zorder=4)
        log_axis(ax, "x")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("нс / запрос")
        ax.grid(axis="x", color=GRID, lw=.8)
    return fig


def total_time(samples, number, title, group):
    note = "Расчёт для 10 млн ключей и 2 048 участков. Время = построение + число запросов × медиана поиска. Все варианты в таблице."
    fig, axes = canvas(number, title, group, note, 2, 2, [key("B-tree", TREE, ""), key("LI 2 048", TEAL, "")],
                       height=3.5)
    for c, (d, label) in enumerate(DATASETS.items()):
        a = samples[d, SIZES[-1]]
        for s, ax in enumerate(axes[:,c]):
            t = a.times[s]
            ms = a.builds
            q, _ = break_even(ms[0], ms[-1], t[0], t[-1])
            x = np.array([0, 1.55*q if q else 30e6])
            for j, color in ((0, TREE), (-1, TEAL)):
                ax.plot(x/1e6, ms[j]/1000+x*t[j]/1e9, color=color, lw=2.2)
            if q:
                y = ms[0]/1000+q*t[0]/1e9
                ax.vlines(q/1e6, 0, y, color=MUTED, ls="--", lw=1.1)
                ax.scatter(q/1e6, y, s=40, color=INK, zorder=3)
                ax.annotate(num(q/1e6,2)+" млн", (q/1e6,y), xytext=(-10,12), ha="right",
                            textcoords="offset points", weight="bold")
            ax.set(xlim=(0,x[-1]/1e6), ylim=(0,None), xlabel="Запросов, млн")
            panel(ax, label+" · "+KINDS[s].lower(), "Общее время, с")
    return fig


#Номер, папка, имя файла, заголовок, функция
PLOTS = [
    (1, "data", "positions", "Позиции ключей в отсортированном массиве", by_keys),
    (2, "data", "gaps", "Расстояния между соседними ключами", by_keys),
    (3, "data", "normalized", "Сопоставление распределений ключей", by_keys),
    (4, "search", "search_size", "Время поиска при росте массива", by_size),
    (5, "search", "search_segments", "Время поиска при разном числе участков", by_segment),
    (6, "search", "speed_ratio", "Относительная скорость поиска", by_segment),
    (7, "search", "hits_misses", "Поиск существующих и отсутствующих ключей", comparison),
    (8, "search", "boxplots", "Разброс времени поиска по повторам", variation),
    (9, "build", "build_size", "Время построения при росте массива", by_size),
    (10, "build", "training", "Время обучения модели", by_segment),
    (11, "build", "build_ratio", "Относительная скорость построения", by_segment),
    (12, "memory", "index", "Размер дополнительной структуры индекса", by_size),
    (13, "memory", "lookup", "Объём данных для самостоятельного поиска", by_size),
    (14, "memory", "model_size", "Из чего складывается размер модели", model_size),
    (15, "memory", "peak", "Пиковое потребление памяти процессом", by_segment),
    (16, "memory", "deltas", "Размер структуры и изменение памяти процесса", memory_deltas),
    (17, "memory", "lookup_ratio", "Отношение объёмов данных для поиска", by_size),
    (18, "model", "mae", "Средняя абсолютная ошибка прогноза", by_segment),
    (19, "model", "max_error", "Максимальная ошибка прогноза", by_segment),
    (20, "model", "exact", "Доля точных прогнозов позиции", percentages),
    (21, "model", "window", "Средняя ширина начального окна поиска", by_segment),
    (22, "model", "expansion", "Частота расширения окна поиска", percentages),
    (23, "model", "nmae", "Ошибка прогноза относительно длины массива", by_segment),
    (24, "relations", "mae_search", "Ошибка прогноза и время поиска", scatter),
    (25, "relations", "window_search", "Ширина окна и время поиска", scatter),
    (26, "relations", "memory_search", "Размер индекса и время поиска", scatter),
    (27, "relations", "build_search", "Построение индекса и время поиска", scatter),
    (28, "relations", "total_time", "Суммарное время построения и поиска", total_time),
]


def run():
    samples = {(d,n): load_sample(d,n) for d in DATASETS for n in SIZES}
    export_tables(samples.values(), OUTPUT / "tables")
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": MUTED, "axes.labelpad": 6, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.spines.top": False, "axes.spines.bottom": False,
        "axes.spines.left": False, "axes.spines.right": False,
        "svg.hashsalt": "learned-index",
    })
    for number, group, name, title, draw in PLOTS:
        path = OUTPUT / group / f"{number:02}_{name}"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig = draw(samples, number, title, group)
        try:
            fig.savefig(path.with_suffix(".png"), dpi=300)
            fig.savefig(path.with_suffix(".svg"), metadata={"Date":None})
        finally:
            plt.close(fig)
        print(path.name, flush=True)
    print(OUTPUT)


if __name__ == "__main__":
    run()
