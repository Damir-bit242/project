"""
Дашборд «Цены на моторное топливо в регионах России».

Данные (лежат рядом с app.py):
  fuel_prices_selenium_v2.csv — цены ЕМИСС (emiss_parser.py)
  russia_regions.geojson      — границы 85 субъектов (make_geojson.py)
  refineries.csv              — НПЗ из Википедии (npz_parser.py)
  region_refinery.csv         — удалённость регионов от НПЗ (distances.py)
  region_centers.csv          — центры регионов (centers_parser.py), для вкладок «Анализ» и «Кризис 2026»
  events.csv                  — даты атак БПЛА на НПЗ (необязательно; без него слой атак не показывается)

Запуск: streamlit run app.py
"""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Цены на топливо", layout="wide")

PRICES_FILE = "fuel_prices_selenium_v2.csv"
FUELS = ["АИ-92", "АИ-95", "АИ-98 и выше", "Дизель"]
MIN_CAPACITY = 1.0          # млн т — те же заводы, что в distances.py
# карту можно приближать колёсиком мыши и двигать перетаскиванием; двойной щелчок — вернуть всю Россию.
# В панели над картой оставляем только «приблизить», «отдалить», «вся карта» и «сохранить картинку»
MAP_CONFIG = {"scrollZoom": True, "doubleClick": "reset", "displaylogo": False, "displayModeBar": True,
              "modeBarButtonsToRemove": ["pan2d", "select2d", "lasso2d", "hoverClosestGeo"],
              "toImageButtonOptions": {"format": "png", "filename": "карта_цен", "scale": 2},
              # контур мира для Plotly берём из своей папки static/, а не с cdn.plot.ly — карта работает без интернета
              "topojsonURL": "app/static/"}
FUEL_COLORS = {"АИ-92": "#4C9BE8", "АИ-95": "#F5A524", "АИ-98 и выше": "#36C2A0", "Дизель": "#B48CF2"}
OWN_COLORS = {"да": "#4C9BE8", "нет": "#F5A524"}     # свой НПЗ есть / нет (синий/оранжевый различимы при дальтонизме)
MAP_METRICS = ["Цена, руб./л", "Рост с начала периода, %", "Изменение к прошлому месяцу, %"]
ATTACK_COLOR = "#FF5A5F"     # атаки на НПЗ
RADIUS = 500                 # км: «атакованный НПЗ рядом с регионом»
# в events.csv три уфимских завода Башнефти записаны одной строкой — на карте ставим их на место крупнейшего
EVENT_ALIASES = {"Уфимская группа НПЗ (Башнефть)": "Башнефть-Уфанефтехим"}


def albers(lat, lon):
    """Переводит широту и долготу в ту же проекцию, в которой сохранены границы регионов
    (коническая равновеликая Альберса для России, как в make_geojson.py).
    Нужна, чтобы точки НПЗ легли на карту точно на свои места."""
    a, e2 = 6378137.0, 0.00669437999014                # эллипсоид WGS84
    e = np.sqrt(e2)

    def q(phi):
        s = np.sin(phi)
        return (1 - e2) * (s / (1 - e2 * s ** 2) - np.log((1 - e * s) / (1 + e * s)) / (2 * e))

    def m(phi):
        return np.cos(phi) / np.sqrt(1 - e2 * np.sin(phi) ** 2)

    p1, p2, l0 = np.radians(52), np.radians(64), np.radians(100)
    n = (m(p1) ** 2 - m(p2) ** 2) / (q(p2) - q(p1))
    c = m(p1) ** 2 + n * q(p1)
    rho0 = a * np.sqrt(c - n * q(0.0)) / n
    rho = a * np.sqrt(c - n * q(np.radians(lat))) / n
    theta = n * (np.radians(lon) - l0)
    x, y = rho * np.sin(theta), rho0 - rho * np.cos(theta)
    return x / 111320, y / 111320 - 60


def chaddock(r):
    """Сила связи по шкале Чеддока."""
    r = abs(r)
    for limit, text in [(0.1, "нет"), (0.3, "слабая"), (0.5, "умеренная"), (0.7, "заметная"), (0.9, "высокая")]:
        if r < limit:
            return text
    return "очень высокая"


def card(col, *args, **kwargs):
    """Карточка-показатель в рамке (как на макете)."""
    col.metric(*args, border=True, **kwargs)


def to_csv(frame):
    """CSV для скачивания: разделитель «;» и кодировка с меткой — так файл
    сразу открывается в русском Excel по столбцам."""
    return frame.to_csv(index=False, sep=";", encoding="utf-8-sig").encode("utf-8-sig")


@st.cache_data
def load_data():
    df = pd.read_csv(PRICES_FILE, parse_dates=["Дата"], encoding="utf-8-sig")
    gj = json.load(open("russia_regions.geojson", encoding="utf-8"))
    subjects = sorted(f["properties"]["region"] for f in gj["features"])
    short = {f["properties"]["region"]: f["properties"]["short"] for f in gj["features"]}

    ref = pd.read_csv("refineries.csv", encoding="utf-8-sig")
    ref = ref[(ref["Мощность, млн т"] >= MIN_CAPACITY) & ref["Широта"].notna()].copy()
    ref["x"], ref["y"] = albers(ref["Широта"].values, ref["Долгота"].values)

    dist = pd.read_csv("region_refinery.csv", encoding="utf-8-sig").set_index("Регион")

    # атаки на НПЗ: дата, завод, регион; координаты и мощность берём из refineries.csv
    try:
        ev = pd.read_csv("events.csv", parse_dates=["Дата"], encoding="utf-8-sig")
    except FileNotFoundError:
        ev = pd.DataFrame(columns=["Дата", "НПЗ", "Регион", "Событие", "Источник"])
    all_ref = pd.read_csv("refineries.csv", encoding="utf-8-sig").set_index("НПЗ")
    key = ev["НПЗ"].replace(EVENT_ALIASES)
    ev["Мощность, млн т"] = key.map(all_ref["Мощность, млн т"])
    ev.loc[ev["НПЗ"] == "Уфимская группа НПЗ (Башнефть)", "Мощность, млн т"] = all_ref.loc[
        ["Башнефть-Уфанефтехим", "Башнефть-УНПЗ", "Ново-Уфимский НПЗ (Новойл)"], "Мощность, млн т"].sum()
    ev["Широта"], ev["Долгота"] = key.map(all_ref["Широта"]), key.map(all_ref["Долгота"])
    ok = ev["Широта"].notna()
    ev.loc[ok, "x"], ev.loc[ok, "y"] = albers(ev.loc[ok, "Широта"].values, ev.loc[ok, "Долгота"].values)
    ev["Месяц"] = ev["Дата"].dt.to_period("M").dt.to_timestamp()
    return df, gj, subjects, short, ref, dist, ev


df, gj, subjects, short, ref, dist, events = load_data()
subj = df[df["Регион"].isin(subjects)].copy()   # только 85 субъектов, без городов и округов
subj["Субъект"] = subj["Регион"].map(short)     # короткое название для таблиц и подсказок
dates = sorted(subj["Дата"].dt.date.unique())


try:                       # для p-value нужен scipy; без него вкладка «Анализ» работает без p-value
    from scipy.stats import mannwhitneyu, pearsonr, spearmanr
    SCIPY = True
except ImportError:
    SCIPY = False


def correlate(x, y):
    """Пирсон и Спирмен (Спирмен = Пирсон по рангам) и их p-value, если есть scipy."""
    rp, rs = x.corr(y), x.rank().corr(y.rank())
    pp = pearsonr(x, y)[1] if SCIPY else None
    ps = spearmanr(x, y)[1] if SCIPY else None
    return rp, pp, rs, ps


FEATURE_HELP = """
- **Расстояние до ближайшего НПЗ, км** — от административного центра региона до ближайшего НПЗ мощностью от 1 млн т/год (по прямой).
- **Мощность НПЗ в регионе / в радиусе 500 км, млн т** — суммарная мощность заводов в самом регионе / в радиусе 500 км от центра.
- **Широта и долгота центра** — координаты административного центра (долгота показывает, насколько регион на востоке).
- **Цена 01.2022 / средняя за 2025 год / сейчас, ₽** — цена выбранного топлива.
- **Рост 2022–2025, %** — с января 2022 по декабрь 2025 года.
- **Волатильность 2022–2025, %** — стандартное отклонение месячных изменений цены: насколько цена «скакала».
- **Скачок май–июль 2026, %** — рост цены за кризисное лето 2026 года.
- **Рост за весь период, %** — с января 2022 по последний месяц данных.
"""


@st.cache_data
def region_features(fuel):
    """Показатели 85 субъектов для вкладки «Анализ»."""
    D = pd.Timestamp
    p = subj.pivot_table(index="Регион", columns="Дата", values=fuel).sort_index(axis=1)
    last = p.columns[-1]
    f = pd.DataFrame(index=sorted(subjects))
    f["Субъект"] = [short[r] for r in f.index]
    f["Свой НПЗ"] = dist["Свой НПЗ"]
    f["Расстояние до ближайшего НПЗ, км"] = dist["Расстояние до ближайшего НПЗ, км"]
    f["Мощность НПЗ в регионе, млн т"] = dist["Мощность НПЗ в регионе, млн т"]
    f["Мощность НПЗ в радиусе 500 км, млн т"] = dist["Мощность НПЗ в радиусе 500 км, млн т"]
    try:
        cen = pd.read_csv("region_centers.csv", encoding="utf-8-sig").set_index("Регион")
        f["Широта центра"], f["Долгота центра"] = cen["Широта"], cen["Долгота"]
    except FileNotFoundError:
        pass
    f["Цена 01.2022, ₽"] = p.get(D("2022-01-01"))
    f["Средняя цена за 2025 год, ₽"] = p.loc[:, D("2025-01-01"):D("2025-12-01")].mean(axis=1)
    f["Цена сейчас, ₽"] = p[last]
    f["Рост 2022–2025, %"] = (p.get(D("2025-12-01")) / p.get(D("2022-01-01")) - 1) * 100
    f["Рост за весь период, %"] = (p[last] / p.iloc[:, 0] - 1) * 100
    f["Волатильность 2022–2025, %"] = (p.pct_change(axis=1) * 100).loc[:, :D("2025-12-01")].std(axis=1)
    f["Скачок май–июль 2026, %"] = (p.get(D("2026-07-01")) / p.get(D("2026-05-01")) - 1) * 100
    return f.round(3)


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


@st.cache_data
def attacks_monthly(fuel):
    """По месяцам: рост цены по России, рост сверх обычного для этого месяца и мощность атакованных НПЗ."""
    rf = df[df["Регион"].str.startswith("Российская Федерация")].groupby("Дата")[fuel].first().sort_index()
    g = rf.pct_change() * 100
    plants = events.drop_duplicates(["Месяц", "НПЗ"])          # завод считаем один раз в месяц
    m = pd.DataFrame({"Рост цены, %": g,
                      "Атакованных НПЗ": plants.groupby("Месяц").size(),
                      "Мощность атакованных НПЗ, млн т": plants.groupby("Месяц")["Мощность, млн т"].sum()},
                     index=rf.index).fillna({"Атакованных НПЗ": 0, "Мощность атакованных НПЗ, млн т": 0})
    # «обычный» рост — средний рост в том же календарном месяце других лет 2022–2025
    m["Обычный рост, %"] = [g[(g.index.month == d.month) & (g.index.year != d.year) & (g.index.year <= 2025)].mean()
                            for d in m.index]
    m["Сверх обычного, п.п."] = m["Рост цены, %"] - m["Обычный рост, %"]
    return m


@st.cache_data
def attack_groups(fuel):
    """Регионы: рост цены май→июль 2026 и 2025, близость к НПЗ, атакованным в мае–июле 2026."""
    D = pd.Timestamp
    p = subj.pivot_table(index="Регион", columns="Дата", values=fuel)
    r = pd.DataFrame({"Субъект": [short[i] for i in p.index],
                      "Рост 2026, %": (p[D("2026-07-01")] / p[D("2026-05-01")] - 1) * 100,
                      "Рост 2025, %": (p[D("2025-07-01")] / p[D("2025-05-01")] - 1) * 100}, index=p.index)
    hit = events[(events["Дата"] >= "2026-05-01") & (events["Дата"] <= "2026-07-31")]
    r["Атакован НПЗ в самом регионе"] = np.where(r.index.isin(hit["Регион"]), "да", "нет")
    plants = hit.drop_duplicates("НПЗ").dropna(subset=["Широта"])
    try:
        cen = pd.read_csv("region_centers.csv", encoding="utf-8-sig").set_index("Регион").reindex(r.index)
        d = haversine(cen["Широта"].values[:, None], cen["Долгота"].values[:, None],
                      plants["Широта"].values[None, :], plants["Долгота"].values[None, :])
        r["Ближайший атакованный НПЗ"] = plants["НПЗ"].values[d.argmin(1)]
        r["Расстояние до него, км"] = d.min(1).round()
        r[f"Атакованный НПЗ ближе {RADIUS} км"] = np.where(r["Расстояние до него, км"] <= RADIUS, "да", "нет")
    except FileNotFoundError:
        pass
    monthly = (p.loc[:, D("2025-12-01"):].pct_change(axis=1).iloc[:, 1:] * 100)
    return r.dropna(subset=["Рост 2026, %", "Рост 2025, %"]), monthly


WINDOW = 36                                  # месяцев для обучения модели «цена без скачка»
SHOCK_START = pd.Timestamp("2026-06-01")     # первый месяц скачка


def design(index):
    """Признаки модели: константа, номер месяца (тренд), 11 фиктивных переменных месяцев (сезонность)."""
    t = np.array([(d.year - 2022) * 12 + d.month for d in index], float)
    months = np.array([[1.0 if d.month == m else 0.0 for m in range(2, 13)] for d in index])
    return np.column_stack([np.ones(len(index)), t, months])


def no_shock_forecast(series, last_train, until):
    """Модель ln(цена) = тренд + сезонность, обученная на WINDOW месяцах до last_train,
    продлённая до until. Возвращает прогноз в рублях и стандартную ошибку остатков (в логарифмах)."""
    s = series.dropna()
    train = s[(s.index <= last_train) & (s.index > last_train - pd.DateOffset(months=WINDOW))]
    if len(train) < WINDOW * 0.8:
        return None, None
    X = design(train.index)
    coef, *_ = np.linalg.lstsq(X, np.log(train.values), rcond=None)
    sigma = (np.log(train.values) - X @ coef).std(ddof=X.shape[1])
    idx = pd.date_range(train.index[0], until, freq="MS")
    return pd.Series(np.exp(design(idx) @ coef), idx), sigma


@st.cache_data
def rf_series(fuel):
    return df[df["Регион"].str.startswith("Российская Федерация")].groupby("Дата")[fuel].first().sort_index()


@st.cache_data
def crisis_anomalies(fuel):
    """Для каждого региона: отклонение факта от прогноза «без скачка» в июне–сентябре 2026, %."""
    p = subj.pivot_table(index="Регион", columns="Дата", values=fuel).sort_index(axis=1)
    last = p.columns[-1]
    rows = {}
    for reg, s in p.iterrows():
        fc, sigma = no_shock_forecast(s, SHOCK_START - pd.DateOffset(months=1), last)
        if fc is None:
            continue
        row = {m.strftime("%m.%Y"): (s[m] / fc[m] - 1) * 100 for m in pd.date_range(SHOCK_START, last, freq="MS")}
        row["Обычный разброс (2σ), %"] = (np.exp(2 * sigma) - 1) * 100
        rows[reg] = row
    return pd.DataFrame(rows).T


@st.cache_data
def robustness(fuel):
    """Связь цены с расстоянием до НПЗ и наличием своего НПЗ в разные периоды."""
    p = subj.pivot_table(index="Регион", columns="Дата", values=fuel).sort_index(axis=1)
    periods = {"2023 год": ("2023-01-01", "2023-12-01"), "2024 год": ("2024-01-01", "2024-12-01"),
               "январь–июль 2025": ("2025-01-01", "2025-07-01"), "2025 год": ("2025-01-01", "2025-12-01"),
               "июль–сентябрь 2026 (кризис)": ("2026-07-01", "2026-09-01")}
    rows = []
    for name, (a, b) in periods.items():
        d = dist.join(p.loc[:, pd.Timestamp(a):pd.Timestamp(b)].mean(axis=1).rename("Цена")).dropna(subset=["Цена"])
        x, y = d["Расстояние до ближайшего НПЗ, км"], d["Цена"]
        own, other = y[d["Свой НПЗ"] == "да"], y[d["Свой НПЗ"] == "нет"]
        rows.append({"Период": name, "Спирмен ρ": x.rank().corr(y.rank()),
                     "p (Спирмен)": spearmanr(x, y)[1] if SCIPY else None,
                     "Медиана: свой НПЗ, ₽": own.median(), "Медиана: нет НПЗ, ₽": other.median(),
                     "Разница, ₽": other.median() - own.median(),
                     "p (Манн–Уитни)": mannwhitneyu(own, other)[1] if SCIPY else None})
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner="Строю карту…")
def build_animated_map(fuel, metric, show_ref, own_scale, show_attacks=False):
    """Карта с анимацией по месяцам. Все месяцы передаются в браузер сразу,
    поэтому ползунок и кнопка «▶» работают без перезагрузки страницы."""
    p = subj.pivot_table(index="Регион", columns="Дата", values=fuel).sort_index(axis=1)
    if metric == MAP_METRICS[0]:
        v = p
        scale, rng, fmt = "RdYlGn_r", (np.nanpercentile(v, 2), np.nanpercentile(v, 98)), ":.2f"
    elif metric == MAP_METRICS[1]:
        v = (p.div(p.iloc[:, 0], axis=0) - 1) * 100
        scale, rng, fmt = "Reds", (0, np.nanpercentile(v, 98)), ":+.1f"
    else:
        v = p.pct_change(axis=1) * 100
        lim = np.nanpercentile(np.abs(v.values), 98)
        scale, rng, fmt = "RdBu_r", (-lim, lim), ":+.1f"
    # own_scale=False — одна шкала на все месяцы (цвета разных месяцев сравнимы между собой);
    # own_scale=True  — у каждого месяца своя шкала (видно, какие регионы дешевле или дороже
    #                   в этом месяце, но цвета разных месяцев сравнивать нельзя)

    def month_range(col):
        x = v[col].dropna()
        if x.empty:
            return rng
        if metric == MAP_METRICS[2]:
            lim_m = max(np.nanpercentile(np.abs(x), 95), 0.5)
            return -lim_m, lim_m
        return np.nanpercentile(x, 5), np.nanpercentile(x, 95)

    long = v.stack().rename("Значение").reset_index()
    long["Месяц"] = long["Дата"].dt.strftime("%m.%Y")
    long["Субъект"] = long["Регион"].map(short)

    fig = px.choropleth(
        long, geojson=gj, locations="Регион", featureidkey="properties.region",
        color="Значение", animation_frame="Месяц", color_continuous_scale=scale, range_color=rng,
        hover_name="Субъект", hover_data={"Значение": fmt, "Регион": False, "Месяц": True},
        labels={"Значение": metric.split(",")[-1].strip()},
    )
    if show_ref:
        fig.add_trace(go.Scattergeo(
            lon=ref["x"], lat=ref["y"], mode="markers", name="НПЗ",
            # кружки полупрозрачные и чуть меньше, чтобы под ними было видно цвет региона
            marker=dict(size=4 + 3.6 * np.sqrt(ref["Мощность, млн т"]), color="#1f4e79",
                        line=dict(width=1, color="white"), opacity=0.6),
            text=ref["НПЗ"] + "<br>" + ref["Владелец"].fillna("") + "<br>"
                 + ref["Мощность, млн т"].map("{:.1f} млн т в год".format),
            hoverinfo="text", showlegend=False,
        ))

    # Слой атак: в каждом кадре — заводы, атакованные в этом месяце (красные крестики)
    def attack_trace(month):
        a = events[(events["Месяц"] == month) & events["x"].notna()]
        a = (a.sort_values("Дата").assign(day=lambda e: e["Дата"].dt.strftime("%d.%m"))
             .groupby("НПЗ").agg(x=("x", "first"), y=("y", "first"), days=("day", ", ".join)).reset_index())
        return go.Scattergeo(lon=a["x"], lat=a["y"], mode="markers", name="Атаки на НПЗ", showlegend=False,
                             marker=dict(symbol="x", size=14, color=ATTACK_COLOR,
                                         line=dict(width=2, color=ATTACK_COLOR)),
                             text="<b>" + a["НПЗ"] + "</b><br>атака БПЛА: " + a["days"], hoverinfo="text")

    if show_attacks:
        fig.add_trace(attack_trace(v.columns[-1]))
        k = len(fig.data) - 1
        for fr in fig.frames:
            month = pd.to_datetime(fr.name, format="%m.%Y")
            fr.data = [fr.data[0], attack_trace(month)]
            fr.traces = [0, k]

    # Plotly по умолчанию кладёт границы регионов (GeoJSON, ~0,4 МБ) в каждый из 57 кадров —
    # получалось ~25 МБ на одну карту, и браузер долго её загружал. Границы одинаковые
    # во всех кадрах, поэтому оставляем их только в самой карте, а в кадрах — лишь значения.
    for fr in fig.frames:
        fr.data[0].geojson = None

    # заголовок карты меняется вместе с месяцем
    title = f"{fuel}: {metric[0].lower() + metric[1:]}"
    for fr in fig.frames:
        fr.layout = go.Layout(title_text=f"{title} — {fr.name}")
        if own_scale:
            lo, hi = month_range(pd.Timestamp(pd.to_datetime(fr.name, format="%m.%Y")))
            fr.layout.coloraxis = dict(cmin=lo, cmax=hi)

    # стартуем с последнего месяца
    fig.data[0].z = fig.frames[-1].data[0].z
    fig.data[0].hovertext = fig.frames[-1].data[0].hovertext
    fig.data[0].customdata = fig.frames[-1].data[0].customdata
    slider = fig.layout.sliders[0]
    slider.active = len(fig.frames) - 1
    slider.currentvalue = dict(visible=False)
    for step in slider.steps:                       # подписи под ползунком — только январи
        step.label = "20" + step.label[-2:] if step.label.startswith("01.") else ""

    play = fig.layout.updatemenus[0]
    # «Пуск» — по всем месяцам с первого, 450 мс на месяц
    play.buttons[0].args = [[fr.name for fr in fig.frames],
                            {"frame": {"duration": 450, "redraw": True}, "fromcurrent": False,
                             "transition": {"duration": 150}, "mode": "immediate"}]
    play.buttons[0].label, play.buttons[1].label = "▶ Пуск", "❚❚ Пауза"

    # координаты в файле уже переведены в проекцию для России, поэтому показываем их «как есть».
    # dragmode="pan" — карту можно двигать мышью; uirevision — приближение не сбрасывается,
    # когда меняются настройки над картой
    fig.update_geos(projection_type="equirectangular", fitbounds="locations", visible=False,
                    bgcolor="rgba(0,0,0,0)")
    fig.update_layout(height=600, margin=dict(l=0, r=0, t=40, b=0), dragmode="pan", uirevision="map",
                      title_text=f"{title} — {fig.frames[-1].name}")
    if own_scale:
        fig.layout.coloraxis.cmin, fig.layout.coloraxis.cmax = month_range(v.columns[-1])
    return fig


# ---------- заголовок и фильтры (общие для всех вкладок) ----------
st.title("Цены на моторное топливо в регионах России")
f1, f2, _ = st.columns([2, 2, 3])
region = f1.selectbox("Регион", subjects, index=subjects.index("Омская область"),
                      format_func=lambda r: short[r])
fuel = f2.selectbox("Топливо", FUELS)

tab_reg, tab_hyp, tab_map, tab_npz, tab_crisis, tab_an, tab_about = st.tabs(
    ["Регион", "Гипотезы", "Карта и рейтинг", "НПЗ", "Кризис 2026", "Анализ", "О проекте"])

# ======================================================================
# Вкладка «Регион»
# ======================================================================
with tab_reg:
    d = subj[subj["Регион"] == region].sort_values("Дата")
    s = d[["Дата", fuel]].dropna()
    near = dist.loc[region]

    c1, c2, c3, c4 = st.columns(4)
    if s.empty:
        c1.info(f"Нет данных для «{fuel}».")
    else:
        first, last = s.iloc[0], s.iloc[-1]
        latest = (subj[subj["Дата"] == last["Дата"]][["Регион", fuel]]
                  .dropna().sort_values(fuel).reset_index(drop=True))
        place = latest.index[latest["Регион"] == region][0] + 1
        card(c1, f"{fuel}, {last['Дата']:%m.%Y}", f"{last[fuel]:.2f} ₽")
        card(c2, f"Рост с {first['Дата']:%m.%Y}", f"{(last[fuel] / first[fuel] - 1) * 100:+.1f}%")
        card(c3, "Место по дешевизне", f"{place} из {len(latest)}")
    card(c4, "Ближайший НПЗ", f"{near['Расстояние до ближайшего НПЗ, км']:,} км".replace(",", " "),
              help=f"{near['Ближайший НПЗ']} — от центра региона ({near['Центр'].split(',')[0]})")
    c4.caption(near["Ближайший НПЗ"] + (" · свой НПЗ в регионе" if near["Свой НПЗ"] == "да" else ""))

    st.subheader(f"Динамика цен: {short[region]}")
    long = d.melt(id_vars="Дата", value_vars=FUELS, var_name="Топливо", value_name="Цена").dropna()
    fig_line = px.line(long, x="Дата", y="Цена", color="Топливо", labels={"Цена": "руб./л", "Дата": ""},
                       color_discrete_map=FUEL_COLORS)
    st.plotly_chart(fig_line, width="stretch")

    out = d[["Дата"] + FUELS].copy()
    out["Дата"] = out["Дата"].dt.strftime("%m.%Y")
    st.download_button(f"⬇ Скачать цены: {short[region]} (CSV)", to_csv(out),
                       file_name=f"цены_{short[region]}.csv", mime="text/csv")

# ======================================================================
# Вкладка «Гипотезы»: доказательства трёх гипотез по шагам, как в отчёте
# ======================================================================
def verdict_box(kind, text):
    """Итог проверки гипотезы: зелёная рамка — подтверждается, жёлтая — согласуется частично."""
    (st.success if kind == "ok" else st.warning)(text)


@st.cache_data
def inequality(fuel):
    """Гипотеза 3: разброс цен между регионами по месяцам и перестановка регионов (как раздел 9 analysis.py)."""
    p = subj.pivot_table(index="Регион", columns="Дата", values=fuel).sort_index(axis=1)
    q = p.drop(index=["Республика Крым", "Город федерального значения Севастополь"], errors="ignore")
    spread = pd.DataFrame({
        "коэффициент вариации, все регионы": p.std() / p.mean() * 100,
        "коэффициент вариации без Крыма и Севастополя": q.std() / q.mean() * 100,
        "квартильный коэффициент (не зависит от крайних значений)":
            (p.quantile(0.75) - p.quantile(0.25)) / p.median() * 100,
    })
    tests = {}
    if SCIPY:
        from scipy.stats import levene
        for m in ("05", "07", "09"):
            a, b = pd.Timestamp(f"2025-{m}-01"), pd.Timestamp(f"2026-{m}-01")
            tests[m] = levene(np.log(p[a].dropna()), np.log(p[b].dropna()), center="median")[1]
    before, after = pd.Timestamp("2026-05-01"), pd.Timestamp("2026-09-01")
    places = pd.DataFrame({"Субъект": [short[i] for i in p.index], "май": p[before].rank(method="min"),
                           "сентябрь": p[after].rank(method="min")}, index=p.index).dropna()
    places["Сдвиг"] = places["сентябрь"] - places["май"]
    rho = {}
    for lab, a, b in [("05→09.2025<br>(обычное лето)", "2025-05-01", "2025-09-01"),
                      ("09.2025→05.2026<br>(до кризиса)", "2025-09-01", "2026-05-01"),
                      ("05→09.2026<br>(кризис)", "2026-05-01", "2026-09-01")]:
        x, y = p[pd.Timestamp(a)], p[pd.Timestamp(b)]
        ok = x.notna() & y.notna()
        rho[lab] = x[ok].rank().corr(y[ok].rank())
    return spread, tests, places, rho


with tab_hyp:
    st.markdown(f"Проверка трёх гипотез проекта по шагам. Вид топлива – **{fuel}** (выбирается вверху страницы; "
                "в отчёте используется АИ-92).")
    hyp = st.radio("Гипотеза", ["1. Скачок цен 2026 года связан с атаками БПЛА на НПЗ",
                                "2. Цена зависит от удалённости региона от НПЗ",
                                "3. Кризис 2026 года усилил неравенство цен между регионами"], key="hyp")
    SHADE = dict(x0="2026-05-15", x1="2026-07-20", fillcolor=ATTACK_COLOR, opacity=0.08, line_width=0)

    # ------------------------------------------------------------------ гипотеза 1
    if hyp.startswith("1"):
        rf = rf_series(fuel)
        gr = rf.pct_change() * 100
        st.subheader("Шаг 1. Когда произошёл скачок")
        rf_all = df[df["Регион"].str.startswith("Российская Федерация")].groupby("Дата")[FUELS].first().sort_index()
        fig1 = go.Figure()
        for f in FUELS:
            fig1.add_trace(go.Scatter(x=rf_all.index, y=rf_all[f], name=f, line=dict(color=FUEL_COLORS[f], width=2.5),
                                      hovertemplate="%{x|%m.%Y}: %{y:.2f} ₽"))
        fig1.add_vrect(**SHADE)
        fig1.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="руб./л",
                           legend=dict(orientation="h", y=1.08, x=0))
        fig1.update_xaxes(tickformat="%m.%Y")
        st.plotly_chart(fig1, width="stretch")
        c1, c2, c3 = st.columns(3)
        card(c1, f"Рост {fuel} за весь период", f"{(rf.iloc[-1] / rf.iloc[0] - 1) * 100:+.1f}%",
             help=f"{rf.index[0]:%m.%Y}: {rf.iloc[0]:.2f} ₽ → {rf.index[-1]:%m.%Y}: {rf.iloc[-1]:.2f} ₽")
        card(c2, "Рост за июнь / июль 2026", f"{gr['2026-06-01']:+.1f}% / {gr['2026-07-01']:+.1f}%")
        card(c3, "Средний рост за месяц в 2022–2025", f"{gr.loc['2022-02-01':'2025-12-01'].mean():+.2f}%")

        st.subheader("Шаг 2. Насколько цена выше, чем «должна» быть")
        fc, sigma = no_shock_forecast(rf, SHOCK_START - pd.DateOffset(months=1), rf.index.max())
        view = rf.loc[pd.Timestamp("2024-06-01"):]
        fut = fc.loc[SHOCK_START - pd.DateOffset(months=1):]
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=list(fut.index) + list(fut.index[::-1]),
                                  y=list(fut * np.exp(2 * sigma)) + list((fut * np.exp(-2 * sigma))[::-1]),
                                  mode="lines", fill="toself", fillcolor="rgba(245,165,36,0.15)", line=dict(width=0),
                                  name="обычный разброс (±2σ)", hoverinfo="skip"))
        fig2.add_trace(go.Scatter(x=fut.index, y=fut, mode="lines", name="прогноз «без скачка»",
                                  line=dict(color="#F5A524", dash="dash", width=2.5), hovertemplate="%{x|%m.%Y}: %{y:.2f} ₽"))
        fig2.add_trace(go.Scatter(x=view.index, y=view, mode="lines+markers", name="факт",
                                  line=dict(color="#4C9BE8", width=2.5), hovertemplate="%{x|%m.%Y}: %{y:.2f} ₽"))
        fig2.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="руб./л",
                           legend=dict(orientation="h", y=1.08, x=0))
        fig2.update_xaxes(tickformat="%m.%y")
        st.plotly_chart(fig2, width="stretch")
        jul = pd.Timestamp("2026-07-01")
        c1, c2, c3 = st.columns(3)
        card(c1, "Факт, июль 2026", f"{rf[jul]:.2f} ₽")
        card(c2, "Прогноз «без скачка», июль 2026", f"{fc[jul]:.2f} ₽")
        card(c3, "Скачок к прогнозу", f"{(rf[jul] / fc[jul] - 1) * 100:+.1f}%",
             help=f"на {rf[jul] - fc[jul]:.2f} ₽; обычный разброс модели ±{(np.exp(2 * sigma) - 1) * 100:.1f}%")
        st.caption("Модель ln(цена) = тренд + сезонная поправка месяца, обучена на 36 месяцах до мая 2026 года. "
                   "На летних месяцах 2024 и 2025 годов она ошибается на 1–3 %.")

        st.subheader("Шаг 3. Где скачок сильнее всего (июль 2026)")
        an = crisis_anomalies(fuel)[["07.2026"]].dropna().copy()
        an["Субъект"] = [short[r] for r in an.index]
        hi = float(np.nanpercentile(an["07.2026"], 98))
        z = 20 / (hi + 20)
        fig3 = px.choropleth(an.reset_index(names="Регион"), geojson=gj, locations="Регион",
                             featureidkey="properties.region", color="07.2026", hover_name="Субъект",
                             hover_data={"Регион": False, "07.2026": ":+.1f"},
                             color_continuous_scale=[[0, "#2B6CB0"], [z, "#EDEDED"], [1, "#D7301F"]],
                             range_color=(-20, hi), labels={"07.2026": "к прогнозу, %"})
        fig3.update_geos(projection_type="equirectangular", fitbounds="locations", visible=False,
                         bgcolor="rgba(0,0,0,0)")
        fig3.update_layout(height=460, margin=dict(l=0, r=0, t=10, b=0), dragmode="pan")
        st.plotly_chart(fig3, width="stretch", config=MAP_CONFIG)
        c1, c2, c3 = st.columns(3)
        card(c1, "Медиана по регионам", f"{an['07.2026'].median():+.1f}%")
        top = an["07.2026"].nlargest(6)
        card(c2, f"Сильнее всего: {short[top.index[0]]}", f"{top.iloc[0]:+.0f}%",
             help="Далее: " + ", ".join(f"{short[r]} {v:+.0f}%" for r, v in top.iloc[1:].items()))
        low = an["07.2026"].nsmallest(5)
        card(c3, f"Меньше всего: {short[low.index[0]]}", f"{low.iloc[0]:+.1f}%",
             help="Далее: " + ", ".join(f"{short[r]} {v:+.1f}%" for r, v in low.iloc[1:].items()))

        if not events.empty:
            st.subheader("Шаг 4. Совпадает ли скачок с атаками на НПЗ")
            am = attacks_monthly(fuel)
            fig4 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, row_heights=[0.55, 0.45],
                                 subplot_titles=("Рост цены сверх обычного для этого месяца, п.п.",
                                                 "Суммарная мощность атакованных в этом месяце НПЗ, млн т в год"))
            exc = am["Сверх обычного, п.п."]
            fig4.add_trace(go.Bar(x=am.index, y=exc, marker_color=np.where(exc > 0, ATTACK_COLOR, "#4C9BE8"),
                                  hovertemplate="%{x|%m.%Y}: %{y:+.1f} п.п.<extra></extra>", showlegend=False),
                           row=1, col=1)
            fig4.add_trace(go.Bar(x=am.index, y=am["Мощность атакованных НПЗ, млн т"], marker_color="#9AA8B7",
                                  hovertemplate="%{x|%m.%Y}: %{y:.0f} млн т<extra></extra>", showlegend=False),
                           row=2, col=1)
            fig4.update_layout(height=460, margin=dict(l=0, r=0, t=40, b=0), bargap=0.15)
            fig4.update_xaxes(tickformat="%m.%Y")
            st.plotly_chart(fig4, width="stretch")
            both = am.dropna(subset=["Сверх обычного, п.п."])
            x0, y0 = both["Мощность атакованных НПЗ, млн т"], both["Сверх обычного, п.п."]
            rs0 = x0.rank().corr(y0.rank())
            ps0 = spearmanr(x0, y0)[1] if SCIPY else None
            lag = am["Мощность атакованных НПЗ, млн т"].shift(1).loc[both.index]   # атаки в прошлом месяце
            ok = lag.notna()
            rs1 = lag[ok].rank().corr(y0[ok].rank())
            c1, c2, c3 = st.columns(3)
            card(c1, "Связь «мощность атак → рост сверх обычного»", f"ρ = {rs0:+.2f}",
                 help="Спирмен по месяцам" + ("" if ps0 is None else f"; p = {ps0:.3f}"))
            card(c2, "То же со сдвигом на месяц", f"ρ = {rs1:+.2f}")
            card(c3, "Сверх обычного: июнь / июль / август 2026",
                 f"{exc['2026-06-01']:+.1f} / {exc['2026-07-01']:+.1f} / {exc['2026-08-01']:+.1f}")
            st.caption("п.п. — процентные пункты, разница двух процентов: рост за месяц минус обычный рост "
                       "в этом же месяце 2022–2025 годов.")
            verdict_box("partly", "**Вывод: гипотеза согласуется с данными.** Оба эпизода резкого роста цен сверх обычного "
                        "(осень 2025 года и июнь–июль 2026 года) совпадают с пиками атак на НПЗ, связь по месяцам "
                        f"умеренная (ρ = {rs0:.2f}" + ("" if ps0 is None else f", p = {ps0:.3f}") + "). Но в августе–"
                        "сентябре 2026 года атаки продолжались без нового роста цен, а на цены влияли и другие факторы "
                        "(налоги, экспорт, биржа). Поэтому атаки — вероятный пусковой фактор скачка, но не единственная "
                        "причина; корреляция не доказывает причинную связь.")

    # ------------------------------------------------------------------ гипотеза 2
    elif hyp.startswith("2"):
        st.subheader("Шаг 1. Обычный режим: цена за 2025 год и расстояние до ближайшего НПЗ")
        p25 = subj[subj["Дата"].dt.year == 2025].groupby("Регион")[fuel].mean()
        d25 = dist.join(p25.rename("Цена"), how="inner").dropna(subset=["Цена"])
        d25["Субъект"] = [short[r] for r in d25.index]
        xc = "Расстояние до ближайшего НПЗ, км"
        fig5 = px.scatter(d25, x=xc, y="Цена", color="Свой НПЗ", log_x=True, color_discrete_map=OWN_COLORS,
                          hover_name="Субъект", hover_data={xc: ":,", "Цена": ":.2f", "Свой НПЗ": False},
                          labels={"Цена": f"{fuel}, средняя цена за 2025 год, руб./л",
                                  xc: "Расстояние до ближайшего НПЗ, км (логарифмическая шкала)"})
        fig5.update_traces(marker=dict(size=9, line=dict(width=0.5, color="#0E141B")))
        fig5.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="Свой НПЗ")
        st.plotly_chart(fig5, width="stretch")
        r_s25, r_p25 = d25[xc].rank().corr(d25["Цена"].rank()), d25[xc].corr(d25["Цена"])
        cap = "Мощность НПЗ в радиусе 500 км, млн т"
        r_cap = d25[cap].rank().corr(d25["Цена"].rank()) if cap in d25 else None
        c1, c2, c3 = st.columns(3)
        card(c1, "Спирмен ρ: расстояние ↔ цена", f"{r_s25:+.2f}", help=f"{chaddock(r_s25)} связь")
        card(c2, "Пирсон r", f"{r_p25:+.2f}", help="завышен несколькими дальними дорогими регионами Дальнего Востока")
        if r_cap is not None:
            card(c3, "Спирмен ρ: мощность НПЗ в 500 км ↔ цена", f"{r_cap:+.2f}")

        st.subheader("Шаг 2. Устойчива ли связь в разные годы")
        rb = robustness(fuel)
        fig6 = make_subplots(rows=1, cols=2, horizontal_spacing=0.18,
                             subplot_titles=("Спирмен ρ: расстояние ↔ цена", "Без своего НПЗ дороже, ₽ (медианы)"))
        colors = [ATTACK_COLOR if "кризис" in pname else "#4C9BE8" for pname in rb["Период"]]
        fig6.add_trace(go.Bar(y=rb["Период"], x=rb["Спирмен ρ"], orientation="h", marker_color=colors,
                              text=[f"{v:.2f}" for v in rb["Спирмен ρ"]], textposition="outside", showlegend=False,
                              hovertemplate="%{y}: ρ = %{x:.2f}<extra></extra>"), row=1, col=1)
        fig6.add_trace(go.Bar(y=rb["Период"], x=rb["Разница, ₽"], orientation="h", marker_color=colors,
                              text=[f"{v:.2f} ₽" for v in rb["Разница, ₽"]], textposition="outside", showlegend=False,
                              hovertemplate="%{y}: %{x:.2f} ₽<extra></extra>"), row=1, col=2)
        fig6.update_yaxes(autorange="reversed")
        fig6.update_traces(cliponaxis=False)
        fig6.update_xaxes(range=[0, max(rb["Спирмен ρ"].max(), 0.5) * 1.25], row=1, col=1)
        fig6.update_xaxes(range=[0, rb["Разница, ₽"].max() * 1.3], row=1, col=2)
        fig6.update_yaxes(showticklabels=False, row=1, col=2)
        fig6.update_layout(height=330, margin=dict(l=0, r=40, t=40, b=0))
        st.plotly_chart(fig6, width="stretch")
        st.caption("Синие столбики — обычные периоды, красный — кризисные июль–сентябрь 2026 года.")

        if not events.empty:
            st.subheader("Шаг 3. В кризис: подорожало ли сильнее рядом с атакованными НПЗ")
            grp_r, grp_m = attack_groups(fuel)
            gcol = f"Атакованный НПЗ ближе {RADIUS} км"
            if gcol in grp_r:
                t_, k_ = grp_r[grp_r[gcol] == "да"], grp_r[grp_r[gcol] == "нет"]
                did = ((t_["Рост 2026, %"].median() - t_["Рост 2025, %"].median())
                       - (k_["Рост 2026, %"].median() - k_["Рост 2025, %"].median()))
                pv = (mannwhitneyu(t_["Рост 2026, %"] - t_["Рост 2025, %"], k_["Рост 2026, %"] - k_["Рост 2025, %"])[1]
                      if SCIPY else None)
                fig7 = go.Figure()
                for nm, gg, color in [(f"рядом с атакованным НПЗ ({len(t_)})", t_, ATTACK_COLOR),
                                      (f"остальные ({len(k_)})", k_, "#4C9BE8")]:
                    vals = [gg["Рост 2025, %"].median(), gg["Рост 2026, %"].median()]
                    fig7.add_trace(go.Bar(x=["май → июль 2025", "май → июль 2026"], y=vals, name=nm,
                                          marker_color=color, text=[f"{v:.1f}%" for v in vals],
                                          textposition="outside"))
                fig7.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="медианный рост, %",
                                   legend=dict(orientation="h", y=1.1, x=0))
                st.plotly_chart(fig7, width="stretch")
                c1, c2, c3 = st.columns(3)
                card(c1, "Разность разностей", f"{did:+.1f} п.п.",
                     help="(рядом 2026 − рядом 2025) − (остальные 2026 − остальные 2025), по медианам")
                card(c2, "p (Манн–Уитни)", "—" if pv is None else f"{pv:.2f}",
                     help="p ≥ 0,05 — разница случайна")
                if "Расстояние до него, км" in grp_r:
                    jump = grp_r["Рост 2026, %"] - grp_r["Рост 2025, %"]
                    rr = grp_r["Расстояние до него, км"].rank().corr(jump.rank())
                    card(c3, "Спирмен ρ: расстояние до атакованного НПЗ ↔ скачок", f"{rr:+.2f}")
        verdict_box("ok", f"**Вывод: гипотеза подтверждается для обычного режима.** Чем дальше регион от НПЗ, тем дороже "
                    f"топливо (ρ = {r_s25:.2f} за 2025 год), и эта связь держится во все спокойные годы. Во время кризиса "
                    "2026 года скачок цен был общероссийским: рядом с атакованными заводами топливо подорожало не "
                    "сильнее, чем в остальных регионах, хотя регионы со своим НПЗ по уровню цен оказались заметно дешевле.")

    # ------------------------------------------------------------------ гипотеза 3
    else:
        spread, tests, places, rho = inequality(fuel)
        st.subheader("Шаг 1. Разброс цен между регионами по месяцам")
        fig8 = go.Figure()
        for col, color in zip(spread.columns, ["#4C9BE8", "#F5A524", "#36C2A0"]):
            fig8.add_trace(go.Scatter(x=spread.index, y=spread[col], name=col, line=dict(color=color, width=2.5),
                                      hovertemplate="%{x|%m.%Y}: %{y:.1f}%"))
        fig8.add_vrect(x0="2026-05-15", x1=spread.index.max() + pd.Timedelta(days=10), fillcolor=ATTACK_COLOR,
                       opacity=0.08, line_width=0)
        fig8.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="%",
                           legend=dict(orientation="h", y=1.15, x=0))
        fig8.update_xaxes(tickformat="%m.%Y")
        st.plotly_chart(fig8, width="stretch")
        cv = spread.iloc[:, 0]
        normal = cv.loc[pd.Timestamp("2023-01-01"):pd.Timestamp("2026-05-01")]
        qc = spread.iloc[:, 2]
        c1, c2, c3 = st.columns(3)
        card(c1, "Коэф. вариации: обычно → июль 2026", f"{normal.mean():.1f}% → {cv['2026-07-01']:.1f}%",
             help=f"максимум обычного периода {normal.max():.1f}%; сентябрь 2026: {cv.iloc[-1]:.1f}%")
        card(c2, "Без Крыма и Севастополя, июль 2026", f"{spread.iloc[:, 1]['2026-07-01']:.1f}%")
        card(c3, "Квартильный коэф.: обычно → июль 2026",
             f"{qc.loc[normal.index].mean():.1f}% → {qc['2026-07-01']:.1f}%")
        if tests:
            st.caption("Критерий Брауна–Форсайта (разброс по сравнению с тем же месяцем 2025 года): "
                       f"май p = {tests['05']:.2f} (до скачка — разницы нет), июль p = {tests['07']:.1g}, "
                       f"сентябрь p = {tests['09']:.1g} (разброс значимо больше).")

        st.subheader("Шаг 2. Перемешались ли регионы")
        g1, g2 = st.columns([3, 2])
        up, down = places["Сдвиг"].nlargest(5).index, places["Сдвиг"].nsmallest(5).index
        fig9 = go.Figure()
        for r_, row in places.iterrows():
            hl = r_ in up or r_ in down
            if hl:
                continue
            fig9.add_trace(go.Scatter(x=["май 2026", "сентябрь 2026"], y=[row["май"], row["сентябрь"]], mode="lines",
                                      line=dict(color="rgba(154,168,183,0.35)", width=1), showlegend=False,
                                      hovertemplate=f"{row['Субъект']}: %{{y:.0f}}-е место<extra></extra>"))
        for grp, color, label in [(up, ATTACK_COLOR, "стали дороже других"), (down, "#4C9BE8", "стали дешевле других")]:
            for k_, r_ in enumerate(grp):
                row = places.loc[r_]
                fig9.add_trace(go.Scatter(x=["май 2026", "сентябрь 2026"], y=[row["май"], row["сентябрь"]],
                                          mode="lines+markers", line=dict(color=color, width=3), name=label,
                                          legendgroup=label, showlegend=k_ == 0,
                                          hovertemplate=f"{row['Субъект']}: %{{y:.0f}}-е место<extra></extra>"))
        fig9.update_yaxes(autorange="reversed", title="место по цене (1 — самый дешёвый)")
        fig9.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.08, x=0))
        g1.plotly_chart(fig9, width="stretch")
        fig10 = go.Figure(go.Bar(x=list(rho.keys()), y=list(rho.values()),
                                 marker_color=["#4C9BE8", "#4C9BE8", ATTACK_COLOR],
                                 text=[f"{v:.2f}" for v in rho.values()], textposition="outside"))
        fig10.update_traces(cliponaxis=False)
        fig10.update_layout(height=480, margin=dict(l=0, r=0, t=40, b=0), yaxis_range=[0, 1],
                            title_text="Сохранился ли порядок регионов (Спирмен ρ)")
        g2.plotly_chart(fig10, width="stretch")
        movers = pd.concat([places.loc[up], places.loc[down]])[["Субъект", "май", "сентябрь", "Сдвиг"]]
        st.dataframe(movers.astype({"май": int, "сентябрь": int, "Сдвиг": int}), hide_index=True, width="stretch",
                     column_config={"май": "Место в мае 2026", "сентябрь": "Место в сентябре 2026",
                                    "Сдвиг": st.column_config.NumberColumn("Сдвиг (+ — стал дороже других)",
                                                                           format="%+d")})
        r_crisis = list(rho.values())[-1]
        verdict_box("ok", "**Вывод: гипотеза подтверждается.** До кризиса разброс цен между регионами был стабильным "
                    f"(коэффициент вариации около {normal.mean():.1f}%), а в июле 2026 года вырос до {cv['2026-07-01']:.1f}%. "
                    "Рост виден и без Крыма и Севастополя, и по квартильному коэффициенту, который не зависит от крайних "
                    f"значений. Регионы перемешались: порядок «дешёвый — дорогой» сохранился лишь на ρ = {r_crisis:.2f} "
                    f"против {list(rho.values())[0]:.2f} за обычное лето. К сентябрю неравенство осталось "
                    f"заметно выше докризисного ({cv.iloc[-1]:.1f}%).")

# ======================================================================
# Вкладка «Карта и рейтинг»
# ======================================================================
with tab_map:
    a1, a2 = st.columns([3, 1])
    metric = a1.radio("Что показывать на карте", MAP_METRICS, horizontal=True)
    show_ref = a2.checkbox("Показать НПЗ", value=True, help="Размер точки — мощность завода")
    show_att = a2.checkbox("Атаки на НПЗ", value=not events.empty, disabled=events.empty,
                           help="Красный крестик — завод, атакованный беспилотниками в показанном месяце")
    scale_mode = a1.radio("Цветовая шкала", ["общая для всех месяцев", "своя для каждого месяца"], horizontal=True,
                          help="Общая: цвета разных месяцев можно сравнивать, видно, как всё дорожает. "
                               "Своя: в каждом месяце видно, какие регионы дешевле и дороже остальных.")
    st.plotly_chart(build_animated_map(fuel, metric, show_ref, scale_mode.startswith("своя"), show_att),
                    width="stretch", config=MAP_CONFIG)
    st.caption("Двигайте ползунок под картой, чтобы выбрать месяц, или нажмите «▶ Пуск», "
               "чтобы увидеть, как менялись цены с 2022 года. Колёсико мыши — приблизить, "
               "перетаскивание — сдвинуть карту, двойной щелчок — вернуть всю Россию.")

    st.divider()
    date = st.select_slider("Месяц для рейтинга", options=dates, value=dates[-1],
                            format_func=lambda x: x.strftime("%m.%Y"))
    month = date.strftime("%m.%Y")
    m = subj[subj["Дата"].dt.date == date].dropna(subset=[fuel])
    mode = st.radio("Рейтинг по", ["цене за выбранный месяц", f"росту цены с {dates[0]:%m.%Y} по {month}"],
                    horizontal=True)
    if mode.startswith("цене"):
        rank = m[["Субъект", fuel]].rename(columns={fuel: "руб./л"})
        col, fmt = "руб./л", "%.2f"
    else:
        base = subj[subj["Дата"].dt.date == dates[0]].set_index("Регион")[fuel]
        rank = m.set_index("Регион")[[fuel, "Субъект"]].join(base.rename("start")).dropna()
        rank["Рост, %"] = (rank[fuel] / rank["start"] - 1) * 100
        rank = rank[["Субъект", "Рост, %"]]
        col, fmt = "Рост, %", "%+.1f"

    cfg = {col: st.column_config.NumberColumn(format=fmt)}
    left, right = st.columns(2)
    left.subheader(f"Самые высокие: {fuel}, {month}")
    left.dataframe(rank.nlargest(10, col), hide_index=True, width="stretch", column_config=cfg)
    right.subheader(f"Самые низкие: {fuel}, {month}")
    right.dataframe(rank.nsmallest(10, col), hide_index=True, width="stretch", column_config=cfg)
    st.download_button(f"⬇ Скачать рейтинг всех регионов: {fuel}, {month} (CSV)",
                       to_csv(rank.sort_values(col).round(2)), file_name=f"рейтинг_{fuel}_{month}.csv",
                       mime="text/csv")

# ======================================================================
# Вкладка «НПЗ»
# ======================================================================
with tab_npz:
    date_n = st.select_slider("Месяц", options=dates, value=dates[-1],
                              format_func=lambda x: x.strftime("%m.%Y"), key="month_npz")
    month_n = date_n.strftime("%m.%Y")
    mn = subj[subj["Дата"].dt.date == date_n].dropna(subset=[fuel])
    st.subheader(f"Цена и удалённость от НПЗ: {fuel}, {month_n}")
    pdist = (mn.set_index("Регион")[[fuel, "Субъект"]]
             .join(dist[["Расстояние до ближайшего НПЗ, км", "Ближайший НПЗ", "Свой НПЗ"]], how="inner")
             .reset_index())
    xcol = "Расстояние до ближайшего НПЗ, км"
    r_p = pdist[xcol].corr(pdist[fuel], method="pearson")
    # Спирмен = Пирсон, посчитанный по рангам (так не нужна библиотека scipy)
    r_s = pdist[xcol].rank().corr(pdist[fuel].rank())

    log_x = st.checkbox("Логарифмическая шкала расстояния", value=True,
                        help="Расстояния различаются от 2 до 2800 км; на обычной шкале большинство точек слипаются слева")
    fig_sc = px.scatter(
        pdist, x=xcol, y=fuel, color="Свой НПЗ", log_x=log_x,
        color_discrete_map=OWN_COLORS,
        hover_name="Субъект", hover_data={"Ближайший НПЗ": True, xcol: ":,", fuel: ":.2f", "Свой НПЗ": False},
        labels={fuel: f"{fuel}, руб./л", xcol: "Расстояние от центра региона до ближайшего НПЗ, км"},
    )
    sel = pdist[pdist["Регион"] == region]
    if not sel.empty:
        fig_sc.add_trace(go.Scatter(x=sel[xcol], y=sel[fuel], mode="markers+text", text=sel["Субъект"],
                                    textposition="top center", showlegend=False, hoverinfo="skip",
                                    marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(width=2, color="#E8EEF4"))))
    fig_sc.update_layout(height=480, legend_title_text="Свой НПЗ в регионе")
    if log_x:
        ticks = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
        fig_sc.update_xaxes(tickvals=ticks, ticktext=[str(t) for t in ticks])
    st.plotly_chart(fig_sc, width="stretch")

    k1, k2, k3 = st.columns(3)
    card(k1, "Пирсон", f"{r_p:.2f}", help="Линейная связь; чувствителен к выбросам (Чукотка, Камчатка)")
    card(k2, "Спирмен", f"{r_s:.2f}", help="Связь по рангам; устойчив к выбросам")
    own, no = pdist[pdist["Свой НПЗ"] == "да"][fuel], pdist[pdist["Свой НПЗ"] == "нет"][fuel]
    card(k3, "Медиана цены: свой НПЗ / нет", f"{own.median():.2f} / {no.median():.2f} ₽")
    st.caption(f"По шкале Чеддока связь по Спирмену — {chaddock(r_s)}"
               f"{', прямая' if r_s > 0 else ', обратная' if r_s < 0 else ''}. "
               "Корреляция показывает, что показатели меняются вместе, но не доказывает причинность.")

    st.subheader(f"Устойчива ли связь с НПЗ: {fuel} в разные периоды")
    rb = robustness(fuel)
    st.dataframe(rb, hide_index=True, width="stretch",
                 column_config={"Спирмен ρ": st.column_config.NumberColumn(format="%.2f"),
                                "p (Спирмен)": st.column_config.NumberColumn(format="%.4f"),
                                "Медиана: свой НПЗ, ₽": st.column_config.NumberColumn(format="%.2f"),
                                "Медиана: нет НПЗ, ₽": st.column_config.NumberColumn(format="%.2f"),
                                "Разница, ₽": st.column_config.NumberColumn(format="%.2f"),
                                "p (Манн–Уитни)": st.column_config.NumberColumn(format="%.4f")})
    st.caption("Средняя цена за период по каждому региону. Если в обычные годы ρ примерно одинаков, вывод о связи "
               "цены с расстоянием до НПЗ не зависит от выбранного года. Последняя строка — кризисные месяцы "
               "2026 года для сравнения. p < 0,05 — значимо.")

    st.subheader(f"Нефтеперерабатывающие заводы (от {MIN_CAPACITY:g} млн т в год)")
    ref_tab = (ref[["НПЗ", "Владелец", "Мощность, млн т", "Субъект РФ", "Широта", "Долгота"]]
               .sort_values("Мощность, млн т", ascending=False))
    st.dataframe(ref_tab, hide_index=True, width="stretch", height=300)
    b1, b2 = st.columns(2)
    b1.download_button("⬇ Скачать список НПЗ (CSV)", to_csv(ref_tab), file_name="нпз.csv", mime="text/csv")
    b2.download_button("⬇ Скачать удалённость регионов от НПЗ (CSV)", to_csv(dist.reset_index()),
                       file_name="удалённость_от_нпз.csv", mime="text/csv")

# ======================================================================
# Вкладка «Кризис 2026»
# ======================================================================
with tab_crisis:
    D = pd.Timestamp
    p = subj.pivot_table(index="Регион", columns="Дата", values=fuel)
    summer = pd.DataFrame({y: (p[D(f"{y}-07-01")] / p[D(f"{y}-05-01")] - 1) * 100 for y in range(2022, 2027)})
    normal, crisis = summer[[2022, 2023, 2024, 2025]].mean(axis=1), summer[2026]
    ok = normal.notna() & crisis.notna()

    k1, k2, k3 = st.columns(3)
    card(k1, "Рост май → июль, обычное лето", f"{normal[ok].median():+.1f}%",
              help="Медиана по регионам, среднее за 2022–2025 годы")
    card(k2, "Рост май → июль 2026", f"{crisis[ok].median():+.1f}%", help="Медиана по регионам")
    card(k3, "Регионов, где 2026 выше обычного", f"{(crisis[ok] > normal[ok]).sum()} из {ok.sum()}")

    # ---------- 1. цена без скачка ----------
    st.subheader("Какой была бы цена без скачка")
    st.markdown("Модель: **ln(цена) = тренд + сезонная поправка месяца**, обучена на 36 месяцах до мая 2026 года "
                "и продлена на лето. Разница между фактом и прогнозом — размер скачка.")
    where = st.radio("Ряд", ["Россия в целом", f"Выбранный регион: {short[region]}"], horizontal=True)
    series = (rf_series(fuel) if where == "Россия в целом"
              else subj[subj["Регион"] == region].set_index("Дата")[fuel].sort_index())
    last_m = series.dropna().index.max()
    fc, sigma = no_shock_forecast(series, SHOCK_START - pd.DateOffset(months=1), last_m)
    if fc is None:
        st.info("Для этого ряда недостаточно данных для модели.")
    else:
        view = series.loc[pd.Timestamp("2024-06-01"):]
        fut = fc.loc[SHOCK_START - pd.DateOffset(months=1):]
        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(x=list(fut.index) + list(fut.index[::-1]),
                                    y=list(fut * np.exp(2 * sigma)) + list((fut * np.exp(-2 * sigma))[::-1]),
                                    mode="lines", fill="toself", fillcolor="rgba(245,165,36,0.15)", line=dict(width=0),
                                    name="обычный разброс (±2σ)", hoverinfo="skip"))
        fig_fc.add_trace(go.Scatter(x=fc.loc[view.index[0]:SHOCK_START - pd.DateOffset(months=1)].index,
                                    y=fc.loc[view.index[0]:SHOCK_START - pd.DateOffset(months=1)],
                                    mode="lines", name="модель на обучающих данных",
                                    line=dict(color="#F5A524", dash="dot", width=1.5)))
        fig_fc.add_trace(go.Scatter(x=fut.index, y=fut, mode="lines", name="прогноз «без скачка»",
                                    line=dict(color="#F5A524", dash="dash", width=2.5),
                                    hovertemplate="%{x|%m.%Y}: %{y:.2f} ₽"))
        fig_fc.add_trace(go.Scatter(x=view.index, y=view, mode="lines+markers", name="факт",
                                    line=dict(color="#4C9BE8", width=2.5), hovertemplate="%{x|%m.%Y}: %{y:.2f} ₽"))
        fig_fc.add_vline(x=SHOCK_START - pd.Timedelta(days=15), line_dash="dot", line_color="#9AA8B7")
        fig_fc.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="руб./л",
                             legend=dict(orientation="h", y=1.08, x=0))
        fig_fc.update_xaxes(tickformat="%m.%y")
        st.plotly_chart(fig_fc, width="stretch")
        jul = pd.Timestamp("2026-07-01")
        f1_, f2_, f3_ = st.columns(3)
        card(f1_, f"Факт, {jul:%m.%Y}", f"{series[jul]:.2f} ₽")
        card(f2_, f"Прогноз без скачка, {jul:%m.%Y}", f"{fc[jul]:.2f} ₽")
        card(f3_, "Скачок к прогнозу", f"{(series[jul] / fc[jul] - 1) * 100:+.1f}%",
             help=f"обычный разброс модели — ±{(np.exp(2 * sigma) - 1) * 100:.1f}%; "
                  f"последний месяц ({last_m:%m.%Y}): {(series[last_m] / fc[last_m] - 1) * 100:+.1f}%")
        with st.expander("Проверка модели на обычных годах"):
            rows = []
            for y in (2024, 2025):
                fy, sy = no_shock_forecast(series, pd.Timestamp(f"{y}-05-01"), pd.Timestamp(f"{y}-09-01"))
                fact = series.loc[pd.Timestamp(f"{y}-06-01"):pd.Timestamp(f"{y}-09-01")].dropna()
                if fy is not None and len(fact):
                    err = (fact / fy[fact.index] - 1) * 100
                    rows.append({"Год": str(y), "Отклонение факта от прогноза (июнь–сентябрь), %":
                                 ", ".join(f"{e:+.1f}" for e in err), "Средняя ошибка, %": round(err.abs().mean(), 1)})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("Тем же способом «предсказываем» лето прошлых лет по данным до мая. В обычные годы "
                       "модель ошибается на 1–3 %, в 2026 году — на 8–13 %: это и есть скачок.")

    # ---------- 2. карта аномалий кризиса ----------
    st.subheader("Карта аномалий кризиса")
    an = crisis_anomalies(fuel)
    months_an = [c for c in an.columns if c[0].isdigit()]
    m_an = st.select_slider("Месяц", options=months_an, value="07.2026" if "07.2026" in months_an else months_an[-1],
                            key="month_anom")
    am_ = an[[m_an, "Обычный разброс (2σ), %"]].dropna().copy()
    am_["Субъект"] = [short[r] for r in am_.index]
    hi = float(np.nanpercentile(am_[m_an], 98))
    lo = -20.0
    z = -lo / (hi - lo)                                     # где на шкале ноль
    fig_an = px.choropleth(am_.reset_index(names="Регион"), geojson=gj, locations="Регион",
                           featureidkey="properties.region", color=m_an, hover_name="Субъект",
                           hover_data={"Регион": False, m_an: ":+.1f", "Обычный разброс (2σ), %": ":.1f"},
                           color_continuous_scale=[[0, "#2B6CB0"], [z, "#EDEDED"], [1, "#D7301F"]],
                           range_color=(lo, hi), labels={m_an: "к прогнозу, %"})
    fig_an.update_geos(projection_type="equirectangular", fitbounds="locations", visible=False,
                       bgcolor="rgba(0,0,0,0)")
    fig_an.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), dragmode="pan")
    st.plotly_chart(fig_an, width="stretch", config=MAP_CONFIG)
    above = (am_[m_an] > am_["Обычный разброс (2σ), %"]).sum()
    g1, g2, g3 = st.columns(3)
    card(g1, f"Медиана по регионам, {m_an}", f"{am_[m_an].median():+.1f}%")
    card(g2, "Выше обычного разброса модели", f"{above} из {len(am_)}")
    top_r = am_[m_an].idxmax()
    card(g3, f"Сильнее всего: {short[top_r]}", f"{am_.loc[top_r, m_an]:+.0f}%",
         help="Самая большая аномалия; второй по величине: "
              f"{short[am_[m_an].nlargest(2).index[1]]} ({am_[m_an].nlargest(2).iloc[1]:+.0f}%)")
    st.caption("Цвет — на сколько процентов фактическая цена выше (красный) или ниже (синий) прогноза «без скачка» "
               "для этого региона. Шкала обрезана по 98-му процентилю: Крым и Севастополь выше её максимума.")
    tab_an_dl = am_.reset_index(names="Регион")[["Субъект", m_an, "Обычный разброс (2σ), %"]].sort_values(m_an, ascending=False)
    st.download_button("⬇ Скачать аномалии по регионам (CSV)", to_csv(tab_an_dl.round(2)),
                       file_name=f"аномалии_{fuel}_{m_an}.csv", mime="text/csv")

    if not events.empty:
        st.subheader("Атаки беспилотников на НПЗ и цены")
        am = attacks_monthly(fuel)
        fig_at = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, row_heights=[0.55, 0.45],
                               subplot_titles=(f"{fuel}: рост цены по России сверх обычного для этого месяца, п.п.",
                                               "Суммарная мощность НПЗ, атакованных в этом месяце, млн т в год"))
        exc = am["Сверх обычного, п.п."]
        fig_at.add_trace(go.Bar(x=am.index, y=exc, marker_color=np.where(exc > 0, ATTACK_COLOR, "#4C9BE8"),
                                customdata=am[["Рост цены, %", "Обычный рост, %"]].values,
                                hovertemplate="%{x|%m.%Y}<br>сверх обычного: %{y:+.1f} п.п."
                                              "<br>рост: %{customdata[0]:+.1f}%, обычно: %{customdata[1]:+.1f}%<extra></extra>",
                                showlegend=False), row=1, col=1)
        fig_at.add_trace(go.Bar(x=am.index, y=am["Мощность атакованных НПЗ, млн т"], marker_color="#9AA8B7",
                                customdata=am[["Атакованных НПЗ"]].values,
                                hovertemplate="%{x|%m.%Y}<br>%{y:.0f} млн т, заводов: %{customdata[0]:.0f}<extra></extra>",
                                showlegend=False), row=2, col=1)
        fig_at.update_layout(height=480, margin=dict(l=0, r=0, t=40, b=0), bargap=0.15)
        fig_at.update_xaxes(tickformat="%m.%Y")
        st.plotly_chart(fig_at, width="stretch")

        both = am.dropna(subset=["Сверх обычного, п.п."])
        x0, y0 = both["Мощность атакованных НПЗ, млн т"], both["Сверх обычного, п.п."]
        rs0 = x0.rank().corr(y0.rank())
        ps0 = spearmanr(x0, y0)[1] if SCIPY else None
        top_m = both["Сверх обычного, п.п."].idxmax()
        e1, e2, e3 = st.columns(3)
        card(e1, "Связь «мощность атак → рост цены»", f"ρ = {rs0:+.2f}",
             help="Спирмен по месяцам: мощность атакованных НПЗ и рост цены сверх обычного для месяца"
                  + ("" if ps0 is None else f"; p = {ps0:.3f}"))
        card(e2, f"Самый резкий месяц: {top_m:%m.%Y}", f"{both.loc[top_m, 'Рост цены, %']:+.1f}%",
             help=f"обычно в этом месяце {both.loc[top_m, 'Обычный рост, %']:+.1f}%")
        card(e3, "Атак в таблице", f"{len(events)}",
             help=f"{events['НПЗ'].nunique()} НПЗ, {events['Дата'].min():%m.%Y} – {events['Дата'].max():%m.%Y}")
        st.caption("Обычный рост — средний рост в том же календарном месяце других лет 2022–2025 (летом бензин "
                   "дорожает каждый год). Мощность — проектная мощность атакованных заводов, а не реально "
                   "потерянная переработка. Совпадение по времени не доказывает причину: на цены влияют и "
                   "другие факторы (налоги, экспорт, биржевые цены).")

        st.markdown(f"**Сильнее ли подорожал {fuel} рядом с атакованными заводами?** "
                    "Метод «разность разностей»: рост цены с мая по июль 2026 года сравнивается с ростом "
                    "за те же месяцы 2025 года, отдельно для регионов «рядом» и остальных.")
        grp_r, grp_m = attack_groups(fuel)
        opts = [c for c in [f"Атакованный НПЗ ближе {RADIUS} км", "Атакован НПЗ в самом регионе"] if c in grp_r]
        gcol = st.radio("Что считать «рядом»", opts, horizontal=True)
        t, k = grp_r[grp_r[gcol] == "да"], grp_r[grp_r[gcol] == "нет"]
        did = ((t["Рост 2026, %"].median() - t["Рост 2025, %"].median())
               - (k["Рост 2026, %"].median() - k["Рост 2025, %"].median()))
        pv = (mannwhitneyu(t["Рост 2026, %"] - t["Рост 2025, %"], k["Рост 2026, %"] - k["Рост 2025, %"])[1]
              if SCIPY and len(t) and len(k) else None)
        d1, d2, d3 = st.columns(3)
        card(d1, f"Рядом ({len(t)} рег.): рост май→июль 2026", f"{t['Рост 2026, %'].median():+.1f}%",
             help=f"в 2025: {t['Рост 2025, %'].median():+.1f}% (медиана по регионам)")
        card(d2, f"Остальные ({len(k)} рег.): рост май→июль 2026", f"{k['Рост 2026, %'].median():+.1f}%",
             help=f"в 2025: {k['Рост 2025, %'].median():+.1f}% (медиана по регионам)")
        card(d3, "Разность разностей", f"{did:+.1f} п.п.",
             help="(рядом 2026 − рядом 2025) − (остальные 2026 − остальные 2025), по медианам"
                  + ("" if pv is None else f"; p (Манн–Уитни) = {pv:.2f}"))
        lines = grp_m.loc[grp_r.index].groupby(grp_r[gcol]).median().T
        fig_dd = go.Figure()
        for name, color, label in [("да", ATTACK_COLOR, "рядом с атакованным НПЗ"), ("нет", "#4C9BE8", "остальные")]:
            if name in lines:
                fig_dd.add_trace(go.Scatter(x=lines.index, y=lines[name], mode="lines+markers", name=label,
                                            line=dict(color=color), hovertemplate="%{x|%m.%Y}: %{y:+.1f}%"))
        fig_dd.add_vrect(x0="2026-05-15", x1="2026-07-20", fillcolor=ATTACK_COLOR, opacity=0.08, line_width=0)
        fig_dd.update_layout(height=340, margin=dict(l=0, r=0, t=30, b=0), yaxis_title="%",
                             title_text=f"Медианный рост {fuel} за месяц, 2026",
                             legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
        fig_dd.update_xaxes(tickformat="%m.%y")
        st.plotly_chart(fig_dd, width="stretch")
        verdict = ("значимой разницы нет — скачок прошёл по всей стране" if pv is None or pv >= 0.05
                   else "разница статистически значима")
        st.markdown(f"**Вывод:** разность разностей {did:+.1f} п.п."
                    + ("" if pv is None else f", p = {pv:.2f}") + f": {verdict}.")

        with st.expander("Таблица атак на НПЗ"):
            evt = events.sort_values("Дата", ascending=False).assign(
                Дата=lambda e: e["Дата"].dt.strftime("%d.%m.%Y"), Субъект=lambda e: e["Регион"].map(short))
            st.dataframe(evt[["Дата", "НПЗ", "Субъект", "Мощность, млн т", "Событие"]], hide_index=True,
                         width="stretch", height=320)
            st.download_button("⬇ Скачать таблицу атак (CSV)", to_csv(evt[["Дата", "НПЗ", "Субъект", "Событие", "Источник"]]),
                               file_name="атаки_на_НПЗ.csv", mime="text/csv")
            st.caption(f"Источник: сводная таблица атак на НПЗ ({events['Источник'].iloc[0]}). "
                       "Даты — нижняя граница: в таблицу попали только атаки, о которых сообщалось публично.")

    st.subheader(f"Изменение цены {fuel} к предыдущему месяцу по федеральным округам, %")
    okr = df[df["Регион"].str.contains("федеральный округ", na=False)]
    q = okr.pivot_table(index="Регион", columns="Дата", values=fuel).sort_index(axis=1)
    ch = (q.pct_change(axis=1) * 100).iloc[:, -12:]
    ch.columns = [c.strftime("%m.%y") for c in ch.columns]
    ch.index = [i.replace(" федеральный округ", " ФО") for i in ch.index]
    lim = float(np.nanmax(np.abs(ch.values))) if ch.size else 1
    fig_hm = px.imshow(ch.round(1), text_auto=True, aspect="auto", color_continuous_scale="RdBu_r",
                       zmin=-lim, zmax=lim, labels=dict(color="%", x="", y=""))
    # подписи месяцев вида «10.25» похожи на числа — явно говорим, что это категории
    fig_hm.update_xaxes(type="category", side="top")
    fig_hm.update_layout(height=380, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig_hm, width="stretch")
    st.caption("Красный — рост, синий — снижение, белый — без изменений. Последние 12 месяцев.")

    st.subheader(f"Наибольший рост {fuel} с мая по июль 2026 года")
    jump = pd.DataFrame({"Субъект": [short[r] for r in crisis.index], "Май 2026, ₽": p[D("2026-05-01")].values,
                         "Июль 2026, ₽": p[D("2026-07-01")].values, "Рост, %": crisis.values,
                         "Обычный рост май → июль, %": normal.values}).dropna().sort_values("Рост, %", ascending=False)
    st.dataframe(jump.head(15).round(2), hide_index=True, width="stretch",
                 column_config={"Рост, %": st.column_config.NumberColumn(format="%+.1f"),
                                "Обычный рост май → июль, %": st.column_config.NumberColumn(format="%+.1f")})
    st.download_button("⬇ Скачать таблицу по всем регионам (CSV)", to_csv(jump.round(2)),
                       file_name=f"кризис_2026_{fuel}.csv", mime="text/csv")

# ======================================================================
# Вкладка «Анализ»: любые две характеристики регионов, матрица корреляций, сравнение групп
# ======================================================================
with tab_an:
    feat = region_features(fuel)
    nums = [c for c in feat.columns if c not in ("Субъект", "Свой НПЗ")]
    st.caption(f"Каждая точка — один из {len(feat)} субъектов РФ. Ценовые показатели считаются для топлива «{fuel}», "
               "выбранного вверху страницы. Описание показателей — в конце вкладки.")

    # ---------- 1. зависимость двух показателей ----------
    st.subheader("Зависимость между показателями")
    s1, s2, s3 = st.columns([2, 2, 1])
    xs = s1.selectbox("Показатель X", nums, index=nums.index("Расстояние до ближайшего НПЗ, км"))
    ys = s2.selectbox("Показатель Y", nums, index=nums.index("Средняя цена за 2025 год, ₽"))
    logx = s3.checkbox("Лог. шкала X", value=xs.startswith("Расстояние"),
                       help="Удобно для расстояний: они различаются от 2 до 2800 км")
    pair = feat[[xs, ys, "Субъект", "Свой НПЗ"]].dropna()
    if xs == ys:
        st.info("Выберите два разных показателя.")
    elif len(pair) < 5:
        st.info("Недостаточно данных для этой пары.")
    else:
        rp, pp, rs, ps = correlate(pair[xs], pair[ys])
        fig_xy = px.scatter(pair, x=xs, y=ys, color="Свой НПЗ", color_discrete_map=OWN_COLORS,
                            hover_name="Субъект", log_x=logx and (pair[xs] > 0).all())
        if not (logx and (pair[xs] > 0).all()):              # линия тренда на линейной шкале
            k, b = np.polyfit(pair[xs], pair[ys], 1)
            xx = np.linspace(pair[xs].min(), pair[xs].max(), 50)
            fig_xy.add_trace(go.Scatter(x=xx, y=k * xx + b, mode="lines", name="линейный тренд",
                                        line=dict(color="#9AA8B7", dash="dash", width=1.5)))
        sel = pair[pair.index == region]
        if not sel.empty:
            fig_xy.add_trace(go.Scatter(x=sel[xs], y=sel[ys], mode="markers+text", text=sel["Субъект"],
                                        textposition="top center", showlegend=False, hoverinfo="skip",
                                        marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(width=2, color="#E8EEF4"))))
        fig_xy.update_layout(height=480, legend_title_text="Свой НПЗ")
        if logx and (pair[xs] > 0).all():                    # подписи лог. шкалы обычными числами
            lt = [t for t in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
                  if pair[xs].min() / 2 <= t <= pair[xs].max() * 2]
            fig_xy.update_xaxes(tickvals=lt, ticktext=[str(t) for t in lt])
        st.plotly_chart(fig_xy, width="stretch")

        k1, k2, k3 = st.columns(3)
        card(k1, "Пирсон r", f"{rp:+.2f}", help="Линейная связь; чувствителен к выбросам")
        card(k2, "Спирмен ρ", f"{rs:+.2f}", help="Связь по рангам; устойчив к выбросам")
        card(k3, "p-value (Спирмен)", "—" if ps is None else (f"{ps:.3f}" if ps >= 0.001 else "< 0,001"),
             help="Меньше 0,05 — связь статистически значима")
        direction = "прямая" if rs > 0 else "обратная"
        verdict = ("" if ps is None else
                   (" и статистически значима" if ps < 0.05 else ", статистически незначима (p ≥ 0,05)"))
        st.markdown(f"**Вывод:** связь по Спирмену — {chaddock(rs)}"
                    f"{'' if chaddock(rs) == 'нет' else ', ' + direction}{verdict} (n = {len(pair)}). "
                    + ("Пирсон заметно отличается от Спирмена — на него влияют выбросы."
                       if abs(rp - rs) >= 0.15 else ""))

    # ---------- 2. матрица корреляций ----------
    st.subheader("Тепловая карта корреляций")
    m1, m2 = st.columns([4, 1])
    default = ["Расстояние до ближайшего НПЗ, км", "Мощность НПЗ в радиусе 500 км, млн т", "Средняя цена за 2025 год, ₽",
               "Рост 2022–2025, %", "Волатильность 2022–2025, %", "Скачок май–июль 2026, %", "Цена сейчас, ₽"]
    chosen = m1.multiselect("Показатели", nums, default=[c for c in default if c in nums])
    method = m2.radio("Коэффициент", ["Спирмен", "Пирсон"])
    if len(chosen) >= 2:
        sub = feat[chosen]
        cm = sub.corr(method="pearson") if method == "Пирсон" else sub.rank().corr()
        text = cm.round(2).astype(str).values.copy()
        if SCIPY:                                            # звёздочки значимости
            for i, a in enumerate(chosen):
                for j, b in enumerate(chosen):
                    if i != j:
                        ok = sub[a].notna() & sub[b].notna()
                        p = (pearsonr if method == "Пирсон" else spearmanr)(sub.loc[ok, a], sub.loc[ok, b])[1]
                        text[i, j] += "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        fig_cm = go.Figure(go.Heatmap(z=cm.values, x=chosen, y=chosen, zmin=-1, zmax=1, colorscale="RdBu_r",
                                      text=text, texttemplate="%{text}", colorbar=dict(title=method)))
        fig_cm.update_layout(height=120 + 60 * len(chosen), yaxis=dict(autorange="reversed"),
                             margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_cm, width="stretch")
        st.caption("Красный — прямая связь, синий — обратная. "
                   + ("* p<0,05, ** p<0,01, *** p<0,001." if SCIPY else "Для звёздочек значимости установите scipy."))
    else:
        st.info("Выберите хотя бы два показателя.")

    # ---------- 3. сравнение групп ----------
    st.subheader("Регионы со своим НПЗ и без")
    g = st.selectbox("Показатель для сравнения", nums, index=nums.index("Цена сейчас, ₽"), key="grp")
    gd = feat[[g, "Свой НПЗ", "Субъект"]].dropna()
    fig_box = px.box(gd, x="Свой НПЗ", y=g, color="Свой НПЗ", color_discrete_map=OWN_COLORS, points="all",
                     hover_name="Субъект", category_orders={"Свой НПЗ": ["да", "нет"]})
    fig_box.update_layout(height=420, showlegend=False, xaxis_title="Свой НПЗ в регионе")
    st.plotly_chart(fig_box, width="stretch")
    a_, b_ = gd.loc[gd["Свой НПЗ"] == "да", g], gd.loc[gd["Свой НПЗ"] == "нет", g]
    res = f"Медиана: {a_.median():.2f} (свой НПЗ, n = {len(a_)}) и {b_.median():.2f} (нет, n = {len(b_)})."
    if SCIPY and len(a_) > 2 and len(b_) > 2:
        pu = mannwhitneyu(a_, b_, alternative="two-sided")[1]
        res += f" Критерий Манна–Уитни: p = {pu:.3g} — различие {'статистически значимо' if pu < 0.05 else 'незначимо'}."
    st.markdown(res)

    with st.expander("Описание показателей"):
        st.markdown(FEATURE_HELP)
    st.download_button("⬇ Скачать все показатели регионов (CSV)", to_csv(feat.reset_index()),
                       file_name=f"показатели_регионов_{fuel}.csv", mime="text/csv")

# ======================================================================
# Вкладка «О проекте»
# ======================================================================
with tab_about:
    n_vals = int(df[FUELS].notna().sum().sum())
    st.subheader("Цель")
    st.markdown("Собрать данные о ценах на моторное топливо в регионах России за 2022–2026 годы "
                "и выяснить, как они менялись, чем различаются регионы и связана ли цена "
                "с близостью нефтеперерабатывающих заводов.")

    st.subheader("Источники данных")
    st.markdown(f"""
| Данные | Источник | Способ сбора |
|---|---|---|
| Средние потребительские цены на АИ-92, АИ-95, АИ-98 и дизельное топливо | [ЕМИСС, показатель 31448](https://www.fedstat.ru/indicator/31448) | **Selenium**: страница строит таблицу с помощью JavaScript; программа задаёт фильтры, дожидается таблицы и разбирает её HTML через BeautifulSoup |
| Нефтеперерабатывающие заводы: мощность, владелец, субъект, координаты | [Википедия: «Нефтеперерабатывающая промышленность России»](https://ru.wikipedia.org/wiki/Нефтеперерабатывающая_промышленность_России), [категория НПЗ России](https://ru.wikipedia.org/wiki/Категория:Нефтеперерабатывающие_заводы_России) | **requests + BeautifulSoup**: таблица заводов, затем переход по ссылкам на статью каждого завода |
| Административные центры регионов и их координаты | [Википедия: «Субъекты Российской Федерации»](https://ru.wikipedia.org/wiki/Субъекты_Российской_Федерации) | **requests + BeautifulSoup**: таблица субъектов, затем статьи о городах |
| Даты атак беспилотников на НПЗ | Сводная таблица атак на НПЗ (IntelliNews, Missile War Monitor), выборочно сверено с сообщениями СМИ | Таблица `events.csv`: дата, завод, регион; заводы связаны с данными Википедии по названию |
| Границы регионов для карты | Natural Earth | GeoJSON, приведённый к названиям ЕМИСС |
""")

    st.subheader("Что собрано")
    c1, c2, c3, c4 = st.columns(4)
    card(c1, "Значений цен", f"{n_vals:,}".replace(",", " "))
    card(c2, "Период", f"{df['Дата'].min():%Y}–{df['Дата'].max():%Y}",
              help=f"с {df['Дата'].min():%m.%Y} по {df['Дата'].max():%m.%Y}, по месяцам")
    card(c3, "Субъектов РФ", len(subjects))
    card(c4, f"НПЗ от {MIN_CAPACITY:g} млн т", len(ref))

    st.subheader("Обработка")
    st.markdown("""
- Из данных ЕМИСС выделены 85 субъектов РФ (без отдельных городов и федеральных округов, без пересекающихся записей).
- Для каждого субъекта рассчитано расстояние от административного центра до ближайшего НПЗ по формуле гаверсинуса, наличие своего НПЗ и мощность НПЗ в радиусе 500 км.
- Полнота сбора проверена сверкой с данными, полученными напрямую из внутреннего запроса сайта ЕМИСС, и повторным сбором: все значения совпали.
- Связи оцениваются коэффициентами Пирсона и Спирмена, различия групп — критериями Манна–Уитни и Уилкоксона.
- «Цена без скачка»: для каждого ряда модель ln(цена) = тренд + сезонная поправка месяца (метод наименьших
  квадратов) обучается на 36 месяцах до мая 2026 года и продлевается на лето; отклонение факта от прогноза —
  аномалия кризиса. На летних месяцах 2024 и 2025 годов модель ошибается на 1–3 %.
- Влияние атак на НПЗ: сравнение роста цен сверх обычного для месяца с мощностью атакованных заводов и метод
  «разность разностей» (регионы рядом с атакованными НПЗ и остальные).
""")

    st.subheader("Ограничения")
    st.markdown("""
- Расстояние считается по прямой от административного центра, а не по дорогам и не от всей территории региона.
- Учтены только крупные заводы (от 1 млн т в год), представленные в Википедии.
- Средняя цена по России с 2023 года рассчитывается Росстатом без учёта новых субъектов.
- Корреляция показывает, что показатели меняются вместе, но не доказывает причинно-следственную связь.
- Учитываются даты атак на НПЗ, а не фактические остановки заводов; список атак неполный.
""")

st.divider()
st.caption("Источники: ЕМИСС (fedstat.ru), показатель 31448; Википедия — НПЗ и центры регионов; "
           "сводная таблица атак на НПЗ — даты атак.")
