import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Airbnb Price Monitoring",
    layout="wide"
)

st.title("Анализ предсказаний стоимости Airbnb")

st.sidebar.header("Загрузка данных")

baseline_file = st.sidebar.file_uploader(
    "Базовая выборка (июнь)", type="csv"
)

current_file = st.sidebar.file_uploader(
    "Новая выборка (сентябрь)", type="csv"
)

if baseline_file is None or current_file is None:
    st.info("Загрузите два CSV-файла с предсказаниями.")
    st.stop()

baseline = pd.read_csv(baseline_file)
current = pd.read_csv(current_file)

if "prediction" not in baseline or "prediction" not in current:
    st.error("CSV должен содержать столбец prediction.")
    st.stop()

base = pd.to_numeric(baseline["prediction"], errors="coerce")
new = pd.to_numeric(current["prediction"], errors="coerce")

base = base[np.isfinite(base)]
new = new[np.isfinite(new)]

if base.empty or new.empty:
    st.error("Нет корректных предсказаний.")
    st.stop()

st.header("Основные показатели")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Количество объектов",
    len(new),
    delta=len(new) - len(base)
)

col2.metric(
    "Средняя стоимость",
    f"£{new.mean():.2f}",
    delta=f"£{new.mean() - base.mean():.2f}"
)

col3.metric(
    "Медианная стоимость",
    f"£{new.median():.2f}",
    delta=f"£{new.median() - base.median():.2f}"
)

st.header("Описательная статистика")

stats = pd.DataFrame({
    "Базовая выборка": base.describe(),
    "Новая выборка": new.describe()
})

st.dataframe(stats.round(2))

left, right = st.columns(2)

with left:
    st.subheader("Распределение предсказаний")

    fig, ax = plt.subplots(figsize=(7, 5))

    bins = np.histogram_bin_edges(
        pd.concat([base, new]), bins=50
    )

    ax.hist(base, bins=bins, alpha=0.6,
            density=True, label="Июнь")

    ax.hist(new, bins=bins, alpha=0.6,
            density=True, label="Сентябрь")

    ax.set_xlabel("Прогноз стоимости, £")
    ax.set_ylabel("Плотность")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

with right:
    st.subheader("Сравнение выборок")

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.boxplot(
        [base, new],
        tick_labels=["Июнь", "Сентябрь"],
        showfliers=False
    )

    ax.set_ylabel("Прогноз стоимости, £")

    st.pyplot(fig)
    plt.close(fig)

    st.caption("Выбросы скрыты на boxplot для наглядности.")