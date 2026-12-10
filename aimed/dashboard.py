"""Bilingual Streamlit dashboard and educational model lab."""

from html import escape
from math import isfinite

import altair as alt
import pandas as pd
import streamlit as st

from aimed.catalog import MODULES
from aimed.education import METRIC_HELP, METRICS, MODEL_NAMES, feature_name
from aimed.releases import load_pipeline, predict_class, read_release
from aimed.theme import PALETTES, stylesheet


DISCLAIMER = (
    "For education only. Results do not provide a medical diagnosis or guide care.",
    "Faqat ta'lim uchun. Natijalar tibbiy tashxis bermaydi va davolashga yo'l ko'rsatmaydi.",
)

TABS = [
    ("Overview", "Umumiy ma'lumot"), ("Explore data", "Ma'lumotlarni o'rganish"), ("Model lab", "Model tahlili"),
    ("Assessment", "Baholash"),
]


@st.cache_resource(show_spinner=False)
def cached_pipeline(module, checksum):
    return load_pipeline(module, checksum)


def chart_theme(chart, palette):
    return (
        chart.configure(background=palette["surface"], padding=8)
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=palette["muted"], titleColor=palette["ink"], gridColor=palette["line"],
            domainColor=palette["line"], tickColor=palette["line"],
        )
        .configure_legend(labelColor=palette["muted"], titleColor=palette["ink"])
    )


def overview(module, release, lang, t):
    main, source = st.columns([3, 2])
    with main:
        with st.container(border=True):
            st.subheader(t("What this module teaches", "Bu modul nimani o'rgatadi"))
            st.write(module.summary[lang])
            st.write(module.limitation[lang])
            st.caption(t("Use example values. The app does not ask for names or medical records.",
                         "Misol qiymatlaridan foydalaning. Ilova ism va tibbiy hujjatlarni so'ramaydi."))
    with source:
        with st.container(border=True):
            st.subheader(t("Dataset source", "Ma'lumotlar manbasi"))
            st.markdown(f"[{t('Publisher documentation', 'Nashriyot hujjatlari')}]({module.source})")
            st.markdown(f"[{t('Official download', 'Rasmiy yuklab olish')}]({module.download})")
            if release:
                st.caption(release["data"]["release"])
                with st.expander(t("Source checksums", "Manba nazorat summalari")):
                    st.json(release["data"]["files"])


def unavailable(module, t):
    command = {
        "diabetes": "python -m scripts.train diabetes --source data/verified/cdc_diabetes.csv --terms-reviewed",
        "heart": "python -m scripts.train heart --source data/verified/processed.cleveland.data --terms-reviewed",
        "obesity": "python -m scripts.train obesity --source data/verified/nhanes --terms-reviewed",
        "breast": "python -m scripts.train breast",
    }[module.key]
    st.info(t("Model unavailable. This workspace has no verified model release for the module.",
              "Model mavjud emas. Bu ish maydonida modulning tasdiqlangan model relizi yo'q."))
    with st.expander(t("Prepare this module", "Bu modulni tayyorlash")):
        st.markdown(f"[{t('Get data from the publisher', 'Nashriyotdan ma’lumot olish')}]({module.source})")
        st.caption(t("Follow the dataset instructions in the README before running this command.",
                     "Buyruqni bajarishdan oldin README faylidagi ma’lumotlar ko'rsatmalariga amal qiling."))
        st.code(command, language="bash")


def exploration(module, release, lang, t, palette):
    st.subheader(t("Explore the training data", "O'quv ma'lumotlarini o'rganish"))
    report = release["report"]
    totals = [report["train_size"] - report["train_positive"], report["train_positive"]]
    first, second = st.columns(2)
    first.metric(module.classes[0][lang], f"{totals[0]:,}")
    second.metric(module.classes[1][lang], f"{totals[1]:,}")
    feature = st.selectbox(
        t("Feature", "Xususiyat"), release["features"], format_func=lambda item: feature_name(module, item, lang)
    )
    labels = [label[lang] for label in module.classes]
    groups = release["exploration"][feature]
    label = feature_name(module, feature, lang)
    names = dict(next((field.options for field in module.features if field.key == feature), ()))
    rows = []
    for code, group in groups.items():
        missing = group["missing"]
        st.caption(f"{labels[int(code)]} · {t('Missing', 'Yetishmaydi')} {missing:,} / {group['count']:,}")
        if "categories" in group:
            rows.extend(
                {"group": labels[int(code)], "category": names[int(value)][lang], "count": count}
                for value, count in group["categories"].items()
            )
        elif "quantiles" in group:
            minimum, q1, median, q3, maximum = group["quantiles"]
            rows.append(dict(group=labels[int(code)], minimum=minimum, q1=q1, median=median, q3=q3, maximum=maximum))
    if not rows:
        st.info(t("No observed values for this feature.", "Bu xususiyat uchun kuzatilgan qiymatlar yo'q."))
        return
    colors = alt.Color("group:N", title=t("Class", "Sinf"),
                       scale=alt.Scale(domain=labels, range=[palette["second"], palette["chart"]]))
    base = alt.Chart(pd.DataFrame(rows)).encode(color=colors)
    if "category" in rows[0]:
        chart = base.mark_bar().encode(
            x=alt.X("count:Q", title=t("Count", "Soni")), y=alt.Y("category:N", title=label),
            yOffset="group:N", tooltip=["group", "category", "count"],
        )
    else:
        y = alt.Y("group:N", title=None, axis=alt.Axis(labels=False, ticks=False))
        chart = (
            base.mark_rule().encode(x=alt.X("minimum:Q", title=label, scale=alt.Scale(zero=False)), x2="maximum:Q", y=y)
            + base.mark_bar(size=24).encode(x="q1:Q", x2="q3:Q", y=y, tooltip=[
                alt.Tooltip("minimum:Q", title=t("Minimum", "Eng kichik"), format=".3g"),
                alt.Tooltip("median:Q", title=t("Median", "Mediana"), format=".3g"),
                alt.Tooltip("maximum:Q", title=t("Maximum", "Eng katta"), format=".3g"),
            ])
            + base.mark_tick(color=palette["surface"], thickness=3, size=18).encode(x="median:Q", y=y)
        )
        st.caption(t("The box spans the middle half of observations. The line shows the range and the tick shows the median.",
                     "Quti kuzatuvlarning o'rtadagi yarmini qamraydi. Chiziq oraliqni, belgi medianani ko'rsatadi."))
    st.altair_chart(chart_theme(chart.properties(height=220), palette), width="stretch", theme=None)


def model_lab(module, release, lang, t, palette):
    report = release["report"]
    st.subheader(t("Model comparison", "Modellarni taqqoslash"))
    threshold = report.get("threshold", 0.5)
    threshold_note = (
        t(f"Training-fold predictions set the teaching threshold to {threshold:.3f} by maximizing F1.",
          f"O‘quv bo‘laklaridagi bashoratlar F1 ni eng katta qiladigan {threshold:.3f} chegarani belgiladi.")
        if "threshold" in report else
        t("This release uses a fixed 0.50 threshold.", "Bu relizda 0,50 chegara ishlatilgan.")
    )
    st.caption(t(
        "Five training folds compare models by ROC-AUC. Fold standard deviation describes variability between folds. "
        "The selected model is refitted on the training set and evaluated on the reserved holdout. " + threshold_note,
        "Beshta o'quv bo'lagi modellarni ROC-AUC bo'yicha taqqoslaydi. Standart og'ish bo'laklar orasidagi farqni ko'rsatadi. "
        "Tanlangan model o'quv to'plamida qayta moslanadi va ajratilgan sinov to'plamida baholanadi. " + threshold_note,
    ))
    with st.expander(t("How the pipeline prevents leakage", "Quvur ma'lumot sizib chiqishini qanday oldini oladi")):
        st.write(t(
            "Each fold learns numeric medians, scaling and category encoding using its training rows. Missing categories "
            "get their own code. Identical predictor profiles are grouped for same-cohort splits when present. NHANES "
            "separates whole survey strata when using one cycle and adds a count of reported active domains when all three answers are present.",
            "Har bir bo'lak sonli medianalar, masshtablash va toifa kodlarini o'zining o'quv satrlarida hisoblaydi. "
            "Yetishmagan toifaga alohida kod beriladi. Bitta kohortada bir xil xususiyatli satrlar bitta guruhga olinadi. "
            "NHANES bitta davrda to'liq so'rov qatlamlarini ajratadi va uchala javob bo'lsa, faol sohalar sonini hisoblaydi.",
        ))
    model_column = t("Model", "Model")
    sd_column = t("ROC-AUC fold SD", "ROC-AUC standart og'ishi")
    comparison_metrics = ["roc_auc", "accuracy", "f1"]
    if "average_precision" in report["comparisons"][0]:
        comparison_metrics.append("average_precision")
    comparison = [
        {model_column: MODEL_NAMES[row["model"]][lang],
         **{METRICS[key][lang]: round(row[key], 3) for key in comparison_metrics},
         sd_column: round(row["roc_auc_sd"], 3)}
        for row in report["comparisons"]
    ]
    st.table(pd.DataFrame(comparison).set_index(model_column))
    holdout = report["holdout"]
    winner = MODEL_NAMES[report["winner"]][lang]
    st.subheader(t("Holdout evaluation", "Ajratilgan to'plamdagi baholash"))
    st.caption(t(f"{winner} · {report['train_size']:,} training rows · {report['test_size']:,} holdout rows · "
                 f"{report['test_positive']:,} positive holdout cases",
                 f"{winner} · {report['train_size']:,} o'quv satri · {report['test_size']:,} sinov satri · "
                 f"{report['test_positive']:,} musbat sinov holati"))
    for keys in (("accuracy", "precision", "recall"), ("f1", "roc_auc", "average_precision")):
        for column, key in zip(st.columns(3), keys):
            column.metric(METRICS[key][lang], f"{holdout[key]:.3f}", help=METRIC_HELP[key][lang])

    plots = st.tabs([t("Confusion matrix", "Xatolik matritsasi"), "ROC", t("Precision–recall", "Musbat aniqlik–sezgirlik")])
    with plots[0]:
        neg, pos = [label[lang] for label in module.classes]
        matrix = pd.DataFrame(report["confusion"], index=[neg, pos], columns=[neg, pos])
        st.table(matrix)
        st.caption(t("Rows are reference classes. Columns are model predictions.",
                     "Satrlar asl sinflarni, ustunlar model bashoratlarini ko'rsatadi."))
    for panel, key, x_label, y_label in (
        (plots[1], "roc", t("False positive rate", "Xato musbat ulushi"), t("True positive rate", "Haqiqiy musbat ulushi")),
        (plots[2], "pr", METRICS["recall"][lang], METRICS["precision"][lang]),
    ):
        with panel:
            data = pd.DataFrame(report[key], columns=["x", "y"]).assign(point=lambda rows: rows.index)
            curve = alt.Chart(data).mark_line(color=palette["chart"], strokeWidth=3).encode(
                x=alt.X("x:Q", title=x_label, scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("y:Q", title=y_label, scale=alt.Scale(domain=[0, 1])),
                order="point:Q",
            )
            st.altair_chart(chart_theme(curve.properties(height=235), palette), width="stretch", theme=None)
    st.caption(t("These results describe this holdout. The scores have not been externally validated or calibrated.",
                 "Natijalar ushbu sinov to'plamiga taalluqli. Ballar tashqi ma'lumotda tekshirilmagan va kalibrlanmagan."))
    if module.key in {"diabetes", "obesity"}:
        st.caption(t("The holdout uses unweighted survey rows. Compare average precision with the positive-class share. "
                     "A model score may have limited predictive value for an individual.",
                     "Sinovda so'rov satrlari vaznsiz ishlatiladi. O'rtacha musbat aniqlikni musbat sinf ulushi bilan "
                     "taqqoslang. Model bali shaxs uchun cheklangan bashorat qiymatiga ega bo'lishi mumkin."))

    st.subheader(t("Feature importance", "Xususiyatlar ahamiyati"))
    st.caption(t("Permutation importance measures the change in holdout ROC-AUC after shuffling a feature. "
                 "Correlated features can share importance. This chart does not explain the cause of an outcome.",
                 "Permutatsion ahamiyat xususiyat aralashtirilganda sinov ROC-AUC ko'rsatkichi qanday o'zgarishini o'lchaydi. "
                 "Bog'liq xususiyatlar ahamiyatni bo'lishishi mumkin. Grafik natija sababini tushuntirmaydi."))
    importance = pd.DataFrame(report["importance"][:10]).assign(
        label=lambda rows: rows["feature"].map(lambda key: feature_name(module, key, lang))
    )
    bars = alt.Chart(importance).mark_bar(color=palette["chart"], cornerRadiusEnd=3).encode(
        x=alt.X("mean:Q", title=t("Mean ROC-AUC decrease", "ROC-AUC ning o'rtacha pasayishi")),
        y=alt.Y("label:N", sort="-x", title=None),
        tooltip=[
            alt.Tooltip("label:N", title=t("Feature", "Xususiyat")),
            alt.Tooltip("mean:Q", title=t("Mean decrease", "O'rtacha pasayish"), format=".3f"),
            alt.Tooltip("sd:Q", title=t("Shuffle standard deviation", "Aralashtirish standart og'ishi"), format=".3f"),
        ],
    )
    st.altair_chart(chart_theme(bars.properties(height=285), palette), width="stretch", theme=None)


def adult_bmi(height_cm, weight_kg):
    if not (isfinite(height_cm) and isfinite(weight_kg) and height_cm > 0 and weight_kg > 0):
        raise ValueError("Height and weight must be finite positive numbers.")
    value = weight_kg / (height_cm / 100) ** 2
    band = 0 if value < 18.5 else 1 if value < 25 else 2 if value < 30 else 3
    return value, band


def bmi_form(lang, t):
    st.subheader(t("Adult BMI calculator", "Kattalar uchun TMI kalkulyatori"))
    st.caption(t("For an example adult aged 20 or older. The categories are unsuitable during pregnancy and for children.",
                 "20 yosh va undan katta misol uchun. Bu toifalar homiladorlikda yoki bolalar uchun mos emas."))
    with st.form("bmi"):
        a, b = st.columns(2)
        height = a.number_input(t("Height (cm)", "Bo'y (sm)"), 80.0, 250.0, 170.0)
        weight = b.number_input(t("Weight (kg)", "Vazn (kg)"), 20.0, 400.0, 70.0)
        submit = st.form_submit_button(t("Calculate BMI", "TMI ni hisoblash"), type="primary")
    if submit:
        value, category = adult_bmi(height, weight)
        labels = [("Underweight", "Vazn yetishmasligi"), ("Healthy weight range", "Me'yoriy vazn oralig'i"),
                  ("Overweight", "Ortiqcha vazn"), ("Obesity category", "Semizlik toifasi")]
        st.metric(t("BMI (kg/m²)", "TMI (kg/m²)"), f"{value:.1f}")
        st.caption(labels[category][lang])
    st.markdown(f"[{t('CDC adult BMI categories', 'CDC kattalar TMI toifalari')}](https://www.cdc.gov/bmi/adult-calculator/bmi-categories.html)")


def assessment(module, release, lang, t):
    if module.key == "obesity":
        bmi_form(lang, t)
        st.divider()
    st.subheader(t("Model assessment", "Model baholashi"))
    if not release:
        unavailable(module, t)
        return
    st.caption(t("Use demonstration values only. The output is a dataset class from an uncalibrated model.",
                 "Faqat namuna qiymatlaridan foydalaning. Natija kalibrlanmagan model bergan to'plam sinfidir."))
    values = {}
    if module.key == "heart":
        values = release["defaults"].copy()
        st.caption(t("The form starts with training-set medians and most common categories. Edit these example values to explore the model.",
                     "Shakl o'quv to'plamidagi medianalar va eng ko'p uchraydigan toifalardan boshlanadi. Modelni o'rganish uchun misol qiymatlarini o'zgartiring."))
    if module.key == "breast":
        if not release["demos"]:
            st.info(t("There are no complete demonstration cases.", "To'liq namuna holatlari mavjud emas."))
            return
        case = st.selectbox(t("Demonstration case", "Namuna holati"), range(len(release["demos"])),
                            format_func=lambda i: t(f"Case {i + 1}", f"{i + 1}-holat"))
        values = release["demos"][case].copy()
        if module.key == "breast":
            st.caption(t("Measurements are from cell nuclei in a fine-needle aspirate sample.",
                         "O'lchovlar ingichka ignali aspiratsiya namunasidagi hujayra yadrolaridan olingan."))
        with st.expander(t("View sample measurements", "Namuna o'lchovlarini ko'rish")):
            sample = {
                feature_name(module, key, lang): next(
                    (label[lang] for feature in module.features if feature.key == key
                     for code, label in feature.options if code == value),
                    f"{value:.4g}",
                )
                for key, value in values.items()
            }
            st.table(pd.Series(sample, name=t("Value", "Qiymat")))
    with st.form(f"assessment_{module.key}"):
        if module.key != "breast":
            columns = st.columns(2)
            for index, feature in enumerate(module.features):
                column = columns[index % len(columns)]
                if feature.options:
                    choices = dict(feature.options)
                    values[feature.key] = column.selectbox(
                        feature.label[lang], list(choices),
                        index=list(choices).index(values.get(feature.key, next(iter(choices)))),
                        format_func=lambda code, names=choices: names[code][lang],
                        key=f"{module.key}_{feature.key}",
                    )
                elif module.key == "heart":
                    observed = [group["quantiles"] for group in release["exploration"][feature.key].values()
                                if "quantiles" in group]
                    example = float(values[feature.key])
                    minimum = min([example, *(row[0] for row in observed)])
                    maximum = max([example, *(row[-1] for row in observed)])
                    values[feature.key] = column.number_input(
                        feature.label[lang], minimum, maximum, example, step=0.1 if feature.key == "oldpeak" else 1.0,
                        key=f"{module.key}_{feature.key}",
                    )
                else:
                    values[feature.key] = column.number_input(feature.label[lang], 20, 80, 45, key=feature.key)
        submitted = st.form_submit_button(t("Show model class", "Model sinfini ko'rsatish"), type="primary")
    if submitted:
        pipeline = cached_pipeline(module.key, release["artifact_sha256"])
        result = predict_class(pipeline, values, release["features"], release["report"].get("threshold", 0.5))
        st.info(t("Estimated dataset class", "Model baholagan to'plam sinfi") + f" · {module.classes[result][lang]}")
        st.caption(DISCLAIMER[lang])


def run():
    st.set_page_config(page_title="AI-Med | Educational health assessments", page_icon="✚", layout="wide")
    lang = st.sidebar.radio("Language / Til", (0, 1), format_func=lambda value: ("English", "O'zbekcha")[value],
                            horizontal=True, key="language")

    def t(en, uz):
        return (en, uz)[lang]

    theme_labels = {"light": "Light / Yorug'", "dark": "Dark / Qorong'i"}
    theme = st.sidebar.radio("Appearance / Ko'rinish", list(theme_labels), horizontal=True, key="appearance",
                             format_func=theme_labels.__getitem__)
    palette = PALETTES[theme]
    st.markdown(stylesheet(palette), unsafe_allow_html=True)
    st.sidebar.markdown('<div class="amed-brand"><b>✚</b> AI-MED</div>', unsafe_allow_html=True)
    st.sidebar.caption(t("Educational health assessments", "Ta'limiy sog'liq baholashlari"))
    releases = {}
    invalid = []
    for key in MODULES:
        try:
            releases[key] = read_release(key)
        except (OSError, ValueError):
            releases[key] = None
            invalid.append(key)
    if "module" not in st.session_state:
        st.session_state.module = "breast"
    title = t("Health assessment lab", "Sog'liqni baholash laboratoriyasi")
    tagline = t("Explore health datasets, compare models, and try a guided assessment.",
                "Sog'liq ma'lumotlarini o'rganing, modellarni taqqoslang va namunaviy baholashni sinang.")
    st.markdown(f'<section class="amed-hero"><h1>{escape(title)}</h1><p>{escape(tagline)}</p></section>',
                unsafe_allow_html=True)
    st.caption(DISCLAIMER[lang])
    for column, module in zip(st.columns(4), MODULES.values()):
        with column, st.container(border=True):
            ready = releases[module.key] is not None
            status = (
                t("Model available", "Model mavjud") if ready else
                t("BMI calculator available", "TMI kalkulyatori mavjud") if module.key == "obesity" else
                t("Verified data required", "Tasdiqlangan ma'lumot kerak")
            )
            st.markdown(f'<div class="amed-card-title">{escape(module.title[lang])}</div>'
                        f'<div class="amed-status" data-ready="{str(ready).lower()}">{escape(status)}</div>',
                        unsafe_allow_html=True)

            def select_module(key):
                st.session_state.module = key

            st.button(t("Selected", "Tanlangan") if st.session_state.module == module.key else t("Open", "Ochish"),
                      key=f"open_{module.key}", on_click=select_module, args=(module.key,),
                      type="primary" if st.session_state.module == module.key else "secondary",
                      disabled=st.session_state.module == module.key, width="stretch")
    module = MODULES[st.session_state.module]
    release = releases[module.key]
    st.header(module.title[lang], anchor=False)
    st.caption(module.summary[lang])
    if module.key in invalid:
        st.warning(t("This model release did not pass integrity or version checks.",
                     "Model relizi yaxlitlik yoki versiya tekshiruvidan o'tmadi."))
    chosen = st.radio(t("Module section", "Modul bo'limi"), range(len(TABS)), horizontal=True,
                      format_func=lambda index: TABS[index][lang], key=f"section_{module.key}")
    if chosen == 0:
        overview(module, release, lang, t)
    elif chosen == 3:
        assessment(module, release, lang, t)
    elif release is None:
        unavailable(module, t)
    elif chosen == 1:
        exploration(module, release, lang, t, palette)
    else:
        model_lab(module, release, lang, t, palette)
