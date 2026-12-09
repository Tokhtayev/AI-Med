"""Localized educational terms, model names and feature labels."""


MODEL_NAMES = {
    "baseline": ("Baseline", "Tayanch model"),
    "logistic": ("Logistic regression", "Logistik regressiya"),
    "forest": ("Random forest", "Tasodifiy o'rmon"),
    "tree": ("Decision tree", "Qaror daraxti"),
    "neighbors": ("K-nearest neighbors", "K ta eng yaqin qo'shni"),
}
METRICS = {
    "accuracy": ("Accuracy", "Umumiy aniqlik"),
    "precision": ("Precision", "Musbat bashorat aniqligi"),
    "recall": ("Recall", "Sezgirlik"),
    "f1": ("F1 score", "F1 ko'rsatkichi"),
    "roc_auc": ("ROC-AUC", "ROC-AUC"),
    "average_precision": ("Average precision", "O'rtacha musbat aniqlik"),
}
METRIC_HELP = {
    "accuracy": ("Fraction of all cases classified correctly.", "Barcha holatlar orasida to'g'ri tasniflangan ulush."),
    "precision": ("Fraction of positive predictions that were correct.", "Musbat bashoratlar orasida to'g'ri bashoratlar ulushi."),
    "recall": ("Fraction of actual positives that the model found.", "Haqiqiy musbat holatlar orasida model topgan ulush."),
    "f1": ("Harmonic mean of precision and recall.", "Musbat bashorat aniqligi va sezgirlikning garmonik o'rtachasi."),
    "roc_auc": ("How well the scores rank positive cases above negative cases.",
                "Ballar musbat holatlarni manfiy holatlardan qanchalik yaxshi ajratishini bildiradi."),
    "average_precision": ("Summarizes precision across recall levels. Compare it with the holdout positive fraction.",
                          "Turli sezgirlik darajalaridagi musbat aniqlikni umumlashtiradi. Uni sinovdagi musbat ulush bilan taqqoslang."),
}

BREAST_MEASURES = {
    "radius": ("radius", "radius"),
    "texture": ("texture", "tekstura"),
    "perimeter": ("perimeter", "perimetr"),
    "area": ("area", "yuza"),
    "smoothness": ("smoothness", "silliqlik"),
    "compactness": ("compactness", "ixchamlik"),
    "concavity": ("concavity", "botiqlik"),
    "concave points": ("concave points", "botiq nuqtalar"),
    "symmetry": ("symmetry", "simmetriya"),
    "fractal dimension": ("fractal dimension", "fraktal o'lcham"),
}


def feature_name(module, key: str, language: int) -> str:
    translated = next((feature.label for feature in module.features if feature.key == key), None)
    if translated is not None:
        return translated[language]
    for prefix, index, templates in (
        ("mean ", slice(5, None), ("Mean {}", "O'rtacha {}")),
        ("worst ", slice(6, None), ("Largest values: {}", "Eng katta qiymatlar: {}")),
        (" error", slice(None, -6), ("Standard error: {}", "Standart xato: {}")),
    ):
        if (key.startswith(prefix) if prefix.endswith(" ") else key.endswith(prefix)):
            measure = BREAST_MEASURES.get(key[index])
            if measure:
                return templates[language].format(measure[language])
    return key
