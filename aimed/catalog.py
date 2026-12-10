from dataclasses import dataclass

Text = tuple[str, str]

YES_NO = ((0, ("No", "Yo'q")), (1, ("Yes", "Ha")))

@dataclass(frozen=True)
class Feature:
    key: str
    label: Text
    options: tuple[tuple[int, Text], ...] = ()


@dataclass(frozen=True)
class Module:
    key: str
    title: Text
    summary: Text
    limitation: Text
    source: str
    download: str
    classes: tuple[Text, Text]
    features: tuple[Feature, ...] = ()

    @property
    def columns(self):
        return [feature.key for feature in self.features]


DIABETES = Module(
    "diabetes", ("Diabetes", "Diabet"),
    ("Learn how a survey model classifies the released BRFSS diabetes indicator.",
     "So'rovnoma modeli BRFSS diabet indikatorini qanday tasniflashini o'rganing."),
    ("The label is self-reported and the positive binary class includes prediabetes or diabetes. "
     "The survey is cross-sectional and cannot estimate future or undiagnosed disease.",
     "Belgi respondent javobiga asoslangan. Musbat sinf prediabet yoki diabetni o'z ichiga oladi. "
     "Bir davrda olingan so'rov kelajakdagi yoki aniqlanmagan kasallikni baholay olmaydi."),
    "https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators",
    "https://archive.ics.uci.edu/static/public/891/cdc+diabetes+health+indicators.zip",
    (("No reported indicator", "Indikator qayd etilmagan"), ("Positive survey indicator", "So'rov indikatori musbat")),
    (
        Feature("HighBP", ("Reported high blood pressure", "Yuqori qon bosimi qayd etilgan"), YES_NO),
        Feature("HighChol", ("Reported high cholesterol", "Yuqori xolesterin qayd etilgan"), YES_NO),
        Feature("Smoker", ("At least 100 lifetime cigarettes", "Umr davomida kamida 100 ta sigaret"), YES_NO),
        Feature("PhysActivity", ("Physical activity in the past 30 days", "Oxirgi 30 kundagi jismoniy faollik"), YES_NO),
        Feature("Fruits", ("Fruit at least once daily", "Har kuni kamida bir marta meva"), YES_NO),
        Feature("Veggies", ("Vegetables at least once daily", "Har kuni kamida bir marta sabzavot"), YES_NO),
        Feature("Age", ("Age band (years)", "Yosh guruhi (yil)"), tuple(
            (index, (label, label)) for index, label in enumerate(
                ("18–24", "25–29", "30–34", "35–39", "40–44", "45–49", "50–54",
                 "55–59", "60–64", "65–69", "70–74", "75–79", "80+"), 1
            )
        )),
        Feature("GenHlth", ("Self-rated general health", "Sog'liqning shaxsiy bahosi"), (
            (1, ("Excellent", "A'lo")), (2, ("Very good", "Juda yaxshi")), (3, ("Good", "Yaxshi")),
            (4, ("Fair", "Qoniqarli")), (5, ("Poor", "Yomon"))
        )),
    )
)

HEART = Module(
    "heart", ("Heart Disease", "Yurak kasalligi"),
    ("Explore classification of the Cleveland clinical dataset's heart disease label.",
     "Klivlend klinik ma'lumotlarida yurak kasalligi belgisining tasnifini o'rganing."),
    ("This small historic clinical cohort includes test measurements and does not estimate future risk "
     "or establish accuracy for a general population.",
     "Kichik tarixiy klinik to'plam tekshiruv o'lchovlarini o'z ichiga oladi. Model kelajakdagi xavfni "
     "baholamaydi va umumiy aholi uchun aniqligi tasdiqlanmagan."),
    "https://archive.ics.uci.edu/dataset/45/heart+disease",
    "https://archive.ics.uci.edu/static/public/45/heart+disease.zip",
    (("Dataset class 0", "To'plam sinfi 0"), ("Dataset class 1–4", "To'plam sinfi 1–4")),
    (
        Feature("age", ("Age (years)", "Yosh (yil)")),
        Feature("sex", ("Recorded sex", "Qayd etilgan jins"), ((0, ("Female", "Ayol")), (1, ("Male", "Erkak")))),
        Feature("cp", ("Chest pain category", "Ko'krak og'rig'i turi"), (
            (1, ("Typical angina", "Tipik stenokardiya")), (2, ("Atypical angina", "Atipik stenokardiya")),
            (3, ("Non-anginal pain", "Stenokardiyaga oid bo'lmagan og'riq")), (4, ("Asymptomatic", "Alomatsiz"))
        )),
        Feature("trestbps", ("Resting blood pressure (mmHg)", "Tinch holatdagi qon bosimi (mmHg)")),
        Feature("chol", ("Serum cholesterol (mg/dL)", "Qon zardobidagi xolesterin (mg/dL)")),
        Feature("fbs", ("Fasting blood sugar above 120 mg/dL", "Och qoringa qon shakari 120 mg/dL dan yuqori"), YES_NO),
        Feature("restecg", ("Resting ECG code", "Tinch holatdagi EKG kodi"),
                ((0, ("Normal", "Me'yorida")), (1, ("ST–T abnormality", "ST–T o'zgarishi")),
                 (2, ("Probable or definite LV hypertrophy", "Chap qorincha gipertrofiyasi ehtimoli yoki mavjud")))),
        Feature("thalach", ("Maximum heart rate (beats/min)", "Maksimal yurak urishi (marta/daq)")),
        Feature("exang", ("Exercise-induced angina", "Yuklamadan keyingi stenokardiya"), YES_NO),
        Feature("oldpeak", ("Exercise-induced ST depression", "Yuklama sababli ST depressiyasi")),
        Feature("slope", ("Peak exercise ST slope", "Eng yuqori yuklamadagi ST qiyaligi"),
                ((1, ("Upsloping", "Ko'tariluvchi")), (2, ("Flat", "Tekis")), (3, ("Downsloping", "Pasayuvchi")))),
        Feature("ca", ("Major vessels on fluoroscopy (count)", "Fluoroskopiyada ko'ringan yirik tomirlar (soni)"),
                tuple((i, (str(i), str(i))) for i in range(4))),
        Feature("thal", ("Thallium stress-test result", "Talliy bilan yuklama sinovi natijasi"),
                ((3, ("Normal", "Me'yorida")), (6, ("Fixed defect", "Doimiy nuqson")),
                 (7, ("Reversible defect", "Qaytuvchan nuqson")))),
    )
)

OBESITY = Module(
    "obesity", ("Obesity", "Semizlik"),
    ("Calculate adult BMI and explore an NHANES model of a current BMI-defined category.",
     "Kattalar tana massasi indeksini (TMI) hisoblang va NHANES modelining joriy TMI toifasini o'rganing."),
    ("BMI is a screening measure. The NHANES classroom model uses age, recorded sex and reported activity. "
     "It does not estimate future obesity, body composition or nationally weighted prevalence.",
     "TMI dastlabki baholash ko'rsatkichidir. NHANES o'quv modeli yosh, qayd etilgan jins va jismoniy "
     "faollikdan foydalanadi. U kelajakdagi semizlikni, tana tarkibini yoki milliy vaznli tarqalishni baholamaydi."),
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.htm",
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.xpt",
    (("Measured BMI below 30", "O'lchangan TMI 30 dan past"), ("Measured BMI at least 30", "O'lchangan TMI kamida 30")),
    (
        Feature("RIDAGEYR", ("Age (years)", "Yosh (yil)")),
        Feature("RIAGENDR", ("Recorded sex", "Qayd etilgan jins"), ((1, ("Male", "Erkak")), (2, ("Female", "Ayol")))),
        Feature("PAQ605", ("Vigorous work activity", "Ishdagi yuqori jadallikdagi faollik"), YES_NO),
        Feature("PAQ620", ("Moderate work activity", "Ishdagi o'rtacha jadallikdagi faollik"), YES_NO),
        Feature("PAQ650", ("Vigorous recreation", "Bo'sh vaqtdagi yuqori jadallikdagi faollik"), YES_NO),
    )
)

BREAST = Module(
    "breast", ("Breast Cancer", "Ko'krak bezi saratoni"),
    ("Wisconsin Diagnostic Breast Cancer • classify a sampled breast mass using cell measurements.",
     "Viskonsin diagnostik to'plami • ko'krak bezidan olingan namunani hujayra o'lchovlari orqali tasniflang."),
    ("The inputs come from digitized fine-needle aspirate images. This is an example-based classification "
     "of a sampled breast mass, with no clinical or population screening validation.",
     "Kiritmalar ingichka ignali aspiratsiya tasvirlaridan olingan. Bu ko'krak bezidan olingan namunani "
     "misol asosida tasniflash mashqi. Klinik yoki ommaviy skrining uchun tekshirilmagan."),
    "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
    "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip",
    (("Benign sample class", "Yaxshi sifatli namuna sinfi"), ("Malignant sample class", "Yomon sifatli namuna sinfi")),
)

MODULES = {module.key: module for module in (DIABETES, HEART, OBESITY, BREAST)}
