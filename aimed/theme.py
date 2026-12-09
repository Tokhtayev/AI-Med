"""Color tokens shared between Streamlit styling and charts."""

PALETTES = {
    "light": {
        "bg": "#f3f7fa", "surface": "#ffffff", "subtle": "#eaf1f6", "ink": "#14283d",
        "muted": "#425a6f", "line": "#d5e1eb", "accent": "#087b75", "accent_ink": "#ffffff",
        "chart": "#087b75", "second": "#5754a6", "hero": "#14314b", "hero_end": "#155d63",
    },
    "dark": {
        "bg": "#101b29", "surface": "#172638", "subtle": "#213247", "ink": "#edf5fa",
        "muted": "#b8cede", "line": "#31465d", "accent": "#68d7c5", "accent_ink": "#0b2a2b",
        "chart": "#68d7c5", "second": "#b7a9fa", "hero": "#163354", "hero_end": "#155b64",
    },
}


def stylesheet(palette):
    return """
<style>
.stApp, [data-testid="stHeader"] { background: var(--app-bg); }
.stApp { color-scheme: __MODE__; }
[data-testid="stSidebar"], [data-testid="stMetric"] { background: var(--app-surface); }
[data-testid="stSidebar"] { border-right: 1px solid var(--app-line); }
[data-testid="stMainBlockContainer"] { max-width: 1220px; padding: 3.6rem 2.8rem 2.5rem; }
[data-testid="stAppViewContainer"] :is(h1,h2,h3,h4,p,label), [data-testid="stSidebar"] :is(p,h1,h2,h3,label) {
    color: var(--app-ink);
}
[data-testid="stCaptionContainer"] p, [data-testid="stCaptionContainer"] p * {
    color: var(--app-muted) !important;
}
[data-testid="stMetric"] { padding: 1rem; border: 1px solid var(--app-line); border-radius: .8rem; }
[data-testid="stMetricValue"], [data-testid="stExpander"] summary, [role="tab"] { color: var(--app-ink); }
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stForm"], [data-testid="stExpander"] details {
    border-color: var(--app-line);
}
[data-testid="stVerticalBlockBorderWrapper"]:has(.amed-card-title) { background: var(--app-surface); }
[data-testid="stTable"] :is(th,td) { color: var(--app-ink); border-color: var(--app-line); }
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stNumberInput"] button, [data-baseweb="select"] > div, [data-baseweb="popover"],
[data-baseweb="popover"] ul, [data-baseweb="popover"] li {
    color: var(--app-ink);
    background-color: var(--app-surface);
    border-color: var(--app-line);
}
.stApp [data-testid="stBaseButton-secondary"], .stApp [data-testid="stBaseButton-secondaryFormSubmit"] {
    background: var(--app-surface);
    color: var(--app-ink);
    border-color: var(--app-line);
}
.stApp [data-testid="stBaseButton-primary"], .stApp [data-testid="stBaseButton-primaryFormSubmit"] {
    background: var(--app-accent);
    color: var(--app-accent_ink);
    border-color: var(--app-accent);
}
.stApp button p { color: inherit !important; }
.stApp button:focus-visible, .stApp a:focus-visible { outline: 2px solid var(--app-chart); outline-offset: 3px; }
.stApp a { color: var(--app-accent); }
.amed-brand {
    font-size: 1.3rem; font-weight: 760; letter-spacing: .03em; color: var(--app-ink);
}
.amed-brand b { color: var(--app-accent); margin-right: .35rem; }
.amed-hero {
    background: linear-gradient(118deg,var(--app-hero),var(--app-hero_end));
    padding: clamp(1.2rem,4vw,2.5rem);
    border: 1px solid color-mix(in srgb,var(--app-line),transparent 35%);
    border-radius: 1.15rem; margin: .1rem 0 .55rem;
}
.amed-hero h1 { color: #fff !important; font-weight: 750; font-size: clamp(1.85rem,4vw,3rem); margin: 0; }
.amed-hero p { color: #e3f0f6 !important; margin: .6rem 0 0; max-width: 52ch; }
.amed-card-title { font-size: 1rem; font-weight: 750; color: var(--app-ink); }
.amed-status { font-size: .8rem; color: var(--app-muted); margin: .35rem 0 .2rem; }
.amed-status[data-ready="true"] { color: var(--app-accent); }
@media(max-width: 720px) {
   [data-testid="stMainBlockContainer"] { padding-left: 1rem; padding-right: 1rem; }
   .amed-hero { border-radius: .8rem; }
   [data-testid="stHorizontalBlock"]:has(.amed-card-title) { flex-wrap: wrap; }
   [data-testid="stHorizontalBlock"]:has(.amed-card-title) > [data-testid="stColumn"] {
       min-width: min(10rem, 100%);
   }
}
</style>
""".replace("__MODE__", "dark" if palette is PALETTES["dark"] else "light").replace(
        "<style>", "<style>\n.stApp {" + "".join(f"--app-{key}:{value};" for key, value in palette.items()) + "}"
    )
