"""
CIS 2450: Music Recommendation System — Interactive Dashboard
Run: pip install dash plotly pandas scikit-learn numpy
     python dashboard.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, html, dcc, dash_table, Input, Output

PURPLE = "#667eea"
INDIGO = "#764ba2"
TEAL   = "#43b89c"
ROSE   = "#e06c75"
AMBER  = "#e5c07b"
BG     = "#f4f6fb"
CARD_BG = "#ffffff"
TEXT   = "#2d3142"
MUTED  = "#6c757d"

AUDIO_FEATURES = [
    "danceability", "energy", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence",
]


def _load_data():
    # Prepared features + liked target
    df_prep = pd.read_csv("data/processed/prepared_dataset.csv")

    df_merged = (
        pd.read_csv("data/processed/merged_dataset.csv")
        .dropna(subset=["track_name", "artists"])
        .sort_values("popularity", ascending=False)
        .drop_duplicates(subset=["track_name", "artists"], keep="first")
        .reset_index(drop=True)
    )

    df = pd.concat(
        [df_merged[["track_name", "artists", "popularity"]].reset_index(drop=True),
         df_prep.reset_index(drop=True)],
        axis=1,
    )

    df["log_listeners"]  = np.log1p(df["lastfm_listeners"])
    df["log_playcount"]  = np.log1p(df["lastfm_playcount"])
    raw_ratio            = df["lastfm_playcount"] / df["lastfm_listeners"].clip(lower=1)
    df["log_play_ratio"] = np.log1p(raw_ratio)
    df["listener_tier"]  = pd.qcut(df["log_listeners"], q=5, labels=[0,1,2,3,4]).astype(int)

    # ── Model artefacts — from 05_modeling.ipynb ─────────────────────────────
    all_metrics = pd.DataFrame([
        {"Model": "Logistic Regression",  "Accuracy": 0.781, "Precision": 0.561, "Recall": 0.816, "F1": 0.665, "ROC-AUC": 0.878},
        {"Model": "Random Forest",        "Accuracy": 0.850, "Precision": 0.750, "Recall": 0.780, "F1": 0.690, "ROC-AUC": 0.911},
        {"Model": "Gradient Boosting",    "Accuracy": 0.850, "Precision": 0.720, "Recall": 0.720, "F1": 0.720, "ROC-AUC": 0.912},
        {"Model": "Tuned Random Forest",  "Accuracy": 0.850, "Precision": 0.750, "Recall": 0.780, "F1": 0.720, "ROC-AUC": 0.915},
        {"Model": "Tuned Grad. Boosting", "Accuracy": 0.850, "Precision": 0.720, "Recall": 0.720, "F1": 0.720, "ROC-AUC": 0.914},
    ])

    # Final model headline metrics
    metrics = {"Accuracy": 0.850, "Precision": 0.750, "Recall": 0.780, "F1": 0.720, "ROC-AUC": 0.915}

    # Confusion matrix — Logistic Regression baseline (1,532 test samples)
    cm_lr = np.array([[863, 261], [75, 333]])

    # Feature importance — Tuned Random Forest
    feat_imp = pd.Series({
        "genre_encoded":         0.211,
        "log_playcount":         0.149,
        "log_listeners":         0.137,
        "log_play_ratio":        0.068,
        "listener_tier":         0.055,
        "acousticness":          0.047,
        "danceability":          0.043,
        "duration_s":            0.041,
        "valence":               0.038,
        "liveness":              0.035,
        "mood_score":            0.030,
        "energy_loudness":       0.027,
        "raw_feel":              0.025,
        "energy":                0.024,
        "loudness":              0.022,
        "speechiness":           0.019,
        "instrumentalness":      0.017,
        "acoustic_instrumental": 0.012,
        "explicit":              0.008,
        "mode":                  0.007,
        "time_signature":        0.005,
    }).sort_values(ascending=True)

    # Feature importance by category
    feat_imp_category = pd.DataFrame([
        {"Category": "Social (Last.fm)", "Total Importance": 0.409},
        {"Category": "Audio (Spotify)",  "Total Importance": 0.276},
        {"Category": "Genre",            "Total Importance": 0.211},
        {"Category": "Interaction",      "Total Importance": 0.104},
    ]).sort_values("Total Importance", ascending=False)

    # Feature correlations with target
    feat_corr = pd.Series({
        "genre_encoded":         0.507,
        "listener_tier":         0.343,
        "log_play_ratio":        0.277,
        "log_playcount":         0.275,
        "log_listeners":         0.259,
        "raw_feel":             -0.096,
        "instrumentalness":     -0.091,
        "liveness":             -0.089,
        "explicit":              0.077,
        "danceability":          0.069,
        "speechiness":          -0.058,
        "duration_s":           -0.052,
        "loudness":              0.048,
        "valence":              -0.046,
        "energy":               -0.029,
        "mode":                 -0.026,
        "acousticness":         -0.026,
        "time_signature":        0.026,
        "acoustic_instrumental": -0.022,
        "mood_score":           -0.021,
        "energy_loudness":      -0.014,
    }).sort_values(key=abs, ascending=True)

    return df, metrics, all_metrics, cm_lr, feat_imp, feat_imp_category, feat_corr


DF, MODEL_METRICS, ALL_METRICS, CM, FEAT_IMP, FEAT_IMP_CAT, FEAT_CORR = _load_data()

GENRES  = sorted(DF["track_genre"].unique())
ARTISTS = sorted(DF["artists"].unique())

# ── Layout  ────────────────────────────────────────────────────────────

def _card(children, style=None):
    base = {
        "background": CARD_BG, "borderRadius": "12px",
        "padding": "20px 24px",
        "boxShadow": "0 2px 12px rgba(0,0,0,.07)",
        "marginBottom": "20px",
    }
    if style:
        base.update(style)
    return html.Div(children, style=base)


def _section_title(text):
    return html.H3(text, style={
        "color": PURPLE, "fontWeight": "700",
        "marginBottom": "14px", "fontSize": "15px",
        "textTransform": "uppercase", "letterSpacing": "1px",
    })


def _kpi(label, value, color=PURPLE):
    return html.Div([
        html.Div(value, style={"fontSize": "2rem", "fontWeight": "800",
                               "color": color, "lineHeight": "1.1"}),
        html.Div(label, style={"fontSize": "12px", "color": MUTED, "marginTop": "4px"}),
    ], style={
        "background": BG, "borderRadius": "10px",
        "padding": "16px 20px", "textAlign": "center", "flex": "1",
    })


def _chart_layout(height=300):
    return dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=TEXT),
        margin=dict(l=10, r=10, t=20, b=10), height=height,
        xaxis=dict(showgrid=True, gridcolor="#eef0f5", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="#eef0f5", zeroline=False),
    )


# ── Tab layouts ───────────────────────────────────────────────────────────────

def tab_overview():
    total   = len(DF)
    liked   = int(DF["liked"].sum())
    genres  = DF["track_genre"].nunique()
    artists = DF["artists"].nunique()

    return html.Div([
        _card(html.Div([
            _kpi("Total Tracks",     f"{total:,}"),
            _kpi("Liked (≥50 pop.)", f"{liked:,}",  TEAL),
            _kpi("Genres",           str(genres),    INDIGO),
            _kpi("Artists",          str(artists),   AMBER),
        ], style={"display": "flex", "gap": "16px", "flexWrap": "wrap"})),

        html.Div([
            html.Div([_card([_section_title("Popularity Distribution"),
                             dcc.Graph(id="ov-pop-hist", config={"displayModeBar": False})])],
                     style={"flex": "1", "minWidth": "320px"}),
            html.Div([_card([_section_title("Tracks per Genre (Top 20)"),
                             dcc.Graph(id="ov-genre-bar", config={"displayModeBar": False})])],
                     style={"flex": "1", "minWidth": "320px"}),
        ], style={"display": "flex", "gap": "20px", "flexWrap": "wrap"}),

        html.Div([
            html.Div([_card([_section_title("Liked vs Not-Liked"),
                             dcc.Graph(id="ov-pie", config={"displayModeBar": False})])],
                     style={"flex": "0 0 300px"}),
            html.Div([_card([_section_title("Energy vs Danceability (coloured by Liked)"),
                             dcc.Graph(id="ov-scatter", config={"displayModeBar": False})])],
                     style={"flex": "1", "minWidth": "320px"}),
        ], style={"display": "flex", "gap": "20px", "flexWrap": "wrap"}),
    ])


def tab_eda():
    return html.Div([
        _card([
            _section_title("Audio Feature Explorer"),
            html.Div([
                html.Div([
                    html.Label("Feature (X)", style={"fontWeight": "600", "marginBottom": "6px", "display": "block"}),
                    dcc.Dropdown(id="eda-x-feat",
                                 options=[{"label": f, "value": f} for f in AUDIO_FEATURES],
                                 value="danceability", clearable=False),
                ], style={"flex": "1"}),
                html.Div([
                    html.Label("Feature (Y)", style={"fontWeight": "600", "marginBottom": "6px", "display": "block"}),
                    dcc.Dropdown(id="eda-y-feat",
                                 options=[{"label": f, "value": f} for f in AUDIO_FEATURES],
                                 value="energy", clearable=False),
                ], style={"flex": "1"}),
                html.Div([
                    html.Label("Filter Genre", style={"fontWeight": "600", "marginBottom": "6px", "display": "block"}),
                    dcc.Dropdown(id="eda-genre-filter",
                                 options=[{"label": "All", "value": "All"}] +
                                         [{"label": g, "value": g} for g in GENRES],
                                 value="All", clearable=False),
                ], style={"flex": "1"}),
            ], style={"display": "flex", "gap": "16px", "flexWrap": "wrap", "marginBottom": "16px"}),
            dcc.Graph(id="eda-scatter", config={"displayModeBar": False}),
        ]),

        html.Div([
            html.Div([
                _card([
                    _section_title("Feature Distributions by Liked"),
                    html.Div([
                        html.Label("Feature", style={"fontWeight": "600", "marginBottom": "6px", "display": "block"}),
                        dcc.Dropdown(id="eda-box-feat",
                                     options=[{"label": f, "value": f} for f in AUDIO_FEATURES],
                                     value="valence", clearable=False),
                    ], style={"marginBottom": "12px"}),
                    dcc.Graph(id="eda-box", config={"displayModeBar": False}),
                ])
            ], style={"flex": "1", "minWidth": "320px"}),
            html.Div([
                _card([
                    _section_title("Log-Transform: Last.fm Signals"),
                    dcc.Graph(id="eda-log-hist", config={"displayModeBar": False}),
                ])
            ], style={"flex": "1", "minWidth": "320px"}),
        ], style={"display": "flex", "gap": "20px", "flexWrap": "wrap"}),
    ])


def tab_genre():
    return html.Div([
        _card([
            _section_title("Genre Deep-Dive"),
            html.Div([
                html.Div([
                    html.Label("Select Genre", style={"fontWeight": "600", "marginBottom": "6px", "display": "block"}),
                    dcc.Dropdown(id="genre-select",
                                 options=[{"label": g, "value": g} for g in GENRES],
                                 value=GENRES[0], clearable=False),
                ], style={"flex": "1"}),
            ], style={"display": "flex", "gap": "16px", "marginBottom": "16px"}),
        ]),
        html.Div([
            html.Div([_card([_section_title("Average Audio Profile"),
                             dcc.Graph(id="genre-radar", config={"displayModeBar": False})])],
                     style={"flex": "1", "minWidth": "320px"}),
            html.Div([_card([_section_title("Top Artists in Genre"),
                             dcc.Graph(id="genre-artists-bar", config={"displayModeBar": False})])],
                     style={"flex": "1", "minWidth": "320px"}),
        ], style={"display": "flex", "gap": "20px", "flexWrap": "wrap"}),
        _card([_section_title("Liked Rate per Genre (all genres)"),
               dcc.Graph(id="genre-liked-rate", config={"displayModeBar": False})]),
    ])


def tab_model():
    m = MODEL_METRICS
    return html.Div([

        # Final model KPIs
        _card([
            _section_title("Final Model: Tuned Random Forest — Test Set Performance"),
            html.Div([
                _kpi("Accuracy",  f"{m['Accuracy']*100:.1f}%",  PURPLE),
                _kpi("Precision", f"{m['Precision']*100:.1f}%", INDIGO),
                _kpi("Recall",    f"{m['Recall']*100:.1f}%",    TEAL),
                _kpi("F1",        f"{m['F1']*100:.1f}%",        AMBER),
                _kpi("ROC-AUC",   f"{m['ROC-AUC']*100:.1f}%",  ROSE),
            ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap"}),
        ]),

        # Model comparison bar charts
        html.Div([
            html.Div([_card([_section_title("ROC-AUC by Model"),
                             dcc.Graph(id="model-roc-bar", config={"displayModeBar": False})])],
                     style={"flex": "1", "minWidth": "300px"}),
            html.Div([_card([_section_title("Accuracy by Model"),
                             dcc.Graph(id="model-acc-bar", config={"displayModeBar": False})])],
                     style={"flex": "1", "minWidth": "300px"}),
        ], style={"display": "flex", "gap": "20px", "flexWrap": "wrap"}),

        # Confusion matrix (LR baseline) + RF feature importance
        html.Div([
            html.Div([_card([_section_title("Confusion Matrix — Logistic Regression Baseline"),
                             dcc.Graph(id="model-cm", config={"displayModeBar": False})])],
                     style={"flex": "1", "minWidth": "300px"}),
            html.Div([_card([_section_title("Feature Importance — Tuned Random Forest"),
                             dcc.Graph(id="model-feat-imp", config={"displayModeBar": False})])],
                     style={"flex": "1", "minWidth": "300px"}),
        ], style={"display": "flex", "gap": "20px", "flexWrap": "wrap"}),

        # Feature importance by category
        _card([
            _section_title("Feature Importance by Category — Tuned Random Forest"),
            dcc.Graph(id="model-cat-bar", config={"displayModeBar": False}),
        ]),

        # Analysis notes
        _card([
            _section_title("Model Selection & Analysis Notes"),
            html.Ul([
                html.Li("Three model families evaluated: Logistic Regression (baseline), Random Forest, and Gradient Boosting and tuned with RandomizedSearchCV (5-fold CV, scoring=ROC-AUC)."),
                html.Li("Tuned Random Forest is the final model (ROC-AUC 0.915, 85% accuracy), edging out Tuned Gradient Boosting (0.914) and providing clearer feature importance for interpretation."),
                html.Li("Both ensemble models significantly outperform the LR baseline (0.878), confirming non-linear feature relationships a linear model cannot capture."),
                html.Li("genre_encoded is the single strongest predictor (importance 0.211), followed by log_playcount (0.149) and log_listeners (0.137); all of which are social or genre signals."),
                html.Li("Social features (Last.fm) account for 40.9% of total importance despite being only 4 of 21 features, strongly validating the multi-source data strategy."),
                html.Li("Audio features (Spotify) contribute 27.6% combined. They are individually weaker but form an important second layer of signal."),
                html.Li("LR confusion matrix: 863 TN, 333 TP, 261 FP, 75 FN. Low false negatives confirms strong recall, which is the most critical metric for a recommendation system."),
                html.Li("Least important features: mode, time_signature, explicit. The major/minor key and explicit content have minimal bearing on popularity."),
                html.Li("Relatively small gains from tuning (LR→RF: +3.3% ROC-AUC; RF tuning: +0.4%) suggest feature engineering was already strong, thus any further gains are more likely from additional features."),
            ], style={"color": TEXT, "lineHeight": "1.9", "fontSize": "14px"}),
        ]),
    ])


def tab_explore():
    return html.Div([
        _card([
            _section_title("Track Explorer"),
            html.Div([
                html.Div([
                    html.Label("Genre", style={"fontWeight": "600", "marginBottom": "6px", "display": "block"}),
                    dcc.Dropdown(id="exp-genre",
                                 options=[{"label": "All", "value": "All"}] +
                                         [{"label": g, "value": g} for g in GENRES],
                                 value="All", clearable=False),
                ], style={"flex": "1"}),
                html.Div([
                    html.Label("Artist", style={"fontWeight": "600", "marginBottom": "6px", "display": "block"}),
                    dcc.Dropdown(id="exp-artist",
                                 options=[{"label": "All", "value": "All"}] +
                                         [{"label": a, "value": a} for a in ARTISTS],
                                 value="All", clearable=False),
                ], style={"flex": "1"}),
                html.Div([
                    html.Label("Liked only", style={"fontWeight": "600", "marginBottom": "6px", "display": "block"}),
                    dcc.RadioItems(id="exp-liked",
                                   options=[{"label": "All",       "value": "all"},
                                            {"label": "Liked",     "value": "liked"},
                                            {"label": "Not liked", "value": "not"}],
                                   value="all", inline=True,
                                   inputStyle={"marginRight": "4px"},
                                   labelStyle={"marginRight": "14px"}),
                ], style={"flex": "1"}),
                html.Div([
                    html.Label("Popularity range", style={"fontWeight": "600", "marginBottom": "6px", "display": "block"}),
                    dcc.RangeSlider(id="exp-pop", min=0, max=100, step=5,
                                    value=[0, 100],
                                    marks={i: str(i) for i in range(0, 101, 25)}),
                ], style={"flex": "2", "minWidth": "200px"}),
            ], style={"display": "flex", "gap": "24px", "flexWrap": "wrap",
                      "alignItems": "flex-end", "marginBottom": "16px"}),

            html.Div(id="exp-count", style={"color": MUTED, "fontSize": "13px", "marginBottom": "10px"}),

            dash_table.DataTable(
                id="exp-table",
                columns=[
                    {"name": "Track",        "id": "track_name"},
                    {"name": "Artist",       "id": "artists"},
                    {"name": "Genre",        "id": "track_genre"},
                    {"name": "Popularity",   "id": "popularity"},
                    {"name": "Liked",        "id": "liked"},
                    {"name": "Danceability", "id": "danceability"},
                    {"name": "Energy",       "id": "energy"},
                    {"name": "Valence",      "id": "valence"},
                ],
                page_size=15,
                sort_action="native",
                filter_action="native",
                style_table={"overflowX": "auto"},
                style_header={"backgroundColor": PURPLE, "color": "white",
                              "fontWeight": "700", "border": "none"},
                style_cell={"padding": "8px 12px", "fontFamily": "inherit",
                            "fontSize": "13px", "border": "1px solid #eee"},
                style_data_conditional=[{
                    "if": {"filter_query": "{liked} = 1"},
                    "backgroundColor": "#f0fff8", "color": "#1a6b4a",
                }],
            ),
        ]),
    ])


# ── App ───────────────────────────────────────────────────────────────────────

app = Dash(__name__, suppress_callback_exceptions=True)
app.title = "CIS 2450 — Music Recommendation System"

TABS = [
    ("Overview",   "tab-overview"),
    ("EDA",        "tab-eda"),
    ("Genre Lens", "tab-genre"),
    ("Model",      "tab-model"),
    ("Explore",    "tab-explore"),
]

app.layout = html.Div([
    html.Div([
        html.H1("Music Recommendation System",
                style={"margin": "0", "fontSize": "1.6rem", "fontWeight": "800"}),
        html.Div("CIS 2450 · Spotify + Last.fm · Tuned Random Forest",
                 style={"color": "rgba(255,255,255,.75)", "fontSize": "13px", "marginTop": "4px"}),
    ], style={
        "background": f"linear-gradient(135deg, {PURPLE} 0%, {INDIGO} 100%)",
        "color": "white", "padding": "20px 32px",
        "boxShadow": "0 3px 16px rgba(102,126,234,.35)",
    }),

    html.Div([
        dcc.Tabs(
            id="main-tabs", value="tab-overview",
            children=[
                dcc.Tab(label=label, value=val,
                        style={"fontWeight": "600", "padding": "10px 20px", "color": MUTED},
                        selected_style={"fontWeight": "700", "color": PURPLE,
                                        "borderTop": f"3px solid {PURPLE}", "padding": "10px 20px"})
                for label, val in TABS
            ],
            style={"borderBottom": "2px solid #e8eaf0"},
        ),
    ], style={"background": CARD_BG, "padding": "0 24px"}),

    html.Div(id="tab-content",
             style={"maxWidth": "1280px", "margin": "0 auto", "padding": "28px 24px"}),
], style={"fontFamily": "Inter, Segoe UI, sans-serif", "background": BG, "minHeight": "100vh"})


# ── Callbacks ─────────────────────────────────────────────────────────────────

@app.callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def render_tab(tab):
    if tab == "tab-overview": return tab_overview()
    if tab == "tab-eda":      return tab_eda()
    if tab == "tab-genre":    return tab_genre()
    if tab == "tab-model":    return tab_model()
    if tab == "tab-explore":  return tab_explore()
    return html.Div("Unknown tab")


# Overview ────────────────────────────────────────────────────────────────────

@app.callback(
    Output("ov-pop-hist", "figure"),
    Output("ov-genre-bar", "figure"),
    Output("ov-pie", "figure"),
    Output("ov-scatter", "figure"),
    Input("main-tabs", "value"),
)
def update_overview(tab):
    if tab != "tab-overview":
        return {}, {}, {}, {}

    fig_hist = px.histogram(DF, x="popularity", nbins=40,
                            color_discrete_sequence=[PURPLE],
                            labels={"popularity": "Popularity Score"})
    fig_hist.add_vline(x=50, line_dash="dash", line_color=ROSE,
                       annotation_text="Liked threshold (50)",
                       annotation_position="top right")
    fig_hist.update_layout(_chart_layout(height=280))

    genre_counts = (DF.groupby("track_genre").size()
                      .reset_index(name="count")
                      .sort_values("count", ascending=False).head(20))
    fig_genre = px.bar(genre_counts, x="count", y="track_genre", orientation="h",
                       color="count", color_continuous_scale=[PURPLE, TEAL],
                       labels={"track_genre": "", "count": "Tracks"})
    fig_genre.update_layout(_chart_layout(height=420), coloraxis_showscale=False,
                            yaxis={"categoryorder": "total ascending"})

    liked_counts = DF["liked"].value_counts().reset_index()
    liked_counts.columns = ["liked", "count"]
    liked_counts["label"] = liked_counts["liked"].map({1: "Liked", 0: "Not Liked"})
    fig_pie = px.pie(liked_counts, values="count", names="label",
                     color="label",
                     color_discrete_map={"Liked": TEAL, "Not Liked": ROSE},
                     hole=0.45)
    fig_pie.update_layout(_chart_layout(height=260), showlegend=True)

    sample = DF.sample(min(1500, len(DF)), random_state=7).copy()
    sample["Liked"] = sample["liked"].map({1: "Liked", 0: "Not Liked"})
    fig_scatter = px.scatter(sample, x="danceability", y="energy", color="Liked",
                             color_discrete_map={"Liked": TEAL, "Not Liked": ROSE},
                             opacity=0.55,
                             labels={"danceability": "Danceability", "energy": "Energy"})
    fig_scatter.update_layout(_chart_layout(height=280))

    return fig_hist, fig_genre, fig_pie, fig_scatter


# EDA ─────────────────────────────────────────────────────────────────────────

@app.callback(
    Output("eda-scatter", "figure"),
    Input("eda-x-feat", "value"),
    Input("eda-y-feat", "value"),
    Input("eda-genre-filter", "value"),
)
def update_eda_scatter(xf, yf, genre):
    df = DF if genre == "All" else DF[DF["track_genre"] == genre]
    sample = df.sample(min(2000, len(df)), random_state=1).copy()
    sample["Liked"] = sample["liked"].map({1: "Liked", 0: "Not Liked"})
    fig = px.scatter(sample, x=xf, y=yf, color="Liked",
                     color_discrete_map={"Liked": TEAL, "Not Liked": ROSE},
                     opacity=0.5,
                     labels={xf: xf.capitalize(), yf: yf.capitalize()})
    fig.update_layout(_chart_layout(height=380))
    return fig


@app.callback(Output("eda-box", "figure"), Input("eda-box-feat", "value"))
def update_eda_box(feat):
    df = DF.copy()
    df["Liked"] = df["liked"].map({1: "Liked", 0: "Not Liked"})
    fig = px.violin(df, y=feat, x="Liked", color="Liked", box=True, points=False,
                    color_discrete_map={"Liked": TEAL, "Not Liked": ROSE},
                    labels={feat: feat.capitalize()})
    fig.update_layout(_chart_layout(height=320))
    return fig


@app.callback(Output("eda-log-hist", "figure"), Input("main-tabs", "value"))
def update_log_hist(tab):
    if tab != "tab-eda":
        return {}
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=DF["log_listeners"], name="log_listeners",
                               marker_color=PURPLE, opacity=0.75, nbinsx=40))
    fig.add_trace(go.Histogram(x=DF["log_playcount"], name="log_playcount",
                               marker_color=TEAL, opacity=0.65, nbinsx=40))
    fig.update_layout(_chart_layout(height=320), barmode="overlay",
                      legend=dict(x=0.01, y=0.99),
                      xaxis_title="Log-transformed value", yaxis_title="Count")
    return fig


# Genre ───────────────────────────────────────────────────────────────────────

@app.callback(
    Output("genre-radar", "figure"),
    Output("genre-artists-bar", "figure"),
    Input("genre-select", "value"),
)
def update_genre(genre):
    sub   = DF[DF["track_genre"] == genre]
    means = sub[AUDIO_FEATURES].mean()

    fig_radar = go.Figure(go.Scatterpolar(
        r=means.values.tolist() + [means.values[0]],
        theta=AUDIO_FEATURES + [AUDIO_FEATURES[0]],
        fill="toself", line_color=PURPLE,
        fillcolor="rgba(102,126,234,0.25)", name=genre,
    ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(range=[0, 1], showticklabels=False)),
        showlegend=False, **_chart_layout(height=320),
    )

    artist_counts = (sub.groupby("artists").size()
                       .reset_index(name="tracks")
                       .sort_values("tracks", ascending=True).tail(10))
    fig_bar = px.bar(artist_counts, x="tracks", y="artists", orientation="h",
                     color="tracks", color_continuous_scale=[INDIGO, AMBER],
                     labels={"artists": "", "tracks": "Tracks"})
    fig_bar.update_layout(_chart_layout(height=320), coloraxis_showscale=False)
    return fig_radar, fig_bar


@app.callback(Output("genre-liked-rate", "figure"), Input("main-tabs", "value"))
def update_genre_liked_rate(tab):
    if tab != "tab-genre":
        return {}
    rates = (DF.groupby("track_genre")["liked"]
               .agg(["mean", "count"]).reset_index())
    rates.columns = ["genre", "liked_rate", "count"]
    rates = rates.sort_values("liked_rate", ascending=True)
    rates["liked_pct"] = (rates["liked_rate"] * 100).round(1)

    fig = px.bar(rates, x="liked_pct", y="genre", orientation="h",
                 color="liked_pct", color_continuous_scale=[ROSE, TEAL],
                 labels={"genre": "", "liked_pct": "% Liked"}, text="liked_pct")
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(_chart_layout(height=max(520, len(rates) * 18)),
                      coloraxis_showscale=False,
                      yaxis={"categoryorder": "total ascending"})
    return fig


# Model ───────────────────────────────────────────────────────────────────────

MODEL_COLORS = {
    "Logistic Regression":  "#a29bfe",
    "Random Forest":        TEAL,
    "Gradient Boosting":    AMBER,
    "Tuned Random Forest":  PURPLE,
    "Tuned Grad. Boosting": INDIGO,
}

@app.callback(
    Output("model-roc-bar",  "figure"),
    Output("model-acc-bar",  "figure"),
    Output("model-cm",       "figure"),
    Output("model-feat-imp", "figure"),
    Output("model-cat-bar",  "figure"),
    Input("main-tabs", "value"),
)
def update_model(tab):
    if tab != "tab-model":
        return {}, {}, {}, {}, {}

    # ROC-AUC comparison
    df_m = ALL_METRICS.copy()
    df_m["color"] = df_m["Model"].map(MODEL_COLORS)
    fig_roc = go.Figure(go.Bar(
        x=df_m["Model"], y=df_m["ROC-AUC"],
        marker_color=df_m["color"].tolist(),
        text=df_m["ROC-AUC"].apply(lambda v: f"{v:.3f}"),
        textposition="outside",
    ))
    fig_roc.update_layout(
        _chart_layout(height=300),
        yaxis=dict(range=[0.85, 0.93], showgrid=True, gridcolor="#eef0f5", zeroline=False),
        xaxis=dict(showgrid=False, zeroline=False),
        showlegend=False,
    )

    # Accuracy comparison
    fig_acc = go.Figure(go.Bar(
        x=df_m["Model"], y=df_m["Accuracy"],
        marker_color=df_m["color"].tolist(),
        text=df_m["Accuracy"].apply(lambda v: f"{v:.1%}"),
        textposition="outside",
    ))
    fig_acc.update_layout(
        _chart_layout(height=300),
        yaxis=dict(range=[0.70, 0.90], showgrid=True, gridcolor="#eef0f5", zeroline=False),
        xaxis=dict(showgrid=False, zeroline=False),
        showlegend=False,
    )

    # Confusion matrix — LR baseline
    cm_labels = ["Not Liked", "Liked"]
    fig_cm = go.Figure(go.Heatmap(
        z=CM, x=cm_labels, y=cm_labels,
        colorscale=[[0, "#f0f4ff"], [1, PURPLE]],
        showscale=False,
        text=CM, texttemplate="%{text}",
        textfont={"size": 18, "color": "white"},
    ))
    fig_cm.update_layout(
        _chart_layout(height=320),
        xaxis_title="Predicted", yaxis_title="Actual",
        yaxis=dict(autorange="reversed"),
    )

    # Feature importance — Tuned Random Forest
    fi = FEAT_IMP.reset_index()
    fi.columns = ["feature", "importance"]
    fig_fi = go.Figure(go.Bar(
        x=fi["importance"], y=fi["feature"],
        orientation="h",
        marker_color=PURPLE,
        text=fi["importance"].apply(lambda v: f"{v:.3f}"),
        textposition="outside",
    ))
    fig_fi.update_layout(
        _chart_layout(height=500),
        xaxis_title="Feature Importance Score",
        yaxis_title="",
    )

    # Feature importance by category
    cat_colors = [TEAL, AMBER, PURPLE, INDIGO]
    fig_cat = go.Figure(go.Bar(
        x=FEAT_IMP_CAT["Category"],
        y=FEAT_IMP_CAT["Total Importance"],
        marker_color=cat_colors,
        text=FEAT_IMP_CAT["Total Importance"].apply(lambda v: f"{v:.3f}"),
        textposition="outside",
    ))
    fig_cat.update_layout(
        _chart_layout(height=320),
        yaxis=dict(range=[0, 0.50], showgrid=True, gridcolor="#eef0f5", zeroline=False),
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis_title="Total Importance",
        showlegend=False,
    )

    return fig_roc, fig_acc, fig_cm, fig_fi, fig_cat


# Explorer ────────────────────────────────────────────────────────────────────

@app.callback(
    Output("exp-table", "data"),
    Output("exp-count", "children"),
    Input("exp-genre", "value"),
    Input("exp-artist", "value"),
    Input("exp-liked", "value"),
    Input("exp-pop", "value"),
)
def update_explorer(genre, artist, liked_filter, pop_range):
    df = DF.copy()
    if genre != "All":
        df = df[df["track_genre"] == genre]
    if artist != "All":
        df = df[df["artists"] == artist]
    if liked_filter == "liked":
        df = df[df["liked"] == 1]
    elif liked_filter == "not":
        df = df[df["liked"] == 0]
    df = df[(df["popularity"] >= pop_range[0]) & (df["popularity"] <= pop_range[1])]

    records = df[["track_name", "artists", "track_genre", "popularity",
                  "liked", "danceability", "energy", "valence"]].head(500).to_dict("records")
    return records, f"Showing {len(records)} of {len(df)} matching tracks"


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, port=8050)
