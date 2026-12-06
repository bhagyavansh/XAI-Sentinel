import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config.settings import COMPONENTS

CYAN = "#22D3EE"
TEAL = "#2DD4BF"
MUTED = "#94A3B8"
CARD = "#101A2C"
STATUS = {"TRUST": "#22C55E", "VERIFY": "#F59E0B", "UNRELIABLE": "#EF4444", "INCOMPLETE": MUTED}


def style(figure, height=320):
    figure.update_layout(template="plotly_dark", paper_bgcolor=CARD, plot_bgcolor=CARD,
                         font_color="#F1F5F9", height=height, margin=dict(l=24, r=24, t=28, b=24))
    return figure


def gauge(score, thresholds):
    verify, trust = thresholds
    figure = go.Figure(go.Indicator(mode="gauge+number", value=score, number={"suffix": " / 100", "valueformat": ".1f"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": CYAN, "thickness": .22},
               "steps": [{"range": [0, verify], "color": "#572734"}, {"range": [verify, trust], "color": "#604322"},
                         {"range": [trust, 100], "color": "#174839"}]}))
    return style(figure, 255)


def radar(metrics):
    labels = list(COMPONENTS)
    values = [metrics[label]["score"] for label in labels]
    figure = go.Figure(go.Scatterpolar(r=values + values[:1], theta=labels + labels[:1], mode="markers+lines",
                                     line={"color": CYAN}, connectgaps=False))
    figure.update_layout(polar={"radialaxis": {"range": [0, 1]}, "bgcolor": CARD},
                         margin={"l": 65, "r": 65})
    figure = style(figure, 335)
    figure.update_layout(margin={"l": 70, "r": 70})
    return figure


def signed(features, values, axis_title):
    row = pd.DataFrame({"Feature": features, "Attribution": values})
    row = row.loc[row["Attribution"].abs().nlargest(12).index].sort_values("Attribution")
    figure = go.Figure(go.Bar(x=row["Attribution"], y=row["Feature"], orientation="h",
                             marker_color=np.where(row["Attribution"] >= 0, TEAL, "#FB7185")))
    figure.update_xaxes(title=axis_title)
    return style(figure, 365)


def waterfall(explanation):
    ranked = sorted(zip(explanation.features, explanation.attribution), key=lambda pair: -abs(pair[1]))
    visible = ranked[:8]
    if len(ranked) > 8:
        visible.append(("Other features (sum)", sum(v for _, v in ranked[8:])))
    labels, values = map(list, zip(*visible))
    figure = go.Figure(go.Waterfall(
        x=["Expected value", *labels, "Model output"], y=[explanation.baseline, *values, 0],
        measure=["absolute", *(["relative"] * len(labels)), "total"],
        increasing={"marker": {"color": TEAL}}, decreasing={"marker": {"color": "#FB7185"}},
        totals={"marker": {"color": CYAN}}))
    figure.update_yaxes(title="Target-class probability")
    return style(figure, 400)


def category_chart(records):
    counts = pd.Series([row["category"] for row in records]).value_counts()
    frame = pd.DataFrame({"Category": list(STATUS), "Count": [counts.get(status, 0) for status in STATUS]})
    figure = px.bar(frame, x="Category", y="Count", color="Category", color_discrete_map=STATUS)
    figure.update_layout(showlegend=False)
    figure.update_yaxes(tickformat="d", dtick=max(1, int(max(counts) / 5)))
    return style(figure, 255)
