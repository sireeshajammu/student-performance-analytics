import dash
from dash import dcc, html, Input, Output
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

app = dash.Dash(__name__, title="Student Performance Analytics")

df = pd.read_csv("data/features.csv")

app.layout = html.Div([
    html.H1("Student Performance Analytics Dashboard", style={"textAlign": "center"}),
    html.Div([
        dcc.Dropdown(
            id="module-filter",
            options=[{"label": m, "value": m} for m in df["code_module"].unique()],
            placeholder="Filter by Module",
            style={"width": "300px"}
        ),
    ], style={"padding": "20px"}),
    html.Div([
        dcc.Graph(id="risk-distribution"),
        dcc.Graph(id="clicks-vs-score"),
    ], style={"display": "flex", "gap": "20px", "padding": "20px"}),
])

@app.callback(
    Output("risk-distribution", "figure"),
    Output("clicks-vs-score", "figure"),
    Input("module-filter", "value")
)
def update_charts(module):
    filtered = df if not module else df[df["code_module"] == module]
    fig1 = px.pie(filtered, names="final_result", title="Student Outcome Distribution",
                  color_discrete_sequence=px.colors.qualitative.Set2)
    fig2 = px.scatter(filtered, x="total_clicks", y="avg_score", color="at_risk",
                      title="VLE Engagement vs Assessment Score",
                      labels={"at_risk": "At Risk", "total_clicks": "Total Clicks", "avg_score": "Avg Score"},
                      color_continuous_scale="RdYlGn_r")
    return fig1, fig2

if __name__ == "__main__":
    app.run_server(debug=True)
