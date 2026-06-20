"""
Presentation Layer -- Section 3.4.4 (Interactive Dashboard) and the
Input/Output design of Section 3.5.

The :class:`Dashboard` implements an interactive Plotly Dash web application that
satisfies the Use Cases of Section 3.3.3:

    * Enter stock ticker and date range
    * View historical price chart
    * View technical indicators
    * View price prediction (actual vs predicted + future forecast)
    * View model performance metrics (MAE, RMSE, MAPE)
    * Download prediction results (CSV)
"""

from __future__ import annotations

import logging

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dash_table, dcc, html
from dash.dependencies import Input, Output, State

import config
from src.pipeline import run_pipeline

logger = logging.getLogger(__name__)


class Dashboard:
    """Plotly Dash front-end for the Stock Price Trend Prediction System."""

    def __init__(self) -> None:
        self.app = Dash(__name__, title="Stock Price Trend Prediction System")
        self.create_layout()
        self.register_callbacks()

    # ------------------------------------------------------------------ #
    def create_layout(self) -> None:
        """Build the dashboard layout (input controls + output panels)."""
        self.app.layout = html.Div(
            style={"fontFamily": "Segoe UI, Arial, sans-serif",
                   "maxWidth": "1200px", "margin": "0 auto", "padding": "20px"},
            children=[
                html.H1("Stock Price Trend Prediction System",
                        style={"textAlign": "center", "color": "#1a237e"}),
                html.P("LSTM-based stock price trend forecasting with technical "
                       "indicators.", style={"textAlign": "center",
                                             "color": "#555"}),

                # --- Input controls (Section 3.5.1) ----------------------- #
                html.Div(
                    style={"display": "flex", "flexWrap": "wrap", "gap": "15px",
                           "justifyContent": "center", "alignItems": "flex-end",
                           "padding": "20px", "backgroundColor": "#f5f5f5",
                           "borderRadius": "8px"},
                    children=[
                        html.Div([
                            html.Label("Stock Ticker"),
                            dcc.Input(id="ticker-input", type="text",
                                      value=config.DEFAULT_TICKER,
                                      style={"width": "120px"}),
                        ]),
                        html.Div([
                            html.Label("Start Date"),
                            dcc.Input(id="start-date", type="text",
                                      value=config.DEFAULT_START_DATE,
                                      placeholder="YYYY-MM-DD"),
                        ]),
                        html.Div([
                            html.Label("End Date"),
                            dcc.Input(id="end-date", type="text",
                                      value=config.DEFAULT_END_DATE,
                                      placeholder="YYYY-MM-DD"),
                        ]),
                        html.Div([
                            html.Label("Forecast Horizon (days)"),
                            dcc.Input(id="horizon", type="number",
                                      value=config.FORECAST_HORIZON, min=1,
                                      max=120, style={"width": "90px"}),
                        ]),
                        html.Button("Run Prediction", id="run-button", n_clicks=0,
                                    style={"backgroundColor": "#1a237e",
                                           "color": "white", "border": "none",
                                           "padding": "10px 20px",
                                           "borderRadius": "5px",
                                           "cursor": "pointer"}),
                    ],
                ),

                dcc.Loading(
                    id="loading",
                    type="circle",
                    children=html.Div(id="status-message",
                                      style={"textAlign": "center",
                                             "margin": "15px", "color": "#1a237e"}),
                ),

                # --- Output panels (Section 3.5.2) ------------------------ #
                html.Div(id="metrics-panel", style={"margin": "20px 0"}),
                dcc.Graph(id="prediction-chart"),
                dcc.Graph(id="forecast-chart"),
                html.H3("Technical Indicators (most recent sessions)"),
                html.Div(id="indicators-table"),
                html.Div(
                    style={"textAlign": "center", "margin": "20px"},
                    children=[
                        html.Button("Download Prediction Results (CSV)",
                                    id="download-button", n_clicks=0,
                                    style={"padding": "10px 20px"}),
                        dcc.Download(id="download-csv"),
                    ],
                ),
                # Holds the CSV path produced by the latest run.
                dcc.Store(id="results-store"),
            ],
        )

    # ------------------------------------------------------------------ #
    def register_callbacks(self) -> None:
        """Wire up the Dash callbacks (interactivity)."""

        @self.app.callback(
            [Output("status-message", "children"),
             Output("metrics-panel", "children"),
             Output("prediction-chart", "figure"),
             Output("forecast-chart", "figure"),
             Output("indicators-table", "children"),
             Output("results-store", "data")],
            [Input("run-button", "n_clicks")],
            [State("ticker-input", "value"),
             State("start-date", "value"),
             State("end-date", "value"),
             State("horizon", "value")],
            prevent_initial_call=True,
        )
        def _run(n_clicks, ticker, start, end, horizon):
            try:
                result = run_pipeline(
                    ticker=ticker, start_date=start, end_date=end,
                    forecast_horizon=int(horizon or config.FORECAST_HORIZON),
                )
            except Exception as exc:  # surface errors to the user gracefully
                logger.exception("Pipeline failed")
                empty = go.Figure()
                return (f"Error: {exc}", None, empty, empty, None, None)

            metrics = result["metrics"]
            status = (f"Prediction complete for {result['ticker']} "
                      f"(indicator backend: {result['backend']}).")

            metrics_panel = self._build_metrics_panel(metrics)
            pred_fig = self._build_prediction_chart(result)
            forecast_fig = self._build_forecast_chart(result)
            table = self._build_indicators_table(result["indicators_tail"])

            return (status, metrics_panel, pred_fig, forecast_fig, table,
                    result["predictions_csv"])

        @self.app.callback(
            Output("download-csv", "data"),
            [Input("download-button", "n_clicks")],
            [State("results-store", "data")],
            prevent_initial_call=True,
        )
        def _download(n_clicks, csv_path):
            if not csv_path:
                return None
            df = pd.read_csv(csv_path)
            return dcc.send_data_frame(df.to_csv, index=False,
                                       filename=csv_path.split("/")[-1])

    # ------------------------------------------------------------------ #
    # Rendering helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_metrics_panel(metrics: dict) -> html.Div:
        cards = []
        labels = {
            "MAE": "Mean Absolute Error",
            "RMSE": "Root Mean Square Error",
            "MAPE": "Mean Abs. % Error",
            "Directional_Accuracy": "Directional Accuracy (%)",
        }
        for key, label in labels.items():
            cards.append(html.Div(
                style={"flex": "1", "minWidth": "180px", "padding": "15px",
                       "margin": "5px", "backgroundColor": "#e8eaf6",
                       "borderRadius": "8px", "textAlign": "center"},
                children=[html.H4(label, style={"margin": "0 0 8px",
                                                "fontSize": "14px"}),
                          html.H2(f"{metrics.get(key, 'n/a')}",
                                  style={"margin": 0, "color": "#1a237e"})],
            ))
        ok = metrics.get("meets_accuracy_requirement")
        badge = html.Div(
            f"RMSE is {metrics.get('RMSE_pct_of_mean')}% of mean price -- "
            f"accuracy requirement (<5%) "
            f"{'MET' if ok else 'NOT met'}.",
            style={"textAlign": "center", "marginTop": "10px",
                   "color": "green" if ok else "#b71c1c"},
        )
        return html.Div([
            html.Div(cards, style={"display": "flex", "flexWrap": "wrap"}),
            badge,
        ])

    @staticmethod
    def _build_prediction_chart(result: dict) -> go.Figure:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=result["test_dates"], y=result["y_actual"],
            mode="lines", name="Actual Close", line=dict(color="#1565c0")))
        fig.add_trace(go.Scatter(
            x=result["test_dates"], y=result["y_pred"],
            mode="lines", name="Predicted Close",
            line=dict(color="#ef6c00", dash="dot")))
        fig.update_layout(
            title=f"{result['ticker']}: Actual vs Predicted Close (Test Set)",
            xaxis_title="Date", yaxis_title="Price", template="plotly_white",
            hovermode="x unified")
        return fig

    @staticmethod
    def _build_forecast_chart(result: dict) -> go.Figure:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=result["future_dates"], y=result["future_pred"],
            mode="lines+markers", name="Forecast",
            line=dict(color="#2e7d32")))
        fig.update_layout(
            title=f"{result['ticker']}: {len(result['future_dates'])}-Day "
                  f"Future Forecast",
            xaxis_title="Date", yaxis_title="Predicted Price",
            template="plotly_white", hovermode="x unified")
        return fig

    @staticmethod
    def _build_indicators_table(tail_df: pd.DataFrame):
        df = tail_df.copy().round(3).reset_index()
        df = df.rename(columns={"index": "Date"})
        df["Date"] = df["Date"].astype(str)
        return dash_table.DataTable(
            data=df.to_dict("records"),
            columns=[{"name": c, "id": c} for c in df.columns],
            style_table={"overflowX": "auto"},
            style_cell={"textAlign": "center", "padding": "6px",
                        "fontSize": "12px"},
            style_header={"backgroundColor": "#1a237e", "color": "white",
                          "fontWeight": "bold"},
        )

    # ------------------------------------------------------------------ #
    def run_server(self, host: str = "0.0.0.0", port: int = 8050,
                   debug: bool = False) -> None:
        """Launch the Dash development server."""
        logger.info("Starting dashboard on http://%s:%d", host, port)
        # Dash >= 2.16 renamed run_server() to run(); support both.
        runner = getattr(self.app, "run", None) or self.app.run_server
        runner(host=host, port=port, debug=debug)


__all__ = ["Dashboard"]
