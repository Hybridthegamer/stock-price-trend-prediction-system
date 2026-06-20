"""
Application entry point -- launches the interactive Plotly Dash dashboard
(Presentation Layer, Section 3.4.4).

Usage
-----
    python app.py

Then open http://localhost:8050 in a web browser.
"""

import logging

from src.dashboard.dashboard import Dashboard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def main() -> None:
    dashboard = Dashboard()
    dashboard.run_server(host="0.0.0.0", port=8050, debug=True)


if __name__ == "__main__":
    main()
