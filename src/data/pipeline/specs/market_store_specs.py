"""
Central market data store — plugin spec (``src/data/market_store``).

A job of its own instead of a step in the P15 daily bundle: the evening pipelines need the prices right after the US
close, while P15 runs at 13:00 UTC on the next day with one 600 s limit for all of its downloads.

Register it only on the writer machine (the Pi), after ``cli.py init``: the command refuses to run elsewhere and would
send a failure message every evening.
"""

from __future__ import annotations

from typing import List

from src.data.pipeline.base_plugin import PluginSpec

SPECS: List[PluginSpec] = [
    PluginSpec(
        name="Market Data Store Daily",
        category="market_store",
        # After the US close (21:00 UTC in winter, 20:00 in summer) plus the 15 minutes the free Alpaca plan holds back.
        cron="15 22 * * 1-5",
        script_path="src/data/market_store/cli.py",
        script_args=["run"],
        timeout_seconds=3600,
        description="Raw daily bars and events of all US listings from Alpaca, checked against Yahoo (writer machine only)",
        extra_task_params={"notification_rules": {"conditions": [{"on": "failure", "channel": "telegram"}]}},
    ),
]
