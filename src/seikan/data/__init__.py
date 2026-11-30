"""The data layer — everything between the caller's files and the in-memory ``MarketData``.

:mod:`seikan.data.strict_csv` reads one file under the strict CSV contract (and refuses, never
repairs); :mod:`seikan.data.market_data` binds a thesis's declared data keys to files, loads each
file once and aligns the targets, the feeds and the benchmark on one bar clock.
"""
