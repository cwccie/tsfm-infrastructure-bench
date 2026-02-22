"""Mock TSFM model implementations for benchmarking."""

from tsfm_infrastructure_bench.models.base import ForecastOutput, TSFMModel
from tsfm_infrastructure_bench.models.chronos import ChronosBoltMock
from tsfm_infrastructure_bench.models.moirai import MoiraiMock
from tsfm_infrastructure_bench.models.timesfm import TimesFMMock
from tsfm_infrastructure_bench.models.toto import TOTOMock

ALL_MODELS: list[type[TSFMModel]] = [TimesFMMock, ChronosBoltMock, MoiraiMock, TOTOMock]

__all__ = [
    "ALL_MODELS",
    "ChronosBoltMock",
    "ForecastOutput",
    "MoiraiMock",
    "TSFMModel",
    "TimesFMMock",
    "TOTOMock",
]
