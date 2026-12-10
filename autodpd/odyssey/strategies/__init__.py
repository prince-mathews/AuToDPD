"""Configuration-search strategies for `autodpd.odyssey.search.Search`."""

from autodpd.odyssey.strategies.base import Plan, SearchContext, Selection, Strategy
from autodpd.odyssey.strategies.beam_search import BeamSearch, BeamSearchSettings
from autodpd.odyssey.strategies.genetic import Genetic, GeneticSettings

__all__ = ["BeamSearch", "BeamSearchSettings", "Genetic", "GeneticSettings", "Plan", "SearchContext", "Selection",
           "Strategy", "strategy_from"]


def strategy_from(strategy):
    """A `Strategy` from whatever describes it: a settings object (`BeamSearchSettings`,
    `GeneticSettings`), or a ready `Strategy`, which is returned as it is. There is no default: the
    search algorithm is always chosen explicitly."""
    if strategy is None:
        raise TypeError("no search strategy given: pass strategy=BeamSearchSettings(...) for beam search or "
                        "strategy=GeneticSettings(...) for the genetic algorithm (or a ready Strategy)")
    if isinstance(strategy, Strategy):  # checked first: BeamSearch and Genetic are also their settings classes
        return strategy
    if isinstance(strategy, BeamSearchSettings):
        return BeamSearch(**vars(strategy))
    if isinstance(strategy, GeneticSettings):
        return Genetic(**vars(strategy))
    raise TypeError(f"cannot make a strategy from {type(strategy).__name__}; pass BeamSearchSettings, "
                    f"GeneticSettings or a Strategy")

