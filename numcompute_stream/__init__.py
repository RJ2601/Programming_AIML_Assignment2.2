"""NumCompute-Stream: a streaming, decision-tree-based learning framework.

Extends the NumCompute package (Assignment 2.1) so that every component can
learn from data that arrives in chunks:

- ``tree``          DecisionTreeClassifier with buffered retraining (``partial_fit``)
- ``preprocessing`` scalers, imputer and one-hot encoder with ``partial_fit``
- ``stats``         chunk-based mean, variance, quantiles and histograms
- ``metrics``       streaming metrics with ``update`` / ``reset`` / ``result``
- ``pipeline``      Pipeline whose ``partial_fit`` chains every step
- ``stream``        StreamTrainer: test-then-train loop with per-chunk logs
- ``visualise``     matplotlib plots for metrics over time and predictions
- ``io``            CSV loading and chunk iteration

Shared input validation is reused from ``numcompute.utils``.
"""

__version__ = "0.1.0"
