"""Converters from external datasets to samples (one module per source).

Each converter reads the original files (kept in ``data/raw/<source>/``, not in git),
turns every module into a :class:`samplegen.sample.Sample` and writes them to
``samples/<source>/`` with the same JSON + index.csv format as the synthetic samples.
"""
