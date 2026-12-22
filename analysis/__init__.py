"""CPU-only analysis layer of the MeshFlow Diagnostics repository.

Nothing in this package touches a GPU, a checkpoint or the MeshFlow code base.
It contains

* closed-form results (DERIVED): :mod:`analysis.contraction`,
  :mod:`analysis.fourier`, :mod:`analysis.time_sampling`;
* loaders for the archived checkpoint measurements (MEASURED) stored verbatim
  in ``results/raw``: :mod:`analysis.results`;
* generators for the tidy tables (``results/tables``) and the figures
  (``figures``): :mod:`analysis.make_tables`, :mod:`analysis.make_figures`.

Only the standard library, numpy and matplotlib are required.
"""

__all__ = ["contraction", "fourier", "time_sampling", "results"]
