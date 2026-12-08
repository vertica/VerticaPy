.. _whats_new_v1_2_0:

===============
Version 1.2.0
===============

This release encompasses all the features introduced in ``1.1.0`` (see :ref:`whats_new_v1_1_0`).

Python Support
---------------

VerticaPy now officially supports Python 3.13 and 3.14, in addition to
Python 3.9, 3.10, 3.11 and 3.12.

Official support for Python 3.13 and 3.14 starts with this release. Earlier
VerticaPy releases are not supported on these Python versions.

_________

Compatibility
--------------

- NumPy 2 and pandas 3 are supported.
- ``IPython`` is now declared as a dependency, so it is installed
  automatically with VerticaPy.
- :py:func:`~verticapy.read_pandas` ingests text columns the same way with
  pandas 2 and pandas 3. Quotation marks, leading spaces and
  whitespace-only values are preserved, and carriage returns are
  preserved when ``insert=False``. Empty strings are still ingested as
  ``NULL``.
