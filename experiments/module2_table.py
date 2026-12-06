"""Backward-compatible entry point for the corrected population experiment.

The former implementation was supplied the true edge-value regime and used
an unrestricted query-only eight-state relaxation.  Both choices are
incompatible with the revised claims.  The actual implementation now lives
in :mod:`module2_end_to_end`.
"""
from module2_end_to_end import main


if __name__ == "__main__":
    main()
