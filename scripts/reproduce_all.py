#!/usr/bin/env python3
"""Single deterministic entry point.

Execution halts at the external-validation gate when it fails, as required by
the preregistration.  Later-stage analysis is therefore intentionally absent
until this gate passes without relaxing its threshold.
"""

from verify_external import main


if __name__ == "__main__":
    raise SystemExit(main())
