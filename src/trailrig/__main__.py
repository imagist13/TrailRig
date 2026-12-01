"""Allow `python -m trailrig` to invoke the CLI."""

from trailrig.cli import main

raise SystemExit(main())
