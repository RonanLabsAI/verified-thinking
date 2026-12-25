"""Allow running `python3 -m verified_thinking`."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
