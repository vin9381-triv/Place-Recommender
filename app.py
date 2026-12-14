"""Compatibility entry point for the local demonstration."""

import sys

from place_recommender.cli import main

if __name__ == "__main__":
    sys.argv.insert(1, "serve")
    main()
