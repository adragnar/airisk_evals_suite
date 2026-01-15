#!/usr/bin/env python
"""Convenience script to run evaluations from the project root.

This script simply forwards to the main run_evaluation.py in src/scripts.
"""

import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

# Import and run the main script
from src.scripts.run_evaluation import main

if __name__ == "__main__":
    main()