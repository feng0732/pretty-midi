"""Pytest bootstrap for the pretty_midi working tree.

The prepared virtualenv may have ``pretty_midi`` installed as an editable
package pointing at a separate preparation checkout.  When the suite is
launched through the console ``pytest`` entry point (rather than
``python -m pytest``, which puts the current directory on ``sys.path``), make
sure the package living in *this* working tree -- the code under test -- is
imported first.
"""
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) in sys.path:
    # Already present (e.g. ``python -m pytest``); keep it first.
    sys.path.remove(str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT))
