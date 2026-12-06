# Lets the tests import modules from eval/scripts/ (e.g. "from normalize import normalize").
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
