"""Run paper Example 4.3 from the repository root: python Ex2/train.py --help."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_gen as problem
from module.interface_training import main

if __name__ == "__main__":
    main(problem, Path(__file__).resolve().parent)
