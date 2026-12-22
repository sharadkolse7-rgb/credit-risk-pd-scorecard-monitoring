import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from pd_scorecard.pipeline import run_pipeline
if __name__=="__main__":
    import json; print(json.dumps(run_pipeline(),indent=2))
