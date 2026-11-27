"""Run a saved-model demo or predict from a JSON file of feature values."""
import argparse,json
from pathlib import Path
import pandas as pd
import joblib
ROOT=Path(__file__).resolve().parent

def load(target):
    spec=json.loads((ROOT/'models'/f'{target}.json').read_text())
    model=joblib.load(ROOT/'models'/f'{target}.joblib')
    return spec,model

def predict(target,values=None):
    spec,model=load(target)
    if values is None: values=spec['example']
    missing=set(spec['features'])-set(values)
    if missing: raise ValueError(f'Missing features: {sorted(missing)}')
    frame=pd.DataFrame([{k:values[k] for k in spec['features']}]).fillna(float('nan'))
    score=float(model.predict_proba(frame)[0,1])
    return {'target':target,'score':score,'threshold':spec['threshold'],'prediction':int(score>=spec['threshold'])}

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--target'); parser.add_argument('--input',help='JSON feature file'); args=parser.parse_args()
    if args.input and not args.target: parser.error('--input requires --target')
    targets=[args.target] if args.target else [p.stem for p in sorted((ROOT/'models').glob('*.json'))]
    print('Research prototype. Default inputs are illustrative training-set medians/modes, not a real patient.')
    for target in targets: print(json.dumps(predict(target,json.loads(Path(args.input).read_text()) if args.input else None)))
