"""Post-loss reconstruction; not original project code. See README."""
import argparse, json, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, LeaveOneGroupOut, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, brier_score_loss
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

URL = 'https://raw.githubusercontent.com/soujanyaporia/MUStARD/master/data/sarcasm_data.json'

def load(path):
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = []
    for key, x in raw.items():
        h = x['context']
        if not isinstance(h, list): raise ValueError(f'Invalid context: {key}')
        y = x['sarcasm']
        if y not in (True, False, 0, 1): raise ValueError(f'Invalid label: {key}')
        rows.append(dict(id=key, target=x['utterance'], history=' [SEP] '.join(h),
                         turns=len(h), speaker=x['speaker'], show=x['show'], label=int(y)))
    df = pd.DataFrame(rows)
    df['joint'] = np.where(df.turns > 0, df.history + ' [SEP] ' + df.target, df.target)
    return df

def folds(df, protocol, seed):
    y = df.label.to_numpy()
    if protocol == 'random':
        return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(df,y))
    if protocol == 'speaker':
        return list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df,y,df.speaker))
    return list(LeaveOneGroupOut().split(df,y,df.show))

def validate(df, splits, protocol):
    ids=[]
    for tr, te in splits:
        assert not set(tr)&set(te)
        if protocol != 'random':
            group='speaker' if protocol=='speaker' else 'show'
            assert not set(df.iloc[tr][group]) & set(df.iloc[te][group])
        if df.iloc[tr].label.nunique()!=2: raise ValueError('Training fold lacks a class')
        ids.extend(te)
    assert sorted(ids)==list(range(len(df)))

def metrics(y,p):
    pred=(p>=.5).astype(int)
    return dict(accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,average='macro',labels=[0,1],zero_division=0)),weighted_f1=float(f1_score(y,pred,average='weighted',zero_division=0)),brier=float(brier_score_loss(y,p)))

def embed(texts, model_name, max_length=128):
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok=AutoTokenizer.from_pretrained(model_name)
    model=AutoModel.from_pretrained(model_name).eval()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    vectors=[]
    with torch.inference_mode():
        for i in range(0,len(texts),32):
            batch=tok(list(texts[i:i+32]),padding=True,truncation=True,max_length=max_length,return_tensors='pt').to(device)
            hidden=model(**batch).last_hidden_state
            mask=batch.attention_mask.unsqueeze(-1)
            z=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
            vectors.append(z.cpu().numpy())
    return np.concatenate(vectors)

def features(df,args):
    if args.model=='tfidf': return df[args.input].to_numpy()
    names={'bert':'bert-base-uncased','roberta':'roberta-base','minilm':'sentence-transformers/all-MiniLM-L6-v2'}
    model_name=names[args.model]
    if args.model!='minilm' or not args.release_features:
        return embed(df[args.input].tolist(),model_name)
    # These are explicitly reconstruction choices, not verified original features.
    a=embed(df.target.tolist(),model_name)
    b=embed(df.joint.tolist(),model_name)
    extra=np.column_stack([df.turns,df.target.str.split().str.len(),df.history.str.split().str.len()])
    if args.irony_csv:
        scores=pd.read_csv(args.irony_csv).set_index('id')['irony_score']
        values=scores.reindex(df.id).to_numpy(dtype=float)
        if not np.isfinite(values).all(): raise ValueError('Missing or nonfinite irony scores')
        extra=np.column_stack([extra,values])
    return np.column_stack([a,b,extra])

def estimator(args):
    if args.model=='tfidf':
        return make_pipeline(TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=10000),LogisticRegression(C=1.,max_iter=2000))
    if args.head=='svm':
        return make_pipeline(StandardScaler(),SVC(C=1.,kernel='rbf',probability=True,random_state=args.seed))
    return make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=2000))

def inner_splits(df,args):
    y=df.label.to_numpy()
    if args.protocol=='random': return list(StratifiedKFold(3,shuffle=True,random_state=args.seed).split(df,y))
    group=df.speaker if args.protocol=='speaker' else df.show
    return list(StratifiedGroupKFold(min(3,group.nunique()),shuffle=True,random_state=args.seed).split(df,y,group))

def fit_model(X, y, df, args):
    est=estimator(args)
    if args.nested:
        key=est.steps[-1][0]+'__C'
        est=GridSearchCV(est,{key:[.1,1.,10.]},cv=inner_splits(df,args),scoring='f1_macro',error_score='raise')
    return est.fit(X,y)

def scale(p,t): return expit(logit(np.clip(p,1e-7,1-1e-7))/t)

def temperature(p,y):
    def loss(log_t):
        q=np.clip(scale(p,np.exp(log_t)),1e-7,1-1e-7)
        return -np.mean(y*np.log(q)+(1-y)*np.log(1-q))
    return float(np.exp(minimize_scalar(loss,bounds=(-4,4),method='bounded').x))

def run(df,args):
    X=features(df,args); y=df.label.to_numpy(); splits=folds(df,args.protocol,args.seed); validate(df,splits,args.protocol)
    p=np.full(len(df),np.nan); cal=p.copy(); fold_ids=np.full(len(df),-1); fold_results=[]
    for k,(tr,te) in enumerate(splits):
        train=df.iloc[tr].reset_index(drop=True)
        model=fit_model(X[tr],y[tr],train,args)
        p[te]=model.predict_proba(X[te])[:,1]; fold_ids[te]=k
        row={'fold':k,'n_train':len(tr),'n_test':len(te),'train':metrics(y[tr],model.predict_proba(X[tr])[:,1]),'heldout':metrics(y[te],p[te])}
        if args.calibrate:
            # Calibration is fitted on inner OOF probabilities, never outer test labels.
            ip=np.full(len(tr),np.nan)
            for a,b in inner_splits(train,args):
                if len(np.unique(y[tr[a]]))<2: raise ValueError('Inner fold lacks a class')
                im=estimator(args).fit(X[tr[a]],y[tr[a]])
                ip[b]=im.predict_proba(X[tr[b]])[:,1]
            assert np.isfinite(ip).all()
            t=temperature(ip,y[tr]); cal[te]=scale(p[te],t); row['temperature']=t
        fold_results.append(row)
    assert np.isfinite(p).all()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    pred=df[['id','label','speaker','show']].copy(); pred['fold']=fold_ids; pred['probability']=p; pred['prediction']=(p>=.5).astype(int)
    if args.calibrate: pred['calibrated_probability']=cal
    pred.to_csv(out/'predictions.csv',index=False)
    result={'status':'new reconstruction run','config':vars(args),'pooled':metrics(y,p),'folds':fold_results}
    for name in ('train','heldout'):
        result[name+'_mean_sd']={m:{'mean':float(np.mean([r[name][m] for r in fold_results])),'sd':float(np.std([r[name][m] for r in fold_results],ddof=1))} for m in fold_results[0][name]}
    if args.calibrate: result['calibrated_pooled']=metrics(y,cal)
    sweep=[]
    for name,prob in [('raw',p)]+([('calibrated',cal)] if args.calibrate else []):
        conf=np.maximum(prob,1-prob)
        for threshold in [.5,.55,.6,.65,.7,.75,.8,.85,.9]:
            keep=conf>=threshold; n=int(keep.sum()); acc=float(np.mean((prob[keep]>=.5)==y[keep])) if n else None
            sweep.append({'probability':name,'threshold':threshold,'accepted':n,'coverage':n/len(y),'retained_accuracy':acc,'retained_error':None if acc is None else 1-acc})
    pd.DataFrame(sweep).to_csv(out/'selective.csv',index=False)
    (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result['pooled'],indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/sarcasm_data.json'); p.add_argument('--download',action='store_true')
    p.add_argument('--model',choices=['tfidf','bert','roberta','minilm'],default='tfidf')
    p.add_argument('--input',choices=['target','joint'],default='joint'); p.add_argument('--protocol',choices=['random','speaker','show'],default='random')
    p.add_argument('--head',choices=['logistic','svm'],default='logistic'); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--release-features',action='store_true'); p.add_argument('--irony-csv'); p.add_argument('--nested',action='store_true'); p.add_argument('--calibrate',action='store_true'); p.add_argument('--out',default='runs/example')
    args=p.parse_args()
    if args.nested and args.calibrate: p.error('Run nested selection and calibration separately in this reconstruction.')
    if args.model=='tfidf' and args.head!='logistic': p.error('TF-IDF uses logistic regression.')
    if args.release_features and args.model!='minilm': p.error('Release features require MiniLM.')
    if args.irony_csv and not args.release_features: p.error('Irony CSV requires release features.')
    if args.download:
        Path(args.data).parent.mkdir(parents=True,exist_ok=True); urllib.request.urlretrieve(URL,args.data)
    run(load(args.data),args)

if __name__=='__main__': main()
