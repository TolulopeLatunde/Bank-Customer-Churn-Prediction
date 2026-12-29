"""Decision-focused binary classification benchmark."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "churn"

def synthetic():
    x,y = make_classification(n_samples=1500,n_features=8,n_informative=5,weights=[0.8,0.2],random_state=42)
    frame = pd.DataFrame(x,columns=[f"feature_{i}" for i in range(8)])
    frame[TARGET]=y
    return frame

def evaluate(frame, false_negative_cost=5, false_positive_cost=1):
    if not all(np.isfinite([false_negative_cost,false_positive_cost])) or min(false_negative_cost,false_positive_cost)<=0:
        raise ValueError("Costs must be finite and positive")
    y=frame[TARGET]
    if set(y.unique()) != {0,1}:
        raise ValueError("Target must contain both binary classes")
    x=frame.drop(columns=[TARGET,"id","customer_id"],errors="ignore")
    num=x.select_dtypes(include="number").columns.tolist()
    cat=[c for c in x if c not in num]
    prep=ColumnTransformer([("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),num),("cat",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore")),cat)])
    train,hold,yt,yh=train_test_split(x,y,test_size=.4,stratify=y,random_state=42)
    val,test,yv,ys=train_test_split(hold,yh,test_size=.5,stratify=yh,random_state=42)
    model=make_pipeline(prep,LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42))
    model.fit(train,yt)
    vp=model.predict_proba(val)[:,1]
    def cost(t):
        tn,fp,fn,tp=confusion_matrix(yv,vp>=t,labels=[0,1]).ravel()
        return float(fp*false_positive_cost+fn*false_negative_cost)
    threshold=float(min(np.linspace(0,1,101),key=cost))
    scores=model.predict_proba(test)[:,1]
    pred=scores>=threshold
    tn,fp,fn,tp=map(int,confusion_matrix(ys,pred,labels=[0,1]).ravel())
    return {"threshold":threshold,"test_rows":len(ys),"prevalence":float(ys.mean()),"average_precision":float(average_precision_score(ys,scores)),"roc_auc":float(roc_auc_score(ys,scores)),"precision":float(precision_score(ys,pred,zero_division=0)),"recall":float(recall_score(ys,pred,zero_division=0)),"tn":tn,"fp":fp,"fn":fn,"tp":tp,"scenario_cost":fp*false_positive_cost+fn*false_negative_cost,"all_negative_cost":int(ys.sum())*false_negative_cost,"false_negative_cost":false_negative_cost,"false_positive_cost":false_positive_cost}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",type=Path)
    p.add_argument("--output",type=Path,default=Path("metrics.json"))
    p.add_argument("--fn-cost",type=float,default=5)
    p.add_argument("--fp-cost",type=float,default=1)
    a=p.parse_args()
    result=evaluate(pd.read_csv(a.csv) if a.csv else synthetic(),a.fn_cost,a.fp_cost)
    result["data_mode"]="supplied" if a.csv else "synthetic"
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
