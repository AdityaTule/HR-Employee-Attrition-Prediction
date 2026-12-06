from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, RocCurveDisplay, roc_auc_score
import joblib
p=Path(__file__).resolve().parent
r=np.random.default_rng(42); n=1200
x=pd.DataFrame({'tenure_years':r.integers(1,16,n),'satisfaction':r.integers(1,6,n),'overtime_hours':r.integers(0,31,n),'monthly_salary':r.integers(20000,100001,n),'training_hours':r.integers(0,61,n)})
z=-0.5-.13*x.tenure_years-.65*(x.satisfaction-3)+.10*(x.overtime_hours-15)-.000015*(x.monthly_salary-60000)-.015*(x.training_hours-30)
x['attrition']=r.binomial(1,1/(1+np.exp(-z)))
x.loc[r.choice(n,30,replace=False),'satisfaction']=np.nan
x.to_csv(p/'employees.csv',index=False)
x=pd.read_csv(p/'employees.csv').drop_duplicates()
y=x.pop('attrition'); a,b,c,d=train_test_split(x,y,test_size=.2,random_state=42,stratify=y)
pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000))
g=GridSearchCV(pipe,{'logisticregression__C':[.01,.1,1,10]},cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring='roc_auc');g.fit(a,c)
m=g.best_estimator_; pred=m.predict(b); prob=m.predict_proba(b)[:,1]
report=classification_report(d,pred,zero_division=0); auc=roc_auc_score(d,prob)
summary=f'Rows: {len(x)}; training: {len(a)}; test: {len(b)}; attrition rate: {y.mean():.1%}\nBest C: {g.best_params_}; CV AUC: {g.best_score_:.3f}; test AUC: {auc:.3f}\n{report}'
(p/'metrics.txt').write_text(summary);print(summary)
for name,display in [('confusion_matrix',ConfusionMatrixDisplay.from_predictions(d,pred,display_labels=['Stay','Leave'])),('roc_curve',RocCurveDisplay.from_predictions(d,prob))]:
 display.figure_.tight_layout();display.figure_.savefig(p/(name+'.png'),dpi=150);plt.close(display.figure_)
joblib.dump(m,p/'model.joblib')
