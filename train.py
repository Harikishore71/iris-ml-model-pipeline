import pandas as pd
import os
import joblib
import json
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
def main():
    iris=load_iris()
    x,y=iris.data,iris.target
    X_train,X_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
    model=LogisticRegression(max_iter=200)
    model.fit(X_train,y_train)
    ##save the model
    os.makedirs("artifacts",exist_ok=True)
    model_path=os.path.join("artifacts","model.pkl")
    joblib.dump(model,model_path)
    ##save tiny metrics
    acc=model.score(X_test,y_test)
    metrics={"accuracy":float(acc)}
    with open(os.path.join("artifacts","metrics.json"),"w") as f:
        json.dump(metrics,f)
    print(f"save model to{model_path}")
    print(f"Test accuracy:{acc}")


if __name__=="__main__":
    main()