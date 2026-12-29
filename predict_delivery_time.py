"""Food Delivery Time Prediction - synthetic portfolio project.
Generates disclosed synthetic orders, EDA, feature engineering,
trains Linear Regression vs Random Forest, evaluates MAE/RMSE/R2, charts.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

rng=np.random.default_rng(42); n=3000
distance=np.round(rng.gamma(2.2,1.8,n)+0.5,2)          # km
hour=rng.integers(8,24,n)
weather=rng.choice(["Clear","Rain","Fog"],n,p=[.65,.25,.10])
traffic=rng.choice(["Low","Medium","High"],n,p=[.4,.4,.2])
prep=rng.normal(12,4,n).clip(5,30)                     # restaurant prep min
riders=rng.integers(1,6,n)                             # riders available zone
weekend=rng.integers(0,2,n)
peak=((hour>=12)&(hour<=14))|((hour>=19)&(hour<=22))
# True (invented) relationship + noise - disclosed synthetic
time=(8+3.2*distance+0.7*prep+np.where(traffic=="High",10,np.where(traffic=="Medium",5,0))
 +np.where(weather=="Rain",7,np.where(weather=="Fog",4,0))+np.where(peak,6,0)
 -1.2*riders+2*weekend+rng.normal(0,4,n)).clip(10,90)
df=pd.DataFrame(dict(distance_km=distance,order_hour=hour,weather=weather,traffic=traffic,
 prep_time_min=np.round(prep,1),riders_available=riders,is_weekend=weekend,
 is_peak_hour=peak.astype(int),delivery_time_min=np.round(time,1)))
df.to_csv("data/synthetic_food_delivery.csv",index=False)
print(df.describe(include="all").T)
print("\nAvg time by traffic:\n",df.groupby("traffic").delivery_time_min.mean())
print("\nAvg time by weather:\n",df.groupby("weather").delivery_time_min.mean())
print("\nCorrelation with delivery time:\n",df.corr(numeric_only=True).delivery_time_min.sort_values(ascending=False))

X=df.drop(columns="delivery_time_min"); y=df.delivery_time_min
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
pre=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),["weather","traffic"])],remainder="passthrough")
results={}
for name,model in [("Linear Regression",LinearRegression()),
 ("Random Forest",RandomForestRegressor(n_estimators=300,random_state=42,n_jobs=-1))]:
    pipe=Pipeline([("prep",pre),("model",model)]); pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
    results[name]=(mean_absolute_error(yte,pred),mean_squared_error(yte,pred)**.5,r2_score(yte,pred),pred,pipe)
    print(f"{name}: MAE={results[name][0]:.2f} min RMSE={results[name][1]:.2f} R2={results[name][2]:.3f}")
best=max(results,key=lambda k:results[k][2]); pred=results[best][3]
pd.DataFrame([{"model":k,"MAE_min":round(v[0],2),"RMSE_min":round(v[1],2),"R2":round(v[2],3)} for k,v in results.items()]).to_csv("outputs/model_metrics.csv",index=False)
plt.figure(figsize=(7,5)); plt.scatter(yte,pred,alpha=.35,s=12); plt.plot([yte.min(),yte.max()],[yte.min(),yte.max()],"r--")
plt.xlabel("Actual delivery time (min)"); plt.ylabel("Predicted (min)"); plt.title(f"Actual vs Predicted - {best}"); plt.tight_layout(); plt.savefig("outputs/actual_vs_predicted.png",dpi=150)
df.groupby("traffic").delivery_time_min.mean().reindex(["Low","Medium","High"]).plot(kind="bar",color="#c0392b")
plt.ylabel("Avg delivery time (min)"); plt.title("Traffic drives delivery time"); plt.tight_layout(); plt.savefig("outputs/time_by_traffic.png",dpi=150)
# Feature importance (Random Forest)
rf=results["Random Forest"][4]; names=rf.named_steps["prep"].get_feature_names_out()
imp=pd.Series(rf.named_steps["model"].feature_importances_,index=names).sort_values(ascending=False)
print("\nFeature importance:\n",imp); imp.to_csv("outputs/feature_importance.csv")
imp.head(8).sort_values().plot(kind="barh",color="#2471a3"); plt.title("Top drivers of delivery time"); plt.tight_layout(); plt.savefig("outputs/feature_importance.png",dpi=150)
print("\nExample prediction (5km, rain, high traffic, peak):")
sample=pd.DataFrame([dict(distance_km=5,order_hour=20,weather="Rain",traffic="High",prep_time_min=15,riders_available=2,is_weekend=0,is_peak_hour=1)])
print(round(float(results[best][4].predict(sample)[0]),1),"minutes")
