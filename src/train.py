import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from data_processing import load_data
from data_processing import clean_data

from feature_engineering import create_preprocessor

df = load_data("../data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df = clean_data(df)
df.drop("customerID", axis=1, inplace=True)

#Convert Target
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

#Split Features & target
X = df.drop("Churn", axis=1)

y = df["Churn"]

#Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
  
)  
    
#Create Preprocessor
preprocessor = create_preprocessor(X)

#Create Model Pipeline
model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            LogisticRegression()
        )
    ]
)

#Train Model
model.fit(
    X_train,
    y_train
)

print("Model trained successfully")

#Save Model
joblib.dump(
    model,
    "../models/churn_model.pkl"
)

print("Model saved successfully")
