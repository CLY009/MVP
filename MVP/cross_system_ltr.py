from xgboost import XGBRegressor


def predict(train, test, seed):
    columns = list(train.drop(columns=["Option", "Label"]))
    if len(columns) != 60 or not set(columns) <= set(test):
        raise ValueError("Expected 60 features")
    model = XGBRegressor(
        n_jobs=1,
        n_estimators=80,
        max_depth=3,
        learning_rate=0.1,
        random_state=seed,
        tree_method="hist",
        enable_categorical=True,
        max_cat_to_onehot=1,
    )
    model.fit(train[columns], train.Label)
    return model.predict(test[columns]).astype(float)
