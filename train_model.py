"""
MediCost CLI - 모델 학습 및 평가 스크립트 (train_model.py)
공개 데이터셋(Medical Cost Personal Datasets)을 불러와
전처리, 다중 회귀 알고리즘 비교, 하이퍼파라미터 튜닝을 수행하고
최종 모델과 통계 메타데이터를 joblib 파일로 저장한다.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = (
    "https://raw.githubusercontent.com/stedy/"
    "Machine-Learning-with-R-datasets/master/insurance.csv"
)
LOCAL_CSV = "insurance.csv"
MODEL_PATH = "medical_cost_model.joblib"


def load_dataset() -> pd.DataFrame:
    """로컬 CSV가 있으면 불러오고, 없으면 공개 URL에서 다운로드한다."""
    if os.path.exists(LOCAL_CSV):
        print(f"[INFO] 로컬 데이터셋 로드: {LOCAL_CSV}")
        return pd.read_csv(LOCAL_CSV)

    try:
        print(f"[INFO] 공개 데이터셋 다운로드 중: {DATA_URL}")
        df = pd.read_csv(DATA_URL)
        df.to_csv(LOCAL_CSV, index=False)
        print(f"[INFO] 로컬 사본 저장 완료: {LOCAL_CSV}")
        return df
    except Exception as exc:
        raise RuntimeError(
            "데이터셋을 다운로드하지 못했습니다. 인터넷 연결을 확인하거나 "
            "Kaggle(Medical Cost Personal Datasets)에서 insurance.csv를 내려받아 "
            "현재 폴더에 배치한 뒤 다시 실행해 주세요."
        ) from exc


def get_age_group(age: float) -> str:
    """나이를 연령대 구간 문자열로 변환한다."""
    if age < 30:
        return "18-29"
    if age < 40:
        return "30-39"
    if age < 50:
        return "40-49"
    return "50-64"


def build_stats_metadata(df: pd.DataFrame) -> dict:
    """기능 C(연령대별 수준 진단)를 위한 분포 통계 메타데이터를 생성한다."""
    age_groups = {}
    df_temp = df.copy()
    df_temp["age_group"] = df_temp["age"].apply(get_age_group)

    for group_name, group_df in df_temp.groupby("age_group"):
        charges = np.sort(group_df["charges"].to_numpy(dtype=float))
        age_groups[group_name] = {
            "count": int(len(charges)),
            "mean": float(np.mean(charges)),
            "median": float(np.median(charges)),
            "q25": float(np.percentile(charges, 25)),
            "q75": float(np.percentile(charges, 75)),
            "sorted_charges": charges.tolist(),
        }

    all_charges = np.sort(df["charges"].to_numpy(dtype=float))
    return {
        "overall": {
            "count": int(len(all_charges)),
            "mean": float(np.mean(all_charges)),
            "median": float(np.median(all_charges)),
            "sorted_charges": all_charges.tolist(),
        },
        "age_groups": age_groups,
    }


def main() -> None:
    # 1. 데이터 로드 및 기초 EDA / 정제
    df = load_dataset()
    print(f"\n[1. 데이터 탐색] 원본 크기: {df.shape}")
    print(f"결측치 합계:\n{df.isnull().sum().to_string()}")

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"중복 행 {dup_count}건 제거 완료 -> 정제 후 크기: {df.shape}")

    # 2. 독립변수(X) / 종속변수(y) 분리 및 학습/테스트 분할
    feature_cols = ["age", "sex", "bmi", "children", "smoker", "region"]
    target_col = "charges"

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. 전처리 파이프라인 구성 (표준화 + 원-핫 인코딩)
    num_features = ["age", "bmi", "children"]
    cat_features = ["sex", "smoker", "region"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )

    # 4. 다중 회귀 알고리즘 비교
    candidates = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, random_state=42
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
    }

    print("\n[2. 다중 회귀 알고리즘 성능 비교]")
    print(f"{'모델명':<28} {'CV R2':>10} {'Test R2':>10} {'RMSE':>10} {'MAE':>10}")
    print("-" * 72)

    for name, reg in candidates.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", reg)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        test_r2 = r2_score(y_test, y_pred)
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        test_mae = float(mean_absolute_error(y_test, y_pred))

        print(
            f"{name:<28} {cv_scores.mean():>10.4f} {test_r2:>10.4f} "
            f"{test_rmse:>10.2f} {test_mae:>10.2f}"
        )

    # 5. GradientBoostingRegressor 하이퍼파라미터 튜닝 (GridSearchCV)
    print("\n[3. 하이퍼파라미터 튜닝 중 (GridSearchCV)...]")
    gb_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", GradientBoostingRegressor(random_state=42)),
        ]
    )

    param_grid = {
        "regressor__n_estimators": [50, 100, 150, 200],
        "regressor__learning_rate": [0.03, 0.05, 0.1],
        "regressor__max_depth": [2, 3, 4],
        "regressor__min_samples_leaf": [3, 5, 10],
    }

    grid_search = GridSearchCV(
        estimator=gb_pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    best_pred = best_model.predict(X_test)

    best_r2 = float(r2_score(y_test, best_pred))
    best_rmse = float(np.sqrt(mean_squared_error(y_test, best_pred)))
    best_mae = float(mean_absolute_error(y_test, best_pred))

    print("\n[4. 최종 튜닝 모델 평가 결과]")
    print(f"최적 하이퍼파라미터: {grid_search.best_params_}")
    print(f"5-Fold CV R2 : {grid_search.best_score_:.4f}")
    print(f"Test R2      : {best_r2:.4f} ({best_r2 * 100:.2f}%)")
    print(f"Test RMSE    : ${best_rmse:,.2f}")
    print(f"Test MAE     : ${best_mae:,.2f}")

    if best_r2 >= 0.80:
        print("[PASS] 목표 성능 기준(R2 >= 0.80)을 충족했습니다.")
    else:
        print("[WARN] 목표 성능 기준(R2 >= 0.80)에 미달했습니다.")

    # 6. 모델 및 메타데이터 joblib 저장
    artifact = {
        "model": best_model,
        "best_params": grid_search.best_params_,
        "metrics": {
            "cv_r2": float(grid_search.best_score_),
            "test_r2": best_r2,
            "test_rmse": best_rmse,
            "test_mae": best_mae,
        },
        "stats": build_stats_metadata(df),
    }

    joblib.dump(artifact, MODEL_PATH)
    print(f"\n[5. 저장 완료] 모델 파일이 생성되었습니다: {MODEL_PATH}")
if __name__ == "__main__":
    main()    