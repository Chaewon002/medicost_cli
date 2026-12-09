import os
import sys
import joblib
import pandas as pd

MODEL_PATH = "medical_cost_model.joblib"
USD_TO_KRW = 1400


def load_artifact() -> dict:
    if not os.path.exists(MODEL_PATH):
        print(f"[오류] 모델 파일('{MODEL_PATH}')을 찾을 수 없습니다.")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def prompt_int(prompt: str, min_val: int, max_val: int) -> int:
    while True:
        raw = input(prompt).strip()
        try:
            val = int(raw)
            if min_val <= val <= max_val:
                return val
            print(f"  -> {min_val} 이상 {max_val} 이하의 정수를 입력해 주세요.")
        except ValueError:
            print("  -> 올바른 숫자를 입력해 주세요.")


def prompt_float(prompt: str, min_val: float, max_val: float) -> float:
    while True:
        raw = input(prompt).strip()
        try:
            val = float(raw)
            if min_val <= val <= max_val:
                return val
            print(f"  -> {min_val} ~ {max_val} 범위의 숫자를 입력해 주세요.")
        except ValueError:
            print("  -> 올바른 숫자를 입력해 주세요.")


def prompt_choice(prompt: str, mapping: dict) -> str:
    while True:
        raw = input(prompt).strip().lower()
        if raw in mapping:
            return mapping[raw]
        print(f"  -> 다음 중 하나를 입력해 주세요: {', '.join(mapping.keys())}")


def collect_user_profile() -> dict:
    print("\n--- [사용자 건강·기본 정보 입력] ---")
    age = prompt_int("1. 나이 (18~64세): ", 18, 64)
    sex = prompt_choice("2. 성별 (m: 남성 / f: 여성): ", {"m": "male", "f": "female"})
    bmi_mode = prompt_choice(
        "3. BMI 입력 방식 (1: 키·몸무게로 자동 계산 / 2: BMI 직접 입력): ",
        {"1": "calc", "2": "direct"},
    )
    if bmi_mode == "calc":
        height_cm = prompt_float("   - 신장 (cm, 예: 173): ", 120.0, 230.0)
        weight_kg = prompt_float("   - 체중 (kg, 예: 70): ", 30.0, 200.0)
        bmi = round(weight_kg / ((height_cm / 100.0) ** 2), 2)
        print(f"   -> 계산된 BMI: {bmi:.2f}")
    else:
        bmi = prompt_float("   - BMI 수치 (15.0~55.0): ", 15.0, 55.0)
    children = prompt_int("4. 보험 적용 부양자녀 수 (0~5명): ", 0, 5)
    smoker = prompt_choice("5. 흡연 여부 (y: 흡연 / n: 비흡연): ", {"y": "yes", "n": "no"})
    region = prompt_choice(
        "6. 거주 권역 (1: 북동 / 2: 북서 / 3: 남동 / 4: 남서): ",
        {"1": "northeast", "2": "northwest", "3": "southeast", "4": "southwest"},
    )
    return {
        "age": age, "sex": sex, "bmi": bmi,
        "children": children, "smoker": smoker, "region": region,
    }


def predict_single(model, profile: dict) -> float:
    pred = float(model.predict(pd.DataFrame([profile]))[0])
    return max(pred, 0.0)


def feature_a_predict_cost(model, profile: dict) -> float:
    annual_usd = predict_single(model, profile)
    monthly_usd = annual_usd / 12.0
    print("\n============================================================")
    print("  [기능 A] 개인 맞춤형 예상 의료보험료 예측 결과")
    print("============================================================")
    print(f"예상 연간 의료보험료 : ${annual_usd:,.2f} (약 {annual_usd * USD_TO_KRW:,.0f}원)")
    print(f"예상 월간 부담액     : ${monthly_usd:,.2f} (약 {monthly_usd * USD_TO_KRW:,.0f}원)")
    print("============================================================")
    return annual_usd


def main() -> None:
    artifact = load_artifact()
    model = artifact["model"]
    current_profile = None
    while True:
        print("\n[메뉴 선택]")
        print("  1. 기능 A: 개인 연간·월간 예상 의료보험료 예측")
        print("  2. 사용자 건강 정보 새로 입력하기")
        print("  0. 프로그램 종료")
        choice = input("\n원하는 기능 번호를 입력하세요: ").strip()
        if choice == "0":
            break
        if choice == "2":
            current_profile = collect_user_profile()
        elif choice == "1":
            if current_profile is None:
                current_profile = collect_user_profile()
            feature_a_predict_cost(model, current_profile)


if __name__ == "__main__":
    main()