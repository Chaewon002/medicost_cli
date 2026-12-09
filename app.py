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


def feature_b_simulate_savings(model, profile: dict) -> None:
    base_cost = predict_single(model, profile)
    scenarios = []
    if profile["smoker"] == "yes":
        scenarios.append(("금연 성공 시 (smoker -> no)", predict_single(model, dict(profile, smoker="no"))))
    if profile["bmi"] > 24.9:
        scenarios.append(("정상 체중 달성 시 (BMI -> 22.0)", predict_single(model, dict(profile, bmi=22.0))))
    if profile["smoker"] == "yes" and profile["bmi"] > 24.9:
        scenarios.append(("금연 + 정상 체중 동시 달성 시", predict_single(model, dict(profile, smoker="no", bmi=22.0))))

    print("\n============================================================")
    print("  [기능 B] 생활습관 개선 시 의료보험료 절감 시뮬레이션")
    print("============================================================")
    print(f"현재 조건 예상 연간 보험료 : ${base_cost:,.2f} (약 {base_cost * USD_TO_KRW:,.0f}원)")
    print("-" * 60)
    if not scenarios:
        print("현재 비흡연자이며 정상 범위의 BMI를 유지하고 있습니다!")
    else:
        for title, new_cost in scenarios:
            annual_save = base_cost - new_cost
            save_pct = (annual_save / base_cost * 100.0) if base_cost > 0 else 0.0
            print(f"* {title}")
            print(f"  - 개선 후 예상 연간 비용 : ${new_cost:,.2f} (약 {new_cost * USD_TO_KRW:,.0f}원)")
            if annual_save > 0:
                print(f"  - 연간 예상 절감액       : ${annual_save:,.2f} (약 {annual_save * USD_TO_KRW:,.0f}원, -{save_pct:.1f}%)")
                print(f"  - 5년 누적 예상 절감액   : ${annual_save * 5:,.2f} (약 {annual_save * 5 * USD_TO_KRW:,.0f}원)")
    print("============================================================")


def main() -> None:
    artifact = load_artifact()
    model = artifact["model"]
    current_profile = None
    while True:
        print("\n[메뉴 선택]")
        print("  1. 기능 A: 개인 연간·월간 예상 의료보험료 예측")
        print("  2. 기능 B: 생활습관 개선(금연·BMI 관리) 시 절감 시뮬레이션")
        print("  3. 사용자 건강 정보 새로 입력하기")
        print("  0. 프로그램 종료")
        choice = input("\n원하는 기능 번호를 입력하세요: ").strip()
        if choice == "0":
            break
        if choice == "3":
            current_profile = collect_user_profile()
        elif choice in {"1", "2"}:
            if current_profile is None:
                current_profile = collect_user_profile()
            if choice == "1":
                feature_a_predict_cost(model, current_profile)
            elif choice == "2":
                feature_b_simulate_savings(model, current_profile)


if __name__ == "__main__":
    main()