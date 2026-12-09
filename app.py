"""
MediCost CLI - 개인 건강·생활습관 기반 의료보험료 예측 및 컨설팅 SW (app.py)
joblib으로 저장된 회귀 모델을 불러와 3가지 세부 기능을 제공한다.
  - 기능 A: 개인 연간·월간 예상 의료보험료 예측
  - 기능 B: 생활습관 개선(금연·BMI 관리) 시 보험료 절감 시뮬레이션
  - 기능 C: 동일 연령대 대비 보험료 수준 진단 및 리스크 리포트
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "medical_cost_model.joblib"
USD_TO_KRW = 1400  # 참고용 환율(원/달러)


def load_artifact() -> dict:
    """저장된 joblib 모델 아티팩트를 불러온다."""
    if not os.path.exists(MODEL_PATH):
        print(f"[오류] 모델 파일('{MODEL_PATH}')을 찾을 수 없습니다.")
        print("먼저 'python train_model.py'를 실행하여 모델을 학습·저장해 주세요.")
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
    """사용자로부터 예측에 필요한 6개 변수를 대화형으로 입력받는다."""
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
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region,
    }


def predict_single(model, profile: dict) -> float:
    """단일 사용자 프로필에 대해 연간 예상 의료보험료(USD)를 예측한다."""
    df_input = pd.DataFrame([profile])
    pred = float(model.predict(df_input)[0])
    return max(pred, 0.0)


def get_age_group(age: int) -> str:
    if age < 30:
        return "18-29"
    if age < 40:
        return "30-39"
    if age < 50:
        return "40-49"
    return "50-64"


# ============================================================
# 기능 A: 개인 연간·월간 예상 의료보험료 예측
# ============================================================
def feature_a_predict_cost(model, profile: dict) -> float:
    annual_usd = predict_single(model, profile)
    monthly_usd = annual_usd / 12.0
    annual_krw = annual_usd * USD_TO_KRW
    monthly_krw = monthly_usd * USD_TO_KRW

    print("\n============================================================")
    print("  [기능 A] 개인 맞춤형 예상 의료보험료 예측 결과")
    print("============================================================")
    print(
        f"입력 정보 : 나이 {profile['age']}세 | 성별 {profile['sex']} | "
        f"BMI {profile['bmi']:.2f} | 자녀 {profile['children']}명 | "
        f"흡연 {profile['smoker']} | 권역 {profile['region']}"
    )
    print("-" * 60)
    print(f"예상 연간 의료보험료 : ${annual_usd:,.2f} (약 {annual_krw:,.0f}원)")
    print(f"예상 월간 부담액     : ${monthly_usd:,.2f} (약 {monthly_krw:,.0f}원)")
    print(f"(* 참고 환율 1 USD = {USD_TO_KRW:,}원 적용)")
    print("============================================================")
    return annual_usd


# ============================================================
# 기능 B: 생활습관 개선(금연·BMI 관리) 시 보험료 절감 시뮬레이션
# ============================================================
def feature_b_simulate_savings(model, profile: dict) -> None:
    base_cost = predict_single(model, profile)
    scenarios = []

    if profile["smoker"] == "yes":
        quit_profile = dict(profile, smoker="no")
        quit_cost = predict_single(model, quit_profile)
        scenarios.append(("금연 성공 시 (smoker -> no)", quit_cost))

    if profile["bmi"] > 24.9:
        normal_bmi_profile = dict(profile, bmi=22.0)
        bmi_cost = predict_single(model, normal_bmi_profile)
        scenarios.append(("정상 체중 달성 시 (BMI -> 22.0)", bmi_cost))

    if profile["smoker"] == "yes" and profile["bmi"] > 24.9:
        both_profile = dict(profile, smoker="no", bmi=22.0)
        both_cost = predict_single(model, both_profile)
        scenarios.append(("금연 + 정상 체중 동시 달성 시", both_cost))

    print("\n============================================================")
    print("  [기능 B] 생활습관 개선 시 의료보험료 절감 시뮬레이션")
    print("============================================================")
    print(
        f"현재 조건 예상 연간 보험료 : ${base_cost:,.2f} "
        f"(약 {base_cost * USD_TO_KRW:,.0f}원)"
    )
    print("-" * 60)

    if not scenarios:
        print("현재 비흡연자이며 정상 범위의 BMI를 유지하고 있습니다!")
        print("추가 감축이 필요한 주요 고위험 생활습관 요인이 발견되지 않았습니다.")
    else:
        for title, new_cost in scenarios:
            annual_save = base_cost - new_cost
            five_year_save = annual_save * 5
            save_pct = (annual_save / base_cost * 100.0) if base_cost > 0 else 0.0
            print(f"* {title}")
            print(
                f"  - 개선 후 예상 연간 비용 : ${new_cost:,.2f} "
                f"(약 {new_cost * USD_TO_KRW:,.0f}원)"
            )
            if annual_save > 0:
                print(
                    f"  - 연간 예상 절감액       : ${annual_save:,.2f} "
                    f"(약 {annual_save * USD_TO_KRW:,.0f}원, -{save_pct:.1f}%)"
                )
                print(
                    f"  - 5년 누적 예상 절감액   : ${five_year_save:,.2f} "
                    f"(약 {five_year_save * USD_TO_KRW:,.0f}원)"
                )
            else:
                print("  - 비용 변화가 미미하거나 소폭 변동이 예측됩니다.")
            print("-" * 60)
    print("============================================================")


# ============================================================
# 기능 C: 동일 연령대 대비 보험료 수준 진단 및 리스크 리포트
# ============================================================
def feature_c_diagnose_level(model, stats: dict, profile: dict) -> None:
    pred_cost = predict_single(model, profile)
    group_key = get_age_group(profile["age"])
    group_stats = stats["age_groups"][group_key]
    overall_stats = stats["overall"]

    group_arr = np.array(group_stats["sorted_charges"], dtype=float)
    overall_arr = np.array(overall_stats["sorted_charges"], dtype=float)

    # 낮을수록 비용이 저렴한 백분위 (0% = 최저비용, 100% = 최고비용)
    group_pct = float(np.sum(group_arr <= pred_cost) / len(group_arr) * 100.0)
    overall_pct = float(np.sum(overall_arr <= pred_cost) / len(overall_arr) * 100.0)
    diff_from_mean = pred_cost - group_stats["mean"]

    if group_pct < 35:
        grade = "우수 (저비용 안정군)"
    elif group_pct < 65:
        grade = "보통 (평균 수준)"
    elif group_pct < 85:
        grade = "주의 (평균 상회)"
    else:
        grade = "고위험 (상위 고비용군)"

    recommendations = []
    if profile["smoker"] == "yes":
        recommendations.append("흡연은 의료보험료를 가장 크게 상승시키는 핵심 요인입니다. 금연 클리닉 연계를 권장합니다.")
    if profile["bmi"] >= 30.0:
        recommendations.append("BMI가 비만(30 이상) 구간에 해당합니다. 특히 흡연과 결합 시 의료비가 급증하므로 체중 관리가 시급합니다.")
    elif profile["bmi"] >= 25.0:
        recommendations.append("BMI가 과체중(25~29.9) 구간입니다. 규칙적인 유산소 운동으로 정상 체중(18.5~24.9) 복귀를 권장합니다.")
    if not recommendations:
        recommendations.append("현재 주요 건강 지표가 양호합니다. 정기 건강검진으로 현 상태를 유지하세요.")

    print("\n============================================================")
    print("  [기능 C] 동일 연령대 대비 보험료 수준 진단 리포트")
    print("============================================================")
    print(f"비교 대상 연령대     : {group_key}세 (표본 {group_stats['count']}명)")
    print(f"본인 예측 연간 비용  : ${pred_cost:,.2f}")
    print(f"동년배 평균 / 중앙값 : ${group_stats['mean']:,.2f} / ${group_stats['median']:,.2f}")
    print(f"동년배 평균 대비 차이: {diff_from_mean:+,.2f} USD")
    print(f"동년배 내 비용 위치  : 하위 {group_pct:.1f}% (비용 높은 순 상위 {100 - group_pct:.1f}%)")
    print(f"전체 표본 내 위치    : 하위 {overall_pct:.1f}% (비용 높은 순 상위 {100 - overall_pct:.1f}%)")
    print(f"종합 비용 리스크 등급: {grade}")
    print("-" * 60)
    print("[맞춤형 건강관리 권고안]")
    for idx, rec in enumerate(recommendations, start=1):
        print(f"  {idx}. {rec}")
    print("============================================================")


def main() -> None:
    artifact = load_artifact()
    model = artifact["model"]
    metrics = artifact["metrics"]
    stats = artifact["stats"]

    print("============================================================")
    print("  MediCost CLI - 개인 맞춤형 의료보험료 예측 및 컨설팅 SW")
    print(
        f"  (로드된 모델 성능: Test R2 = {metrics['test_r2']:.4f} / "
        f"RMSE = ${metrics['test_rmse']:,.2f})"
    )
    print("============================================================")

    current_profile = None

    while True:
        print("\n[메뉴 선택]")
        print("  1. 기능 A: 개인 연간·월간 예상 의료보험료 예측")
        print("  2. 기능 B: 생활습관 개선(금연·BMI 관리) 시 절감 시뮬레이션")
        print("  3. 기능 C: 동일 연령대 대비 보험료 수준 진단 리포트")
        print("  4. 사용자 건강 정보 새로 입력하기")
        print("  0. 프로그램 종료")

        choice = input("\n원하는 기능 번호를 입력하세요: ").strip()

        if choice == "0":
            print("MediCost CLI를 종료합니다.")
            break
        if choice == "4":
            current_profile = collect_user_profile()
            print("[INFO] 사용자 정보가 업데이트되었습니다.")
            continue

        if choice in {"1", "2", "3"}:
            if current_profile is None:
                current_profile = collect_user_profile()
            if choice == "1":
                feature_a_predict_cost(model, current_profile)
            elif choice == "2":
                feature_b_simulate_savings(model, current_profile)
            elif choice == "3":
                feature_c_diagnose_level(model, stats, current_profile)
        else:
            print("[안내] 0~4 사이의 번호를 입력해 주세요.")


if __name__ == "__main__":
    main()