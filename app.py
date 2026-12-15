import streamlit as st
import pandas as pd
import numpy as np
import pickle

# 저장된 모델, 스케일러, 피처 리스트 불러오기
@st.cache_resource
def load_resources():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('features.pkl', 'rb') as f:
        features = pickle.load(f)
    return model, scaler, features

try:
    model, scaler, features = load_resources()
except Exception as e:
    st.error("모델 파일을 찾을 수 없습니다. 먼저 Colab에서 모델 저장 코드를 실행해주세요.")
    st.stop()

st.title("📞 고객 이탈 예측 서비스 (Telco Customer Churn)")
st.write("고객의 정보를 입력하여 이탈 여부를 예측해보세요.")

# 사용자 입력 폼 구성
st.sidebar.header("고객 정보 입력")

gender = st.sidebar.selectbox("성별 (gender)", ["Male", "Female"])
SeniorCitizen = st.sidebar.selectbox("고령자 여부 (SeniorCitizen)", [0, 1])
Partner = st.sidebar.selectbox("배우자 여부 (Partner)", ["Yes", "No"])
Dependents = st.sidebar.selectbox("부양가족 여부 (Dependents)", ["Yes", "No"])
tenure = st.sidebar.slider("가입 기간 (tenure - 개월)", 0, 72, 12)
PhoneService = st.sidebar.selectbox("전화 서비스 이용 여부 (PhoneService)", ["Yes", "No"])
MultipleLines = st.sidebar.selectbox("다중 회선 여부 (MultipleLines)", ["Yes", "No", "No phone service"])
InternetService = st.sidebar.selectbox("인터넷 서비스 종류 (InternetService)", ["DSL", "Fiber optic", "No"])
OnlineSecurity = st.sidebar.selectbox("온라인 보안 서비스 (OnlineSecurity)", ["Yes", "No", "No internet service"])
OnlineBackup = st.sidebar.selectbox("온라인 백업 서비스 (OnlineBackup)", ["Yes", "No", "No internet service"])
DeviceProtection = st.sidebar.selectbox("기기 보호 서비스 (DeviceProtection)", ["Yes", "No", "No internet service"])
TechSupport = st.sidebar.selectbox("기술 지원 서비스 (TechSupport)", ["Yes", "No", "No internet service"])
StreamingTV = st.sidebar.selectbox("스트리밍 TV (StreamingTV)", ["Yes", "No", "No internet service"])
StreamingMovies = st.sidebar.selectbox("스트리밍 영화 (StreamingMovies)", ["Yes", "No", "No internet service"])
Contract = st.sidebar.selectbox("약정 기간 (Contract)", ["Month-to-month", "One year", "Two year"])
PaperlessBilling = st.sidebar.selectbox("종이 없는 청구서 (PaperlessBilling)", ["Yes", "No"])
PaymentMethod = st.sidebar.selectbox("결제 수단 (PaymentMethod)", [
    "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
])
MonthlyCharges = st.sidebar.number_input("월 납부 요금 (MonthlyCharges)", 0.0, 150.0, 50.0)
TotalCharges = st.sidebar.number_input("총 납부 요금 (TotalCharges)", 0.0, 10000.0, 600.0)

# 입력을 데이터프레임으로 변환
input_data = pd.DataFrame([{
    'gender': gender, 'SeniorCitizen': SeniorCitizen, 'Partner': Partner, 'Dependents': Dependents,
    'tenure': tenure, 'PhoneService': PhoneService, 'MultipleLines': MultipleLines,
    'InternetService': InternetService, 'OnlineSecurity': OnlineSecurity, 'OnlineBackup': OnlineBackup,
    'DeviceProtection': DeviceProtection, 'TechSupport': TechSupport, 'StreamingTV': StreamingTV,
    'StreamingMovies': StreamingMovies, 'Contract': Contract, 'PaperlessBilling': PaperlessBilling,
    'PaymentMethod': PaymentMethod, 'MonthlyCharges': MonthlyCharges, 'TotalCharges': TotalCharges
}])

# 원-핫 인코딩 적용
input_encoded = pd.get_dummies(input_data)

# 학습 시 사용한 모든 피처 원-핫 인코딩 구조 맞추기
for col in features:
    if col not in input_encoded.columns:
        input_encoded[col] = 0

# 컬럼 순서 일치시키기
input_encoded = input_encoded[features]

# 수치형 변수 표준화
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
input_encoded[num_cols] = scaler.transform(input_encoded[num_cols])

# 예측 진행
if st.button("이탈 여부 예측하기"):
    prediction = model.predict(input_encoded)[0]
    probability = model.predict_proba(input_encoded)[0][1]
    
    st.subheader("예측 결과")
    if prediction == 1:
        st.error(f"🚨 이 고객은 이탈할 확률이 높습니다! (확률: {probability*100:.2f}%)")
    else:
        st.success(f"✅ 이 고객은 유지될 가능성이 높습니다. (유지 확률: {(1-probability)*100:.2f}%)")

