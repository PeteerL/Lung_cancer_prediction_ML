import streamlit as st
import pandas as pd
import pickle
import numpy as np

# configurare pagina
st.set_page_config(page_title="Predicție Cancer Pulmonar", layout="wide")

# incarcam modelul
try:
    model = pickle.load(open('lung_cancer_model.sav', 'rb'))
except FileNotFoundError:
    st.error("❌ Eroare: Nu găsesc 'lung_cancer_model.sav'. Rulează întâi train.py!")
    st.stop()


# functie ajutatoare pentru a afisa text
def da_nu(val):
    return "Da" if val == 1 else "Nu"


def normal_anormal(val):
    return "Anormală (Risc)" if val == 1 else "Normală (OK)"


def main():
    st.title("🫁 Analiză Completă Risc Cancer Pulmonar")
    st.markdown("---")

    # Folosim un formular pentru predictie
    with st.form("formular_medical"):

        # sec 1: Profil & Mediu
        st.subheader("1️⃣ Profil și Mediu")
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.slider("Vârstă", 18, 100, 50)
            gender = st.selectbox("Gen", [0, 1], format_func=lambda x: "Masculin" if x == 1 else "Feminin")
            education_years = st.slider("Ani de educație", 0, 25, 12)

        with c2:
            income_level = st.slider("Nivel Venit (1-10)", 1, 10, 5)
            healthcare_access = st.slider("Acces la sănătate (1-10)", 1, 10, 5)
            occupational_exposure = st.selectbox("Expunere toxică la muncă?", [0, 1], format_func=da_nu)

        with c3:
            air_pollution_index = st.slider("Index Poluare Aer (0-100)", 0, 100, 50)
            radon_exposure = st.selectbox("Expunere la Radon?", [0, 1], format_func=da_nu)

        st.markdown("---")

        # sec 2: Stil de viata (vicii)
        st.subheader("2️⃣ Stil de Viață")
        c4, c5, c6 = st.columns(3)

        with c4:
            smoker = st.selectbox("Fumător Activ?", [0, 1], format_func=da_nu)
            smoking_years = st.number_input("De câți ani fumați?", 0, 80, 0)
            cigarettes_per_day = st.number_input("Țigări pe zi?", 0, 100, 0)
            # Calcul automat Pack Years
            pack_years = (cigarettes_per_day / 20) * smoking_years

        with c5:
            passive_smoking = st.selectbox("Fumat Pasiv?", [0, 1], format_func=da_nu)
            alcohol_units = st.slider("Unități alcool / săpt.", 0, 50, 2)
            diet_quality = st.slider("Calitate Dietă (1-10)", 1, 10, 5)

        with c6:
            exercise_hours = st.slider("Ore sport / săpt.", 0, 20, 2)
            bmi = st.number_input("BMI (Indice Masă Corporală)", 10.0, 50.0, 25.0)

        st.markdown("---")

        # sec 3: istoric medical & simptome
        st.subheader("3️⃣ Istoric Medical & Simptome")
        c7, c8, c9 = st.columns(3)

        with c7:
            family_history = st.selectbox("Cancer în familie?", [0, 1], format_func=da_nu)
            previous_tb = st.selectbox("Istoric Tuberculoză?", [0, 1], format_func=da_nu)
            asthma = st.selectbox("Astm?", [0, 1], format_func=da_nu)
            copd = st.selectbox("BPOC (Boală pulmonară)?", [0, 1], format_func=da_nu)

        with c8:
            cough = st.selectbox("Tuse Cronică?", [0, 1], format_func=da_nu)
            chest_pain = st.selectbox("Dureri în piept?", [0, 1], format_func=da_nu)

        with c9:
            breath = st.selectbox("Respirație scurtă?", [0, 1], format_func=da_nu)
            fatigue = st.selectbox("Oboseală cronică?", [0, 1], format_func=da_nu)

        st.markdown("---")

        # sec 4: Analize clinice
        st.subheader("4️⃣ Analize și Teste Clinice")
        st.info("⚠️ Aceste valori influențează cel mai mult rezultatul. Dacă nu le cunoașteți, lăsați valorile medii.")

        c10, c11, c12 = st.columns(3)

        with c10:
            oxygen_sat = st.slider("Saturație Oxigen (%)", 70, 100, 98, help="Sub 95% este îngrijorător")
            fev1 = st.slider("Capacitate Pulmonară (FEV1 x10)", 10, 60, 35, help="Ex: 30 înseamnă 3.0 Litri")

        with c11:
            crp = st.slider("Nivel Proteina C Reactivă (Inflamație)", 0, 100, 2,
                            help="Valori mari (>10) indică inflamație")

        with c12:
            xray = st.selectbox("Rezultat Radiografie (X-Ray)", [0, 1], format_func=normal_anormal)

        # buton final
        st.write("")
        submit_button = st.form_submit_button("🔍 CALCULEAZĂ RISCUL ACUM")

    if submit_button:
        # colectam datele exact in ordinea din CSV
        input_data = {
            'age': age,
            'gender': gender,
            'education_years': education_years,
            'income_level': income_level,
            'smoker': smoker,
            'smoking_years': smoking_years,
            'cigarettes_per_day': cigarettes_per_day,
            'pack_years': pack_years,
            'passive_smoking': passive_smoking,
            'air_pollution_index': air_pollution_index,
            'occupational_exposure': occupational_exposure,
            'radon_exposure': radon_exposure,
            'family_history_cancer': family_history,
            'copd': copd,
            'asthma': asthma,
            'previous_tb': previous_tb,
            'chronic_cough': cough,
            'chest_pain': chest_pain,
            'shortness_of_breath': breath,
            'fatigue': fatigue,
            'bmi': bmi,
            'oxygen_saturation': oxygen_sat,
            'fev1_x10': fev1,
            'crp_level': crp,
            'xray_abnormal': xray,
            'exercise_hours_per_week': exercise_hours,
            'diet_quality': diet_quality,
            'alcohol_units_per_week': alcohol_units,
            'healthcare_access': healthcare_access
        }

        # cream DataFrame
        df_input = pd.DataFrame([input_data])

        # predictie
        prediction = model.predict(df_input)
        probability = model.predict_proba(df_input)

        st.markdown("### Rezultatul Analizei:")

        if prediction[0] == 1:
            st.error(f"🔴 RISC RIDICAT DE CANCER PULMONAR")
            st.write(f"Probabilitate estimată: **{probability[0][1] * 100:.1f}%**")
            st.warning("Recomandare: Consultați urgent un medic pneumolog pentru investigații detaliate.")
        else:
            st.success(f"🟢 RISC SCĂZUT")
            st.write(f"Probabilitate estimată: **{probability[0][0] * 100:.1f}%** (Siguranță)")
            st.info("Recomandare: Mențineți un stil de viață sănătos și monitorizați anual starea de sănătate.")


if __name__ == '__main__':
    main()