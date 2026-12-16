import streamlit as st

import views as v

st.set_page_config(page_title=v.JUDUL, page_icon="🛒", layout="wide")
st.markdown(v.CSS, unsafe_allow_html=True)

pg = st.navigation({
    "Pengantar": [st.Page(v.beranda, title="Beranda", icon=":material/home:", default=True),
                st.Page(v.bisnis, title="Business Understanding", icon=":material/lightbulb:"),
                st.Page(v.data_understanding, title="Data Understanding", icon=":material/database:")],
    "Pengolahan & Model": [st.Page(v.preparation, title="Data Preparation", icon=":material/tune:"),
                        st.Page(v.modeling, title="Modeling", icon=":material/hub:"),
                        st.Page(v.evaluasi, title="Evaluation", icon=":material/fact_check:")],
    "Penerapan": [st.Page(v.profiling, title="Profiling Klaster", icon=":material/groups:"),
                st.Page(v.prediksi_satu, title="Prediksi Satu Pelanggan", icon=":material/person_search:"),
                st.Page(v.prediksi_massal, title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
                st.Page(v.kesimpulan, title="Kesimpulan & Saran", icon=":material/check_circle:")],
})

st.sidebar.caption(f"{v.MATKUL}\n\n{v.JUDUL} - Wholesale Customers")
pg.run()
