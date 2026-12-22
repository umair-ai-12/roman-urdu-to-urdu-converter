
import re
import html
import streamlit as st
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Roman Urdu to Urdu Converter",
    page_icon="🌙",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f8f6ef, #edf4ed);
}
.main .block-container {
    max-width: 1200px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.hero {
    background: linear-gradient(120deg, #003d32, #00634c);
    padding: 35px 25px;
    border-radius: 20px;
    text-align: center;
    color: white;
    border-bottom: 4px solid #d9ae45;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 8px;
}
.hero p {
    color: #f3e5b5;
    font-size: 17px;
}
.project-card {
    background: white;
    border: 1px solid #c9d4cc;
    border-radius: 15px;
    padding: 22px;
    box-shadow: 0 5px 15px rgba(0,0,0,.07);
    margin-bottom: 25px;
}
.section-title {
    background: linear-gradient(90deg, #004b3b, #08765a);
    color: white;
    padding: 13px 20px;
    border-radius: 12px 12px 0 0;
    font-size: 22px;
    font-weight: bold;
}
.info-label {
    color: #087052;
    font-weight: bold;
    font-size: 14px;
}
.info-value {
    color: #172c27;
    font-weight: 600;
    font-size: 16px;
    margin-bottom: 14px;
}
.urdu-box {
    background: #e0f1e8;
    border: 1px solid #a5cfb8;
    border-radius: 12px;
    padding: 20px;
    min-height: 150px;
    color: #004b3b;
    font-size: 25px;
    direction: rtl;
    text-align: right;
    overflow-wrap: anywhere;
}
.stTextArea textarea {
    border-radius: 12px !important;
    border: 1px solid #c5d0ca !important;
}
.stButton > button {
    background: linear-gradient(90deg, #08734e, #00513d);
    color: white;
    border-radius: 12px;
    border: none;
    padding: 12px;
    font-weight: bold;
}
.stButton > button:hover {
    background: #003d32;
    color: #f5d77e;
    border: 1px solid #d9ae45;
}
.footer {
    background: #003d32;
    color: white;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
    margin-top: 30px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- PROJECT HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>Roman Urdu to Urdu Converter</h1>
    <p>Convert Roman Urdu Text into Beautiful Urdu Script</p>
    <span style="background:#d9ae45;color:#003d32;
    padding:7px 20px;border-radius:25px;font-weight:bold;">
    AI PROJECT — NLP
    </span>
    <h2 style="color:#f3d77b;margin-top:15px;">اردو</h2>
    <p>Islamia University of Bahawalpur</p>
</div>
""", unsafe_allow_html=True)

# ---------------- PROJECT INFORMATION ----------------
st.markdown(
    '<div class="section-title">🎓 Project Information</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="project-card">
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:15px;">

<div>
<div class="info-label">👤 Student Name</div>
<div class="info-value">Muhammad Umair</div>
</div>

<div>
<div class="info-label"># Registration Number</div>
<div class="info-value">F24BARIN1M01151</div>
</div>

<div>
<div class="info-label">🏛️ Department</div>
<div class="info-value">Artificial Intelligence</div>
</div>

<div>
<div class="info-label">👨‍🏫 Submitted To</div>
<div class="info-value">Mr. Muhammad Mohsin Abbas</div>
</div>

</div>
<hr>
<div class="info-label">📚 Subject</div>
<div class="info-value">Natural Language Processing (NLP)</div>
</div>
""", unsafe_allow_html=True)

# ---------------- MODEL ----------------
MODEL_ID = "narjisb99/qwen3-0.6b-roman-urdu-to-urdu"

@st.cache_resource(show_spinner=False)
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    # Streamlit Cloud CPU configuration
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True
    )

    model.eval()

    return tokenizer, model

# ---------------- TECHNICAL DICTIONARY ----------------
TECHNICAL_DICTIONARY = {
    "artificial intelligence": "آرٹیفیشل انٹیلیجنس",
    "machine learning": "مشین لرننگ",
    "deep learning": "ڈیپ لرننگ",
    "computer science": "کمپیوٹر سائنس",
    "natural language processing": "نیچرل لینگویج پروسیسنگ",
    "python programming": "پائتھن پروگرامنگ",
    "programming": "پروگرامنگ",
    "university": "یونیورسٹی",
    "presentation": "پریزنٹیشن",
    "project": "پروجیکٹ",
    "complete": "مکمل",
    "karni": "کرنی",
    "important": "اہم",
    "teacher": "ٹیچر",
    "student": "اسٹوڈنٹ",
    "exam": "امتحان",
    "technology": "ٹیکنالوجی",
    "field": "فیلڈ",
    "interest": "انٹرسٹ",
    "python": "پائتھن",
    "nlp": "این ایل پی",
    "ai": "اے آئی"
}

# ---------------- CONVERSION FUNCTION ----------------
def roman_to_urdu(text, tokenizer, model):

    messages = [
        {
            "role": "system",
            "content": (
                "Convert the Roman Urdu text into Urdu script. "
                "Return only the Urdu text, with no explanation."
            )
        },
        {
            "role": "user",
            "content": text
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False
    )

    # Keep inputs on CPU
    inputs = {
        key: value.to("cpu")
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            use_cache=True
        )

    result = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    )

    return result.strip()


def hybrid_roman_to_urdu(text, tokenizer, model):

    temp_text = text

    for term in sorted(TECHNICAL_DICTIONARY, key=len, reverse=True):

        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"

        temp_text = re.sub(
            pattern,
            TECHNICAL_DICTIONARY[term],
            temp_text,
            flags=re.IGNORECASE
        )

    result = roman_to_urdu(temp_text, tokenizer, model)

    corrections = {
        "محمد عمر": "محمد عمیر",
        "کمپٹر": "کمپیوٹر",
        "پارہنا": "پڑھنا",
        "پڑہنا": "پڑھنا",
        "یوونیورسٹی": "یونیورسٹی",
        "پروسیگنگ": "پروسیسنگ",
        "پائٹھن": "پائتھن",
        "آئی کا": "اے آئی کا",
        "مری اپریکیٹ": "میرا پروجیکٹ",
        "پریزنٹیشن کمپلیکٹ کارنی": "پریزنٹیشن مکمل کرنی"
    }

    for wrong, correct in corrections.items():
        result = result.replace(wrong, correct)

    return re.sub(r"\s+", " ", result).strip()


# ---------------- SESSION STATE ----------------
if "urdu_output" not in st.session_state:
    st.session_state.urdu_output = ""

if "roman_input" not in st.session_state:
    st.session_state.roman_input = ""


def clear_fields():
    st.session_state.roman_input = ""
    st.session_state.urdu_output = ""


# ---------------- CONVERTER UI ----------------
st.markdown(
    '<div class="section-title">✨ Roman Urdu Converter</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2, gap="large")

with col1:

    st.subheader("✍️ Enter Roman Urdu Text")

    user_input = st.text_area(
        "Roman Urdu Input",
        key="roman_input",
        placeholder="Example: Mera naam Muhammad Umair hai.",
        height=180,
        label_visibility="collapsed"
    )

with col2:

    st.subheader("🌟 Converted Urdu Text")

    safe_output = html.escape(
        st.session_state.urdu_output
    )

    st.markdown(
        f'<div class="urdu-box">'
        f'{safe_output if safe_output else "یہاں اردو متن ظاہر ہوگا۔"}'
        f'</div>',
        unsafe_allow_html=True
    )

st.write("")

btn1, btn2, btn3 = st.columns([2, 1, 2])

with btn1:

    convert_clicked = st.button(
        "🔄 Convert to Urdu",
        use_container_width=True,
        type="primary"
    )

with btn2:

    st.button(
        "🗑️ Clear",
        use_container_width=True,
        on_click=clear_fields
    )

with btn3:

    st.download_button(
        "⬇️ Download Result",
        data=st.session_state.urdu_output,
        file_name="Roman_Urdu_Converted.txt",
        mime="text/plain",
        use_container_width=True,
        disabled=not bool(st.session_state.urdu_output)
    )

# ---------------- CONVERSION ACTION ----------------
if convert_clicked:

    if not user_input.strip():

        st.warning("Please enter Roman Urdu text first.")

    else:

        try:

            with st.spinner(
                "Loading AI model and converting text..."
            ):

                tokenizer, model = load_model()

                output = hybrid_roman_to_urdu(
                    user_input,
                    tokenizer,
                    model
                )

                st.session_state.urdu_output = output

            st.success("Conversion completed successfully!")

            st.rerun()

        except Exception as e:

            st.error(
                f"An error occurred: {type(e).__name__}: {e}"
            )

# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    ❤️ Developed by Muhammad Umair<br>
    BS Artificial Intelligence — IUB<br><br>
    <i>Innovation Today, Intelligence Tomorrow</i>
</div>
""", unsafe_allow_html=True)
