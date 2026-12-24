
import re
import html
import streamlit as st
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Roman Urdu to Urdu Converter",
    page_icon="🌙",
    layout="wide"
)


# ---------------- MODEL CONFIG ----------------

BASE_MODEL = "narjisb99/qwen3-0.6b-roman-urdu-to-urdu"
ADAPTER_PATH = "trained_model"


@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        extra_special_tokens={}
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_PATH
    )

    model.eval()

    return tokenizer, model


# ---------------- TECHNICAL CORRECTIONS ----------------

def correct_technical_terms(original, result):

    terms = {
        "natural language processing": [
            "نیشنل لینگ ورک",
            "نیچرل لینگویج پروسیسنگ"
        ],
        "artificial intelligence": [
            "افٹرینٹیل انیویٹ",
            "افٹرینٹیل انگلیسی",
            "آرٹیفیشل انٹیلیجنس"
        ],
        "machine learning": [
            "مشین لرننگ"
        ],
        "deep learning": [
            "ڈیپ لرننگ"
        ],
        "computer science": [
            "کمپیوٹر سائنس"
        ],
        "nlp": [
            "این ایل پی"
        ],
        "python": [
            "پائتھن"
        ],
        "programming": [
            "پروگرامنگ"
        ],
        "project": [
            "پروجیکٹ"
        ],
        "university": [
            "یونیورسٹی"
        ],
        "technology": [
            "ٹیکنالوجی"
        ]
    }

    for english, urdu_variants in terms.items():

        if re.search(
            r"(?<!\w)" + re.escape(english) + r"(?!\w)",
            original,
            flags=re.IGNORECASE
        ):

            for wrong in urdu_variants[:-1]:
                result = result.replace(wrong, urdu_variants[-1])

    corrections = {
        "پروجکٹ": "پروجیکٹ",
        "کر رہا ہو": "کر رہا ہوں",
        "کر رہا ہں": "کر رہا ہوں",
        "کمپٹر": "کمپیوٹر",
        "پارہنا": "پڑھنا",
        "پڑہنا": "پڑھنا",
        "یوونیورسٹی": "یونیورسٹی",
        "پروسیگنگ": "پروسیسنگ",
        "محمد عمر": "محمد عمیر"
    }

    for wrong, right in corrections.items():
        result = result.replace(wrong, right)

    return re.sub(r"\s+", " ", result).strip()


# ---------------- CONVERSION FUNCTION ----------------

def roman_to_urdu(text, tokenizer, model):

    prompt = f"Roman Urdu: {text}\nUrdu:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]

    result = tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()

    return correct_technical_terms(text, result)


# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>

/* MAIN BACKGROUND */

.stApp {
    background: linear-gradient(135deg, #f8f6ef, #edf4ed);
}

.main .block-container {
    max-width: 1200px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}


/* PROJECT HEADER */

.hero {
    background: linear-gradient(120deg, #002f26, #00634c);
    padding: 42px 25px;
    border-radius: 22px;
    text-align: center;
    color: #ffffff;
    border-bottom: 5px solid #d9ae45;
    margin-bottom: 28px;
    box-shadow: 0 7px 20px rgba(0, 61, 50, 0.18);
}

.hero h1 {
    color: #ffffff !important;
    font-size: 42px;
    font-weight: 900;
    letter-spacing: 0.5px;
}

.hero p {
    color: #f3e5b5 !important;
    font-size: 18px;
    font-weight: 500;
}

.hero h2 {
    color: #f3d77b !important;
    font-size: 30px;
    margin-top: 18px;
}


/* SECTION TITLE */

.section-title {
    background: linear-gradient(90deg, #004b3b, #08765a);
    color: #ffffff !important;
    padding: 14px 20px;
    border-radius: 12px;
    font-size: 22px;
    font-weight: bold;
    margin-bottom: 18px;
}


/* PROJECT INFORMATION */

.project-card {
    background: #ffffff;
    border: 1px solid #c9d4cc;
    border-left: 5px solid #087052;
    border-radius: 16px;
    padding: 26px;
    margin-bottom: 28px;
    box-shadow: 0 5px 15px rgba(0, 61, 50, 0.09);
}

.info-label {
    color: #00634c !important;
    font-weight: 800;
    font-size: 16px;
    margin-bottom: 5px;
}

.info-value {
    color: #172c27 !important;
    font-weight: 700;
    font-size: 18px;
    margin-bottom: 17px;
}


/* CONVERTER HEADINGS */

.converter-heading {
    color: #123B65 !important;
    font-size: 25px;
    font-weight: 900;
    margin-bottom: 12px;
}


/* ROMAN URDU INPUT BOX */

.stTextArea textarea {
    background-color: #e0f1e8 !important;
    color: #003d32 !important;
    -webkit-text-fill-color: #003d32 !important;
    border: 2px solid #70aa8a !important;
    border-radius: 12px !important;
    font-size: 19px !important;
    font-weight: 500 !important;
    padding: 14px !important;
    opacity: 1 !important;
    caret-color: #003d32 !important;
}

.stTextArea textarea::placeholder {
    color: #527466 !important;
    -webkit-text-fill-color: #527466 !important;
    opacity: 1 !important;
}

.stTextArea textarea:focus {
    background-color: #f0faf3 !important;
    border: 2px solid #08734e !important;
    box-shadow: 0 0 0 2px rgba(8, 115, 78, 0.15) !important;
}


/* CONVERTED URDU OUTPUT BOX */

.urdu-box {
    background: #fff1c9 !important;
    border: 2px solid #d9ae45 !important;
    border-radius: 12px;
    padding: 20px;
    min-height: 150px;
    color: #493300 !important;
    font-size: 27px;
    font-weight: 600;
    line-height: 2;
    direction: rtl;
    text-align: right;
    overflow-wrap: anywhere;
    box-shadow: 0 4px 12px rgba(100, 75, 0, 0.08);
}


/* CONVERT BUTTON */

.stButton > button {
    background: linear-gradient(90deg, #08734e, #00513d) !important;
    color: #ffffff !important;
    border-radius: 12px !important;
    border: none !important;
    padding: 12px !important;
    font-weight: bold !important;
    transition: 0.3s ease;
}

.stButton > button:hover {
    background: #003d32 !important;
    color: #f5d77e !important;
    border: 1px solid #d9ae45 !important;
}


/* DOWNLOAD BUTTON */

.stDownloadButton > button {
    background: #d9ae45 !important;
    color: #003d32 !important;
    border-radius: 12px !important;
    border: none !important;
    font-weight: bold !important;
}

.stDownloadButton > button:hover {
    background: #c49a32 !important;
    color: #ffffff !important;
}


/* ALERT MESSAGES */

.stAlert {
    border-radius: 12px !important;
}


/* DEVELOPER FOOTER */

.footer {
    background: linear-gradient(120deg, #002f26, #00634c);
    color: #ffffff !important;
    padding: 28px 20px;
    border-radius: 16px;
    text-align: center;
    margin-top: 35px;
    border-top: 4px solid #d9ae45;
    font-size: 17px;
    font-weight: 600;
    line-height: 2;
    box-shadow: 0 5px 15px rgba(0, 61, 50, 0.15);
}

.footer i {
    color: #f3d77b !important;
    font-size: 16px;
}


/* RESPONSIVE DESIGN */

@media (max-width: 768px) {

    .hero h1 {
        font-size: 27px;
    }

    .hero {
        padding: 25px 15px;
    }

    .urdu-box {
        font-size: 23px;
    }

    .stTextArea textarea {
        font-size: 17px !important;
    }

    .converter-heading {
        font-size: 21px;
    }

    .info-value {
        font-size: 17px;
    }

}

</style>
""", unsafe_allow_html=True)


# ---------------- PROJECT HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>Roman Urdu to Urdu Converter</h1>

    <p>Convert Roman Urdu Text into Beautiful Urdu Script</p>

    <span style="
        display:inline-block;
        background:#d9ae45;
        color:#003d32;
        padding:9px 24px;
        border-radius:25px;
        font-weight:900;
        font-size:15px;">
        AI PROJECT — NLP
    </span>

    <h2>اردو</h2>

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

    <div style="
        display:grid;
        grid-template-columns:repeat(auto-fit,minmax(200px,1fr));
        gap:20px;">

        <div>
            <div class="info-label">👤 Student Name</div>
            <div class="info-value">Muhammad Umair</div>
        </div>

        <div>
            <div class="info-label">🆔 Registration Number</div>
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

    <hr style="border:1px solid #dce5df; margin:15px 0;">

    <div class="info-label">📚 Subject</div>
    <div class="info-value">Natural Language Processing (NLP)</div>

</div>
""", unsafe_allow_html=True)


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

    st.markdown(
        '<div class="converter-heading">✍️ Enter Roman Urdu Text</div>',
        unsafe_allow_html=True
    )

    user_input = st.text_area(
        "Roman Urdu Input",
        key="roman_input",
        placeholder="Example: Mera naam Muhammad Umair hai.",
        height=180,
        label_visibility="collapsed"
    )


with col2:

    st.markdown(
        '<div class="converter-heading">🌟 Converted Urdu Text</div>',
        unsafe_allow_html=True
    )

    safe_output = html.escape(
        st.session_state.urdu_output
    )

    st.markdown(
        f'<div class="urdu-box">{safe_output if safe_output else "یہاں اردو متن ظاہر ہوگا۔"}</div>',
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

            with st.spinner("Loading trained AI model and converting text..."):

                tokenizer, model = load_model()

                output = roman_to_urdu(
                    user_input,
                    tokenizer,
                    model
                )

                st.session_state.urdu_output = output

            st.success("Conversion completed successfully!")

            st.rerun()

        except Exception as e:

            st.error(f"An error occurred: {e}")
            st.exception(e)


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    <div>❤️ Developed by Muhammad Umair</div>
    <div>BS Artificial Intelligence — IUB</div>
    <i>Innovation Today, Intelligence Tomorrow</i>
</div>
""", unsafe_allow_html=True)
