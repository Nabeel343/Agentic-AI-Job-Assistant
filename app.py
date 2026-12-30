
import streamlit as st
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from utils.pdf_reader import extract_text_from_pdf

load_dotenv()

st.title("Agentic AI Job Application Assistant")

st.write("Upload your resume to get started.")

uploaded_file = st.file_uploader(
    "Upload your Resume",
    type=["pdf"]
)

if uploaded_file is not None:

    st.success("Resume uploaded successfully!")

    if st.button("Extract Resume Text"):

        resume_text = extract_text_from_pdf(uploaded_file)

        st.session_state["resume_text"] = resume_text

    if "resume_text" in st.session_state:

        st.subheader("Your Resume Content")

        st.text_area(
            "Extracted Text",
            st.session_state["resume_text"],
            height=300
        )

        if st.button("Analyse My Resume with AI"):

            api_key = st.secrets.get("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY")

            if not api_key:
                st.error("Please add your Gemini API key to the .env file.")

            else:
                with st.spinner("AI is analysing your resume..."):

                    llm = ChatGoogleGenerativeAI(
                        model="gemini-3.5-flash-lite",
                        google_api_key=api_key,
                        temperature=0
                    )

                    prompt = f"""
                    Analyse this resume.

                    Identify:
                    1. Technical skills
                    2. Education
                    3. Projects
                    4. Experience
                    5. Professional strengths
                    6. Suitable job roles

                    Resume:
                    {st.session_state["resume_text"]}
                    """

                    response = llm.invoke(prompt)

                st.subheader("AI Resume Analysis")
                st.write(response.content)
