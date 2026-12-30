
# ============================================================
# IMPORTS
# ============================================================

import streamlit as st
import os
import json
import re
import pandas as pd

from io import BytesIO
from typing import TypedDict

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

from utils.pdf_reader import extract_text_from_pdf

from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from xml.sax.saxutils import escape


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Job Application Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Agentic AI Job Application Assistant")

st.write(
    "Analyse your resume, compare job descriptions, "
    "identify missing skills and improve your job applications."
)


# ============================================================
# 2. GEMINI API CONFIGURATION
# ============================================================

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GOOGLE_API_KEY"]
    except Exception:
        api_key = None

llm = None

if api_key:
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=api_key,
            temperature=0
        )
    except Exception as e:
        st.error(f"Gemini initialization failed: {e}")

else:
    st.warning(
        "Gemini API key not found. Add GOOGLE_API_KEY "
        "to your .env file or Streamlit Cloud Secrets."
    )


# ============================================================
# 3. SESSION STATE INITIALIZATION
# ============================================================

defaults = {
    "resume_text": "",
    "job_description": "",
    "job_analysis": "",
    "resume_analysis": "",
    "dashboard_data": None,
    "learning_roadmap": "",
    "ats_report": "",
    "generated_resume": "",
    "agent_workflow_result": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def get_response_text(response):

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(item.get("text", ""))

            elif isinstance(item, str):
                text_parts.append(item)

        return "\n".join(text_parts)

    return str(content)


def extract_json_response(response):

    content = get_response_text(response).strip()

    content = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        content,
        flags=re.IGNORECASE
    )

    json_match = re.search(
        r"\{.*\}",
        content,
        re.DOTALL
    )

    if not json_match:
        raise ValueError(
            "Could not find valid JSON in AI response."
        )

    return json.loads(json_match.group())


# ============================================================
# 5. LANGGRAPH AGENT DEFINITIONS
# ============================================================

class AgentState(TypedDict):

    resume_text: str
    job_description: str
    resume_analysis: str
    job_matching: str
    skill_gap_analysis: str


# ------------------------------------------------------------
# AGENT 1: RESUME ANALYSIS AGENT
# ------------------------------------------------------------

def resume_analysis_agent(state: AgentState):

    prompt = f"""
    You are a Resume Analysis Agent.

    Analyse the candidate's resume.

    Identify:

    1. Technical Skills
    2. Education
    3. Projects
    4. Professional Experience
    5. Strengths
    6. Suitable Job Roles

    IMPORTANT:
    - Use only information in the resume.
    - Do not invent skills or qualifications.
    - Distinguish project experience from employment.

    RESUME:

    {state["resume_text"]}
    """

    response = llm.invoke(prompt)

    return {
        "resume_analysis": get_response_text(response)
    }


# ------------------------------------------------------------
# AGENT 2: JOB MATCHING AGENT
# ------------------------------------------------------------

def job_matching_agent(state: AgentState):

    prompt = f"""
    You are a Job Matching Agent.

    Compare the candidate's resume with the job description.

    Identify:

    1. Matching Technical Skills
    2. Relevant Projects
    3. Education Match
    4. Overall Estimated Compatibility
    5. Important Job Requirements
    6. Experience Gaps

    IMPORTANT:
    - Do not invent candidate skills.
    - Do not assume professional experience.
    - Consider relevant project experience.
    - Provide realistic assessments.

    RESUME ANALYSIS:

    {state["resume_analysis"]}

    ORIGINAL RESUME:

    {state["resume_text"]}

    JOB DESCRIPTION:

    {state["job_description"]}
    """

    response = llm.invoke(prompt)

    return {
        "job_matching": get_response_text(response)
    }


# ------------------------------------------------------------
# AGENT 3: SKILL GAP ANALYSIS AGENT
# ------------------------------------------------------------

def skill_gap_analysis_agent(state: AgentState):

    prompt = f"""
    You are a Skill Gap Analysis Agent.

    Analyse the candidate's resume and job matching results.

    Identify:

    1. Missing Technical Skills
    2. Important Skills to Improve
    3. High Priority Learning Areas
    4. Medium Priority Learning Areas
    5. Practical Project Suggestions
    6. Recommended Learning Roadmap

    IMPORTANT:
    - Do not repeat skills already demonstrated.
    - Do not invent candidate experience.
    - Prioritise skills according to the job description.
    - Give practical recommendations.

    RESUME ANALYSIS:

    {state["resume_analysis"]}

    JOB MATCHING RESULTS:

    {state["job_matching"]}
    """

    response = llm.invoke(prompt)

    return {
        "skill_gap_analysis": get_response_text(response)
    }


# ------------------------------------------------------------
# BUILD LANGGRAPH WORKFLOW
# ------------------------------------------------------------

def build_agent_workflow():

    workflow = StateGraph(AgentState)

    workflow.add_node(
        "resume_analysis",
        resume_analysis_agent
    )

    workflow.add_node(
        "job_matching",
        job_matching_agent
    )

    workflow.add_node(
        "skill_gap_analysis",
        skill_gap_analysis_agent
    )

    workflow.set_entry_point("resume_analysis")

    workflow.add_edge(
        "resume_analysis",
        "job_matching"
    )

    workflow.add_edge(
        "job_matching",
        "skill_gap_analysis"
    )

    workflow.add_edge(
        "skill_gap_analysis",
        END
    )

    return workflow.compile()


# ============================================================
# 6. PDF GENERATION FUNCTION
# ============================================================

def create_resume_pdf(resume_text):

    buffer = BytesIO()

    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    normal_style = ParagraphStyle(
        "ResumeBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        alignment=TA_LEFT,
        spaceAfter=5
    )

    heading_style = ParagraphStyle(
        "ResumeHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=15,
        spaceBefore=10,
        spaceAfter=5
    )

    name_style = ParagraphStyle(
        "ResumeName",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=20,
        alignment=TA_LEFT,
        spaceAfter=8
    )

    story = []

    for index, line in enumerate(resume_text.splitlines()):

        line = line.strip()

        if not line:
            story.append(Spacer(1, 5))
            continue

        if line.startswith("#"):

            heading = line.lstrip("#").strip()

            if index == 0:
                story.append(
                    Paragraph(escape(heading), name_style)
                )
            else:
                story.append(
                    Paragraph(escape(heading), heading_style)
                )

        elif line.startswith("- ") or line.startswith("* "):

            bullet = escape(line[2:])

            story.append(
                Paragraph(f"&bull; {bullet}", normal_style)
            )

        else:

            story.append(
                Paragraph(escape(line), normal_style)
            )

    pdf.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ============================================================
# FEATURE 1: UPLOAD YOUR RESUME
# ============================================================

st.divider()

st.header("1. Upload Your Resume")

st.write(
    "Upload your existing resume in PDF format."
)

uploaded_file = st.file_uploader(
    "Upload your resume",
    type=["pdf"]
)

if uploaded_file is not None:

    st.success("Resume uploaded successfully!")

    if st.button("Extract Resume Text"):

        try:

            resume_text = extract_text_from_pdf(uploaded_file)

            if resume_text.strip():

                st.session_state["resume_text"] = resume_text

                # Reset previous analysis results

                st.session_state["resume_analysis"] = ""
                st.session_state["job_analysis"] = ""
                st.session_state["dashboard_data"] = None
                st.session_state["learning_roadmap"] = ""
                st.session_state["ats_report"] = ""
                st.session_state["generated_resume"] = ""
                st.session_state["job_description"] = ""
                st.session_state["agent_workflow_result"] = None

                st.session_state.pop(
                    "generated_resume_editor",
                    None
                )

                st.success("Resume extracted successfully!")

            else:

                st.error(
                    "No readable text found in this PDF."
                )

        except Exception as e:

            st.error(f"PDF extraction failed: {e}")


if st.session_state["resume_text"]:

    st.subheader("Extracted Resume Content")

    st.text_area(
        "Your Resume",
        value=st.session_state["resume_text"],
        height=200,
        disabled=True
    )

else:

    st.info(
        "Upload and extract your resume to unlock the next features."
    )


# ============================================================
# FEATURE 2: RESUME ANALYSIS
# ============================================================

st.divider()

st.header("2. Resume Analysis")

st.write(
    "Analyse your resume to understand your technical skills, "
    "education, projects, strengths and suitable job roles."
)

if not st.session_state["resume_text"]:

    st.info(
        "Please complete Feature 1: Upload Your Resume first."
    )

else:

    if st.button("Analyse My Resume"):

        if not llm:

            st.error("Gemini API key not found.")

        else:

            try:

                resume_prompt = f"""
                You are an expert resume analysis assistant.

                Analyse the following candidate resume.

                RESUME:

                {st.session_state["resume_text"]}

                Provide a detailed report with these sections:

                1. PROFESSIONAL PROFILE
                Summarise the candidate's background.

                2. EDUCATION
                Identify educational qualifications.

                3. TECHNICAL SKILLS
                Identify programming languages, frameworks,
                tools and technologies.

                4. PROJECT ANALYSIS
                Explain the candidate's actual projects
                and the technologies demonstrated.

                5. PROFESSIONAL EXPERIENCE
                Identify employment experience, if present.
                Do not treat academic projects as employment.

                6. KEY STRENGTHS
                Highlight the strongest areas of the resume.

                7. AREAS FOR IMPROVEMENT
                Identify areas that could be improved.

                8. SUITABLE JOB ROLES
                Recommend suitable entry-level job roles.

                IMPORTANT:
                - Use only facts from the resume.
                - Do not invent experience or qualifications.
                - Distinguish projects from employment.
                - Use clear headings and bullet points.
                """

                with st.spinner("Analysing your resume..."):

                    response = llm.invoke(resume_prompt)

                st.session_state["resume_analysis"] = (
                    get_response_text(response)
                )

            except Exception as e:

                st.error(f"Resume analysis failed: {e}")

    if st.session_state["resume_analysis"]:

        st.subheader("Your Resume Analysis Report")

        st.markdown(
            st.session_state["resume_analysis"]
        )


# ============================================================
# FEATURE 3: JOB DESCRIPTION MATCHING
# ============================================================

st.divider()

st.header("3. Job Description Matching")

st.write(
    "Paste a job description to compare its requirements "
    "with your resume."
)

job_description = st.text_area(
    "Paste Job Description",
    height=250,
    placeholder="Paste the complete job description here...",
    key="job_description_input"
)

if st.button("Match My Resume with Job"):

    if not st.session_state["resume_text"]:

        st.error(
            "Please upload and extract your resume first."
        )

    elif not job_description.strip():

        st.warning("Please paste a job description.")

    elif not llm:

        st.error("Gemini API key not found.")

    else:

        try:

            # Clear previous job-specific results

            st.session_state["job_analysis"] = ""
            st.session_state["dashboard_data"] = None
            st.session_state["learning_roadmap"] = ""
            st.session_state["ats_report"] = ""
            st.session_state["generated_resume"] = ""
            st.session_state["agent_workflow_result"] = None

            st.session_state.pop(
                "generated_resume_editor",
                None
            )

            st.session_state["job_description"] = job_description

            prompt = f"""
            You are an AI-powered resume and job matching assistant.

            Compare the candidate's resume with the job description.

            RESUME:
            {st.session_state["resume_text"]}

            JOB DESCRIPTION:
            {job_description}

            Provide:

            1. OVERALL RESUME MATCH SCORE
            - Estimated percentage from 0 to 100.
            - Explain the reasons.

            2. TECHNICAL SKILLS MATCH
            - List matching technical skills.
            - Give an estimated percentage.
            - Identify missing skills.

            3. EDUCATION MATCH
            - Compare education with job requirements.

            4. PROJECT RELEVANCE
            - Review relevant projects.
            - Explain their relevance.

            5. MISSING SKILLS
            - Identify important missing requirements.
            - Do not mark skills missing if demonstrated in projects.

            6. EXPERIENCE GAP
            - Identify unmet professional experience requirements.
            - Distinguish project experience from employment.

            7. IMPROVEMENT RECOMMENDATIONS
            - Suggest practical improvements.
            - Recommend relevant technologies to learn.

            IMPORTANT:
            - Use only facts supported by the resume.
            - Do not invent skills, projects or experience.
            - Scores are estimates, not hiring probabilities.
            - Use clear headings and bullet points.
            """

            with st.spinner("Analysing job requirements..."):

                response = llm.invoke(prompt)

            st.session_state["job_analysis"] = (
                get_response_text(response)
            )

            dashboard_prompt = f"""
            Compare this resume with the job description.

            RESUME:
            {st.session_state["resume_text"]}

            JOB DESCRIPTION:
            {job_description}

            Return ONLY valid JSON:

            {{
                "match_score": 50,
                "matching_skills": ["Python", "Machine Learning"],
                "missing_skills": ["FastAPI", "Docker"],
                "technical_match_score": 55
            }}

            RULES:
            - Scores must be integers from 0 to 100.
            - Matching skills must be supported by the resume.
            - Consider skills demonstrated in projects.
            - Missing skills must be relevant to the job.
            - Do not invent skills.
            - Return valid JSON only.
            """

            with st.spinner(
                "Preparing your skills dashboard..."
            ):

                dashboard_response = llm.invoke(
                    dashboard_prompt
                )

                dashboard_data = extract_json_response(
                    dashboard_response
                )

                match_score = max(
                    0,
                    min(100, int(dashboard_data["match_score"]))
                )

                technical_score = max(
                    0,
                    min(
                        100,
                        int(dashboard_data["technical_match_score"])
                    )
                )

                matching_skills = dashboard_data.get(
                    "matching_skills", []
                )

                missing_skills = dashboard_data.get(
                    "missing_skills", []
                )

                if not isinstance(matching_skills, list):
                    matching_skills = []

                if not isinstance(missing_skills, list):
                    missing_skills = []

                st.session_state["dashboard_data"] = {
                    "match_score": match_score,
                    "technical_match_score": technical_score,
                    "matching_skills": matching_skills,
                    "missing_skills": missing_skills
                }

            st.success("Job matching completed successfully!")

        except Exception as e:

            st.error(f"Job matching failed: {e}")


if st.session_state["job_analysis"]:

    st.subheader("Job Matching Results")

    st.markdown(
        st.session_state["job_analysis"]
    )


# ============================================================
# FEATURE 4: MISSING SKILLS DASHBOARD
# ============================================================

st.divider()

st.header("4. Missing Skills Dashboard")

if st.session_state["dashboard_data"]:

    data = st.session_state["dashboard_data"]

    st.subheader("Your Job Compatibility")

    col1, col2 = st.columns(2)

    col1.metric(
        "Overall Match Score",
        f"{data['match_score']}%"
    )

    col2.metric(
        "Technical Skills Match",
        f"{data['technical_match_score']}%"
    )

    st.progress(data["match_score"] / 100)

    matching_skills = data["matching_skills"]
    missing_skills = data["missing_skills"]

    col3, col4 = st.columns(2)

    with col3:

        st.subheader("Matching Skills")

        if matching_skills:

            for skill in matching_skills:
                st.success(f"✓ {skill}")

        else:

            st.info("No matching skills identified.")

    with col4:

        st.subheader("Missing Skills")

        if missing_skills:

            for skill in missing_skills:
                st.warning(f"• {skill}")

        else:

            st.success(
                "No major missing skills identified."
            )

    st.subheader("Skills Comparison")

    chart_data = pd.DataFrame({
        "Category": [
            "Matching Skills",
            "Missing Skills"
        ],
        "Count": [
            len(matching_skills),
            len(missing_skills)
        ]
    })

    st.bar_chart(
        chart_data.set_index("Category")
    )

else:

    st.info(
        "Complete Feature 3: Job Description Matching "
        "to generate your skills dashboard."
    )


# ============================================================
# FEATURE 5: SKILL GAP LEARNING ROADMAP
# ============================================================

st.divider()

st.header("5. Skill Gap Learning Roadmap")

st.write(
    "Get a practical learning plan based on the missing "
    "skills identified from your job description."
)

if st.session_state["dashboard_data"]:

    if st.button("Generate My Learning Roadmap"):

        missing_skills = st.session_state[
            "dashboard_data"
        ]["missing_skills"]

        if not llm:

            st.error("Gemini API key not found.")

        elif not missing_skills:

            st.success(
                "No major missing skills identified!"
            )

        else:

            try:

                roadmap_prompt = f"""
                You are an AI career mentor.

                Create a practical learning roadmap.

                CANDIDATE RESUME:
                {st.session_state["resume_text"]}

                JOB DESCRIPTION:
                {st.session_state["job_description"]}

                IDENTIFIED MISSING SKILLS:
                {missing_skills}

                For each skill include:

                1. Priority: High, Medium or Low.
                2. Skill name.
                3. Why it matters.
                4. What to learn.
                5. Practical exercise.
                6. Estimated learning time.

                IMPORTANT:
                - Prioritise skills based on the job description.
                - Consider the candidate's existing knowledge.
                - Avoid repeating skills already demonstrated.
                - Keep recommendations beginner-friendly.
                - Do not invent candidate experience.
                """

                with st.spinner(
                    "Creating your learning roadmap..."
                ):

                    roadmap_response = llm.invoke(
                        roadmap_prompt
                    )

                st.session_state["learning_roadmap"] = (
                    get_response_text(roadmap_response)
                )

            except Exception as e:

                st.error(
                    f"Learning roadmap generation failed: {e}"
                )

    if st.session_state["learning_roadmap"]:

        st.subheader("Your Personalised Learning Roadmap")

        st.markdown(
            st.session_state["learning_roadmap"]
        )

else:

    st.info(
        "Complete Feature 3: Job Description Matching "
        "to generate your learning roadmap."
    )


# ============================================================
# FEATURE 6: ATS RESUME OPTIMIZATION
# ============================================================

st.divider()

st.header("6. ATS Resume Optimization")

st.write(
    "Analyse your resume against a job description "
    "and receive suggestions to improve ATS relevance."
)

if st.session_state["resume_text"]:

    if st.button("Optimize My Resume for ATS"):

        if not llm:

            st.error("Gemini API key not found.")

        elif not st.session_state["job_description"].strip():

            st.warning(
                "Please paste a job description and run "
                "Job Description Matching first."
            )

        else:

            try:

                ats_prompt = f"""
                You are an expert ATS resume optimisation assistant.

                CANDIDATE RESUME:
                {st.session_state["resume_text"]}

                JOB DESCRIPTION:
                {st.session_state["job_description"]}

                Create an ATS optimisation report.

                1. ATS COMPATIBILITY SCORE
                - Estimated score from 0 to 100.
                - Explain the reasons.
                - State that this is an estimate, not a real ATS result.

                2. MATCHING KEYWORDS
                - Identify relevant keywords already in the resume.

                3. MISSING KEYWORDS
                - Identify important missing job-related keywords.
                - Separate essential and desirable keywords.
                - Do not suggest claiming skills the candidate does not have.

                4. PROFESSIONAL SUMMARY IMPROVEMENT
                - Write an improved summary using supported facts.

                5. PROJECT DESCRIPTION IMPROVEMENTS
                - Suggest stronger descriptions of actual projects.
                - Do not invent features or results.

                6. SKILLS SECTION RECOMMENDATIONS
                - Organise existing skills clearly.
                - Distinguish existing skills from skills to learn.

                7. FORMATTING RECOMMENDATIONS
                - Suggest simple ATS-friendly formatting.

                IMPORTANT:
                - Never invent skills, certifications or experience.
                - Never add missing keywords as claimed skills.
                - Keep recommendations truthful.
                """

                with st.spinner(
                    "Analysing your resume for ATS compatibility..."
                ):

                    ats_response = llm.invoke(ats_prompt)

                st.session_state["ats_report"] = (
                    get_response_text(ats_response)
                )

            except Exception as e:

                st.error(
                    f"ATS optimization failed: {e}"
                )

    if st.session_state["ats_report"]:

        st.subheader("Your ATS Optimization Report")

        st.markdown(
            st.session_state["ats_report"]
        )

        st.download_button(
            label="Download ATS Report",
            data=st.session_state["ats_report"],
            file_name="ATS_Resume_Optimization_Report.md",
            mime="text/markdown"
        )

else:

    st.info(
        "Complete Feature 1: Upload Your Resume first."
    )


# ============================================================
# FEATURE 7: AI RESUME GENERATOR
# ============================================================

st.divider()

st.header("7. AI Resume Generator")

st.write(
    "Generate a tailored, ATS-friendly resume "
    "using your existing resume and job description."
)

if st.session_state["resume_text"]:

    target_job_title = st.text_input(
        "Target Job Title",
        placeholder="Example: Generative AI Engineer"
    )

    if st.button("Generate My Tailored Resume"):

        if not llm:

            st.error("Gemini API key not found.")

        elif not st.session_state["job_description"].strip():

            st.warning(
                "Please paste a job description and run "
                "Job Description Matching first."
            )

        elif not target_job_title.strip():

            st.warning(
                "Please enter your target job title."
            )

        else:

            try:

                resume_prompt = f"""
                You are an expert professional resume writer.

                Create a tailored, ATS-friendly resume draft.

                ORIGINAL RESUME:
                {st.session_state["resume_text"]}

                JOB DESCRIPTION:
                {st.session_state["job_description"]}

                TARGET JOB TITLE:
                {target_job_title}

                Organise the resume using these sections:

                1. Candidate Name and Contact Details
                2. Target Job Title
                3. Professional Summary
                4. Technical Skills
                5. Projects
                6. Education
                7. Certifications (only if present in original resume)

                RESUME WRITING INSTRUCTIONS:

                - Tailor the content to the target job.
                - Prioritise relevant existing skills.
                - Highlight relevant projects.
                - Use clear professional language.
                - Use standard ATS-friendly section headings.
                - Use concise bullet points.
                - Preserve actual education details and dates.
                - Preserve actual contact details from the original resume.
                - Do not invent employment experience.
                - Do not invent project achievements or metrics.
                - Do not add certifications that are not present.
                - Do not claim missing skills as existing skills.
                - Do not invent technologies used in projects.
                - If information is unavailable, omit it rather than guessing.

                Return the complete resume draft in clean Markdown.
                Do not include explanations before or after the resume.
                """

                with st.spinner(
                    "Generating your tailored professional resume..."
                ):

                    resume_response = llm.invoke(resume_prompt)

                st.session_state["generated_resume"] = (
                    get_response_text(resume_response)
                )

                st.session_state.pop(
                    "generated_resume_editor",
                    None
                )

            except Exception as e:

                st.error(
                    f"Resume generation failed: {e}"
                )

    if st.session_state["generated_resume"]:

        st.subheader("Your Generated Resume")

        st.info(
            "Review all details carefully. You can edit "
            "the resume before downloading it."
        )

        if "generated_resume_editor" not in st.session_state:

            st.session_state["generated_resume_editor"] = (
                st.session_state["generated_resume"]
            )

        edited_resume = st.text_area(
            "Edit Your Tailored Resume",
            height=600,
            key="generated_resume_editor"
        )

        st.session_state["generated_resume"] = edited_resume

        st.download_button(
            label="Download Resume as Text",
            data=edited_resume,
            file_name="Tailored_AI_Resume.txt",
            mime="text/plain"
        )

        if edited_resume.strip():

            try:

                pdf_file = create_resume_pdf(edited_resume)

                st.download_button(
                    label="Download Resume as PDF",
                    data=pdf_file,
                    file_name="Tailored_AI_Resume.pdf",
                    mime="application/pdf"
                )

            except Exception as e:

                st.error(
                    f"PDF generation failed: {e}"
                )

else:

    st.info(
        "Complete Feature 1: Upload Your Resume first."
    )


# ============================================================
# FEATURE 8: AGENTIC AI WORKFLOW
# ============================================================

st.divider()

st.header("8. Agentic AI Workflow")

st.write(
    "Analyse your resume, compare it with a job description, "
    "and identify missing skills using three coordinated AI agents."
)

st.info(
    """
    This workflow uses LangGraph to coordinate three AI agents:

    1. Resume Analysis Agent
    2. Job Matching Agent
    3. Skill Gap Analysis Agent

    Each agent performs a separate task and passes its results
    to the next agent.
    """
)

if st.button(
    "Run Agentic AI Workflow",
    type="primary",
    key="run_agentic_workflow"
):

    resume_text = st.session_state.get(
        "resume_text", ""
    )

    current_job_description = st.session_state.get(
        "job_description_input", ""
    ).strip()

    if not resume_text:

        st.warning(
            "Please upload and extract your resume first."
        )

    elif not current_job_description:

        st.warning(
            "Please enter a job description first."
        )

    elif not llm:

        st.error(
            "Gemini API key not found. Check your API configuration."
        )

    else:

        try:

            st.session_state["job_description"] = (
                current_job_description
            )

            with st.spinner(
                "Running the three AI agents. Please wait..."
            ):

                agent_workflow = build_agent_workflow()

                initial_state = {
                    "resume_text": resume_text,
                    "job_description": current_job_description,
                    "resume_analysis": "",
                    "job_matching": "",
                    "skill_gap_analysis": ""
                }

                result = agent_workflow.invoke(initial_state)

                st.session_state["agent_workflow_result"] = result

            st.success(
                "Agentic AI Workflow completed successfully!"
            )

        except Exception as e:

            st.session_state["agent_workflow_result"] = None

            st.error(
                f"Workflow failed: {str(e)}"
            )


if st.session_state["agent_workflow_result"]:

    result = st.session_state["agent_workflow_result"]

    st.divider()

    st.subheader("Agent 1: Resume Analysis")

    st.markdown(
        result["resume_analysis"]
    )

    st.divider()

    st.subheader("Agent 2: Job Matching")

    st.markdown(
        result["job_matching"]
    )

    st.divider()

    st.subheader("Agent 3: Skill Gap Analysis")

    st.markdown(
        result["skill_gap_analysis"]
    )

    st.divider()

    st.success(
        "All three AI agents have completed their analysis."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Agentic AI Job Application Assistant | "
    "Powered by Python, Streamlit, LangGraph and Google Gemini"
)
