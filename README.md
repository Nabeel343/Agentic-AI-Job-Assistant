# Agentic AI Job Application Assistant

An AI-powered job application assistant built using Python, Streamlit, Google Gemini, and LangGraph. It helps job seekers analyse their resumes, match job descriptions, identify missing skills, and generate tailored, ATS-friendly resumes.

## Project Overview

Finding suitable jobs and tailoring resumes for different job descriptions can be challenging. This project uses Generative AI and coordinated AI workflows to simplify the process by providing resume insights, job compatibility analysis, skill gap identification, and resume improvement suggestions.

## Key Features

### 1. Resume Upload
- Upload an existing resume in PDF format.
- Extract resume text for further analysis.

### 2. Resume Analysis
- Analyse technical skills, education, and projects.
- Identify strengths and suitable job roles.

### 3. Job Description Matching
- Compare resume content with a target job description.
- Generate job compatibility insights.

### 4. Missing Skills Dashboard
- Display overall job match score.
- Identify matching and missing skills.
- Show technical skills compatibility.

### 5. Skill Gap Learning Roadmap
- Generate a learning roadmap based on missing skills.
- Provide practical learning recommendations.

### 6. ATS Resume Optimization
- Analyse resume relevance against a job description.
- Generate suggestions to improve ATS compatibility.

### 7. AI Resume Generator
- Generate a tailored, ATS-friendly resume.
- Edit the generated resume.
- Download the resume in PDF and TXT formats.

### 8. Agentic AI Workflow
- Uses LangGraph to coordinate three AI-powered workflow steps:
  1. Resume Analysis Agent
  2. Job Matching Agent
  3. Skill Gap Analysis Agent

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Google Gemini API | Generative AI and resume analysis |
| LangChain | LLM integration |
| LangGraph | Agent workflow orchestration |
| PyPDF | PDF text extraction |
| Pandas | Data handling |
| ReportLab | PDF generation |

## Project Structure

```text
Agentic-AI-Job-Assistant/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── utils/
    └── pdf_reader.py
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Nabeel343/Agentic-AI-Job-Assistant.git
```

### 2. Navigate to the Project Folder

```bash
cd Agentic-AI-Job-Assistant
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API Key

Create a `.env` file in the project folder and add:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Alternatively, configure `GOOGLE_API_KEY` in Streamlit Community Cloud Secrets when deploying.

### 5. Run the Application

```bash
streamlit run app.py
```

## Security

- API keys are stored in environment variables or Streamlit Secrets.
- Never upload `.env` files or private credentials to GitHub.
- The `.gitignore` file excludes sensitive and unnecessary project files.

## Learning Outcomes

Through this project, I practised:

- Building Generative AI applications.
- Integrating Google Gemini with Python.
- Extracting and analysing PDF resume content.
- Comparing resumes with job descriptions.
- Identifying skill gaps using LLMs.
- Building multi-step AI workflows with LangGraph.
- Developing interactive applications using Streamlit.
- Generating downloadable PDF reports and resumes.

## Author

**Nabeel Ahmed Khan**

- GitHub: [Nabeel343](https://github.com/Nabeel343)
- LinkedIn: [Nabeel Khan](https://www.linkedin.com/in/nabeel-khan-1231532b9/)

---

*Built as a practical Generative AI and Agentic AI portfolio project.*
