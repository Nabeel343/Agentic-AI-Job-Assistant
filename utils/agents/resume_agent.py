import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def analyse_resume(resume_text):

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        return "Please add your Gemini API key to the .env file."

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0
    )

    prompt = f"""
    Analyse the following resume.

    Identify:
    1. Technical skills
    2. Education
    3. Projects
    4. Experience
    5. Professional strengths
    6. Skills that can be improved

    Use simple and clear language.

    Resume:
    {resume_text}
    """

    response = llm.invoke(prompt)

    return response.content