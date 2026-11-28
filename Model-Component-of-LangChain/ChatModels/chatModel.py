from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
import streamlit as st
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)
# prompt = str(input("Enter prompt: "))

paper = st.selectbox("Select paper", ["Attention is all you need", "BERT: pre training of deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners"])
style = st.selectbox("select style", ["Beg friendly", "technical", "Code-Oriented", "Mathematical"])
length = st.selectbox("Select explaination style", ["Short", "Medium", "long"])

template = PromptTemplate(
    template = """
        You are an AI research paper explainer.

Explain **{paper}** using the following preferences:

- Style: {style}
- Length: {length}

Cover the paper's objective, problem statement, methodology, key contributions, findings, and applications.

Adapt explanations to the selected style:
- Beginner Friendly: Simple language and analogies.
- Technical: Architecture and technical details.
- Code-Oriented: Code snippets and practical examples.
- Mathematical: Equations and derivations.

Respect the requested length (Short, Medium, Long).

Use clear headings. Avoid unnecessary details and never fabricate information. If uncertain, acknowledge it.

""",
input_variables=['paper', 'style', 'length'],
validate_template = True
)

# prompt = template.invoke({
#     'paper': paper,
#     'style': style,
#     'length': length
# })

if st.button('Summarize'):
    chain = template | llm
    response = chain.invoke({
        'paper': paper,
        'style': style,
        'length': length
    })
    # response = llm.invoke()
    st.write(response.content)

# API closed source model.