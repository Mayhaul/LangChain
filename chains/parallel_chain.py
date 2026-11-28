from dotenv import load_dotenv 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel

load_dotenv() 

model = ChatGoogleGenerativeAI(model = "gemini-3.5-flash")
parser = StrOutputParser()


prompt1 = PromptTemplate(
    template = """
        generate a 1 page review for the following topic: {topic}
""",
input_variables = ['topic']
)

prompt2 = PromptTemplate(
    template = """
        Generate a summary for the review: {review}
""",
input_variables = ['review']
)

prompt3 = PromptTemplate(
    template = """
        Generate a quiz for the following review. make 5 questions: {review}
""",
input_variables = ['review']
)

final_prompt = PromptTemplate(
    template = """
        Display both the things a good formatted manner: {quiz} {summary}
""",
input_variables = ['quiz', 'summary']
)


parallel_chain = RunnableParallel({
    "quiz": prompt3 | model | parser,
    "summary": prompt2 | model | parser
})

normal_chain = final_prompt | model | parser

final_chain = prompt1 | model | parser | parallel_chain | normal_chain

final_chain.get_graph().print_ascii()

result = final_chain.invoke({'topic': "Output Parsers in LangChain"})

print(result)

