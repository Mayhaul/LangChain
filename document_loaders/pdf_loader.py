from dotenv import load_dotenv 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

model = ChatGoogleGenerativeAI(model = 'gemini-3.6-flash')
parser = StrOutputParser()

prompt = PromptTemplate(
    template = """
        summarize this pdf in short and concise format: {pdf}
""",
input_variables = ['pdf']
)

loader = PyPDFLoader('SQL-Questions.pdf')

data = loader.load()

DocLoader = RunnableLambda(
    lambda data : data
)

# chain = DocLoader | prompt |model | parser

# result = chain.invoke(data)

# print(result)

print(data[5])