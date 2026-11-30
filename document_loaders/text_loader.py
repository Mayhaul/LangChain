from dotenv import load_dotenv 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

model = ChatGoogleGenerativeAI(model = 'gemini-3.6-flash')
parser = StrOutputParser()

prompt = PromptTemplate(
    template = """
        summarize this story in short and concise format: {story}
""",
input_variables = ['story']
)

loader = TextLoader('story.txt', encoding='utf-8')

data = loader.load()

DocLoader = RunnableLambda(
    lambda data : data[0].page_content
)

chain = DocLoader | prompt |model | parser

result = chain.invoke(data)

print(result)