from dotenv import load_dotenv 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()



model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

parser = JsonOutputParser()

template = PromptTemplate(
    template = """
        what is a binary tree? \n {format_instructions}
    """,
    # conventional way to write (get_format_instructions()) CampusX vid6
    input_variables = [],
    partial_variables = {'format_instructions': parser.get_format_instructions()}
)


chain = template | model | parser
result = chain.invoke({})
print(result)



# BIGGEST FLAW OF THIS PARSER IS THAT I DOES NOT ENFORCE ANY SCHEMA.
# THIS IS FIXED BY StructuredOutputParser 