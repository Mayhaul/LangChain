from dotenv import load_dotenv 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv() 

# IN LANGCHAIN LCEL (LANGCHAIN EXPRESSION LANGUAGE)
# the output of one component of a chain becomes the input of the 2nd component of the chain
# therefore u only need to pass the input for the first component of the chain.
# CAUTION: The data type of output should be compatible to the input of the next component in the chain.

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


review = """
The hardware is great, but the software feels bloated. There are too many pre-installed apps that I can't remove. Also, the UI looks outdated compared to other brands. Hoping for a software update to fix this.
"""

prompt1 = PromptTemplate(
    template="""
    Analyze the following review:

    {review}
    """,
    input_variables=["review"]
)

prompt2 = PromptTemplate(
    template="""
        Analyse the following content and shorten it:
        {content}
""",
input_variables = ["content"]
)



parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({"review": review})

# visualize chain.
print(chain.get_graph().print_ascii())