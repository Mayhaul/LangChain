from dotenv import load_dotenv 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv() 

model = ChatGoogleGenerativeAI(model = "gemini-3.6-flash")
parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment : Literal['positive','negative'] = Field(description = "Analyse the sentiment of the content")

parser2 = PydanticOutputParser(pydantic_object=Feedback)    

prompt1 = PromptTemplate(
    template = "Classify the sentiment of the following into positive or negative: {content} \n {format_instructions}" ,
    input_variables = ['content'],
    partial_variables = {'format_instructions': parser2.get_format_instructions()}
)

classifier_chain = prompt1 | model | parser2

# classifier_chain.get_graph().print_ascii()


#  if sentiment = negative
prompt2 = PromptTemplate(
    template="""
        create a smut story.
"""
)

# if sentiment = positive
prompt3 = PromptTemplate(
    template="""
        create a children story.
"""
)

# Default branch
prompt4 = PromptTemplate(
    template = "Create a story about cars"
)

positive_branch = (
    RunnableLambda(lambda x: {})
    | prompt3
    | model
    | parser
)

negative_branch = (
    RunnableLambda(lambda x: {})
    | prompt2
    | model
    | parser
)

default_branch = (
    RunnableLambda(lambda x: {})
    | prompt4
    | model
    | parser
)

branch_chain = RunnableBranch(
    (lambda x : x.sentiment == 'positive', positive_branch),
    (lambda x: x.sentiment == 'negative', negative_branch),
    default_branch
)

chain = classifier_chain | branch_chain


result = chain.invoke({'content': "Apki mom cute hai"})

print(result)