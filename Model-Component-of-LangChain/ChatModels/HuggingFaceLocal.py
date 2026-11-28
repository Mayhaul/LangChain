from langchain_huggingface import HuggingFacePipeline,ChatHuggingFace
from dotenv import load_dotenv

load_dotenv()

pipe = HuggingFacePipeline(
    model_id ="gpt2",
    task =  "text-generation"
)

llm = ChatHuggingFace(llm=pipe)

response = llm.invoke("What is AI?")

print(response)

# this is a local opensource model.