from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-GGUF",
    task="text-generation"
)
model = ChatHuggingFace(llm = llm)

prompt = str(input("Enter prompt: "))

response = model.invoke(prompt)

print(response.content)

# this is an API local source model.