from dotenv import load_dotenv 
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict 
load_dotenv()

class Review(TypedDict):
    summary: str
    sentiment:str

model = ChatGoogleGenerativeAI(model="gemini-3.8-flash")

# forced the model to generate response with this structure.
structured_model = model.with_structured_output(Review)

result = structured_model.invoke("""
The hardware is great, but the software feels bloated. There are too many pre-installed apps that I can't remove. Also, the UI looks outdated compared to other brands. Hoping for a software update to fix this.
""")

print(result)