from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
)

vector = embeddings.embed_query("What is AI?")

print(vector[:5])
print(len(vector))

# An embedding model converts text into a semantic vector representation.

# Unlike an LLM, it does not try to generate an answer or predict long text outputs.

# Its goal is to capture the meaning/context of the input in numerical vector space so similar meanings end up geometrically close together.