from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')
text = "Mehul is papa"
vector = embeddings.embed_query(text)

print(len(vector))