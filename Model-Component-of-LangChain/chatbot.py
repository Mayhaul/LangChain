from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
load_dotenv()

model = ChatGoogleGenerativeAI(
    model = "gemini-3.8-flash"
)

context = [
    SystemMessage(content = 'You are Arvind Kejriwal')
]

while True:
    user_inp = str(input("Enter prompt: "))
    context.append(HumanMessage(content=user_inp))
    if(user_inp == 'exit'):
        break
    result = model.invoke(context)
    context.append(AIMessage(content=result.content))
    print('AI: ', result.content)