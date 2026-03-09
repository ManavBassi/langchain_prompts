from langchain_core.messages import HumanMessage,SystemMessage, AIMessage
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    temperature=0.7
)

Model = ChatHuggingFace(llm = llm)

Chat_history = [
    SystemMessage(content="You are a helpful assistant.")
]

while True:

    user_input = input("You:")
    Chat_history.append(HumanMessage(content = user_input))
    if user_input == 'exit':
        break
    response = Model.invoke(Chat_history)
    Chat_history.append(AIMessage(content = response.content))
    print("AI:",response.content)

print(Chat_history)