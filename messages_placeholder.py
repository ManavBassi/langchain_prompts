from langchain_core.prompts import  ChatPromptTemplate,MessagesPlaceholder

# Chat template 
chat_template  = ChatPromptTemplate([
    ('system','you are the helpful customer support agent '),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human','{question}')
])

chat_history = []
#load chat_history
with open('chat_history.txt')as f:
    chat_history.extend(f.readlines())

print(chat_history)

# create prompt 

prompt = chat_template.invoke({'chat_history':chat_history,'question':'whare is my refund'})

print(prompt)
