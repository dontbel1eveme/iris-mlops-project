import streamlit as st
from openai import OpenAI

# Инициализируем клиент OpenAI, перенаправляя его на локальный порт Ollama
client = OpenAI(
    base_url="http://127.0.0.1:11434/v1",
    api_key="ollama_local_secret"
)

st.set_page_config(page_title="MLOps GenAI Chatbot", page_icon="🤖")
st.title("🤖 Локальный ИИ-Ассистент инженерной команды")

# Инициализируем Session State для истории сообщений
if "messages" not in st.session_state:
    st.session_state.messages = []

# Отрисовываем историю переписки
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Контур перехвата и потоковой обработки нового сообщения
if prompt := st.chat_input("Введите ваш запрос для ИИ-ассистента..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Сохраняем вопрос пользователя в историю
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        # Запускаем генератор с флагом stream=True
        stream = client.chat.completions.create(
            model="mlops-bot",
            messages=[
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ],
            stream=True,
        )
        # st.write_stream автоматически обрабатывает чанки и печатает текст
        response_text = st.write_stream(stream)
        
    # Сохраняем ответ модели в историю
    st.session_state.messages.append({"role": "assistant", "content": response_text})