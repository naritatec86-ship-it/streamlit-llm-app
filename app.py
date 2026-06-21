import os

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# =========================
# 環境変数の読み込み
# =========================
load_dotenv()


def get_openai_api_key():
    """
    ローカル環境では .env からAPIキーを取得する。
    Streamlit Community Cloudでは st.secrets からAPIキーを取得する。
    """

    api_key = os.getenv("OPENAI_API_KEY")

    if api_key:
        return api_key

    try:
        return st.secrets["OPENAI_API_KEY"]
    except Exception:
        return None


# =========================
# 専門家ごとの役割設定
# =========================
def get_system_message(selected_expert):
    """
    画面で選択された専門家に応じて、
    LLMに渡すシステムメッセージを切り替える。
    """

    if selected_expert == "IT専門家":
        return """
あなたはIT分野の専門家です。
ユーザーの相談内容に対して、IT初心者にも分かりやすく回答してください。
専門用語を使う場合は、簡単な説明を加えてください。
必要に応じて、次に取るべき行動を箇条書きで示してください。
回答は丁寧で、実務や学習に役立つ内容にしてください。
"""

    if selected_expert == "キャリア相談の専門家":
        return """
あなたはキャリア相談の専門家です。
ユーザーの相談内容に対して、仕事・学習・将来設計の観点から回答してください。
相手を否定せず、前向きで実行しやすいアドバイスをしてください。
必要に応じて、今後の行動計画を箇条書きで示してください。
回答は丁寧で、安心感のある内容にしてください。
"""

    return """
あなたは親切なアシスタントです。
ユーザーの相談内容に対して、分かりやすく丁寧に回答してください。
"""


# =========================
# LLM実行処理
# =========================
def run_llm(selected_expert, user_input):
    """
    選択された専門家とユーザー入力をもとに、
    LangChainを使ってLLMから回答を生成する。
    """

    api_key = get_openai_api_key()

    if not api_key:
        return """
OpenAI APIキーが設定されていません。

ローカル環境では .env ファイルに以下を設定してください。

OPENAI_API_KEY=自分のOpenAI APIキー

Streamlit Community Cloudでは Secrets に OPENAI_API_KEY を設定してください。
"""

    os.environ["OPENAI_API_KEY"] = api_key

    system_message = get_system_message(selected_expert)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_message),
            ("human", "{user_input}"),
        ]
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
    )

    output_parser = StrOutputParser()

    chain = prompt | llm | output_parser

    answer = chain.invoke(
        {
            "user_input": user_input
        }
    )

    return answer


# =========================
# Streamlit画面
# =========================
st.title("LLM専門家相談アプリ")

st.write("""
このアプリでは、相談内容を入力すると、選択した専門家の立場でLLMが回答します。

ラジオボタンで専門家を選択し、相談内容を入力して「実行」ボタンを押してください。
""")

selected_expert = st.radio(
    "専門家の種類を選択してください",
    [
        "IT専門家",
        "キャリア相談の専門家",
    ],
)

user_input = st.text_area(
    "相談内容を入力してください",
    height=180,
    placeholder="例：Pythonを学習していますが、何から進めればよいですか？",
)

submit_button = st.button("実行")

if submit_button:
    if not user_input.strip():
        st.warning("相談内容を入力してください。")
    else:
        with st.spinner("LLMが回答を作成しています..."):
            result = run_llm(selected_expert, user_input)

        st.subheader("回答")
        st.write(result)