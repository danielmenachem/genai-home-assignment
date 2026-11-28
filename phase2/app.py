"""Streamlit chat interface for the phase 2 chatbot.

The interface keeps all user session data on the client side: the
conversation, the user's details and the current phase. Every message is sent
to the stateless API together with that data.
"""

import logging
import os

import httpx
import streamlit as st

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

# Longer than the server's worst case: two LLM calls per request, each with
# up to three 30-second attempts.
REQUEST_TIMEOUT_SECONDS = 200

# Must match MAX_HISTORY_MESSAGES on the server.
MAX_HISTORY_MESSAGES = 50

EMPTY_USER_INFO = {
    "first_name": None,
    "last_name": None,
    "id_number": None,
    "gender": None,
    "age": None,
    "hmo_name": None,
    "hmo_card_num": None,
    "tier": None
}


def init_state() -> None:
    """Create the session state on the first run of this browser tab."""

    if "phase" not in st.session_state:
        st.session_state.phase = "collect"
        st.session_state.user_info = dict(EMPTY_USER_INFO)
        st.session_state.history = []
        st.session_state.display = []


def call_api(path: str, payload: dict) -> dict | None:
    """Send a request to the chatbot API and return its JSON response.

    On failure, show an error in the interface and return None.
    """

    try:
        response = httpx.post(
            f"{API_URL}{path}", json=payload, timeout=REQUEST_TIMEOUT_SECONDS
        )
    except httpx.TimeoutException:
        logger.warning("API request timed out: path=%s", path)
        st.error("התשובה מתעכבת, אפשר לנסות שוב. / The answer is taking too long, please try again.")
        return None
    except httpx.RequestError:
        logger.error("API is unreachable: url=%s", API_URL)
        st.error("לא ניתן להתחבר לשירות. / Cannot connect to the service.")
        return None

    if response.status_code == 503:
        logger.warning("API unavailable: path=%s", path)
        st.error("השירות לא זמין כרגע, אפשר לנסות שוב. / The service is temporarily unavailable, please try again.")
        return None
    if response.status_code != 200:
        logger.error("API request failed: path=%s status=%s", path, response.status_code)
        st.error("משהו השתבש, אפשר לנסות שוב. / Something went wrong, please try again.")
        return None

    return response.json()


def handle_message(text: str) -> bool:
    """Send the user's message to the current phase's endpoint and store the reply."""

    st.session_state.display.append({"role": "user", "content": text})
    st.session_state.history.append({"role": "user", "content": text})

    path = "/collect" if st.session_state.phase == "collect" else "/ask"
    payload = {
        "messages": st.session_state.history[-MAX_HISTORY_MESSAGES:],
        "user_info": st.session_state.user_info
    }
    data = call_api(path, payload)
    if data is None:
        return False

    reply = data["reply"]
    st.session_state.display.append({"role": "assistant", "content": reply})
    st.session_state.history.append({"role": "assistant", "content": reply})

    if st.session_state.phase == "collect":
        st.session_state.user_info = data["user_info"]
        if data["confirmed"]:
            logger.info("User details confirmed, moving to Q&A")
            st.session_state.phase = "qa"
            st.session_state.history = []

    return True


RTL_CSS = """
<style>
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] ol,
[data-testid="stChatMessage"] ul,
[data-testid="stChatInput"] textarea {
    direction: rtl;
    unicode-bidi: plaintext;
}

/* User messages on the right, bot messages on the left, like a messaging app */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse;
    margin-left: auto;
    width: fit-content;
    max-width: 80%;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    margin-right: auto;
    width: fit-content;
    max-width: 80%;
}
</style>
"""


def render_sidebar() -> None:
    """Show the confirmed user details and a button to start over."""

    with st.sidebar:
        st.header("פרטי המשתמש / User details")
        if st.session_state.phase == "qa":
            info = st.session_state.user_info
            st.write(f"**{info['first_name']} {info['last_name']}**")
            st.write(f"קופה / HMO: {info['hmo_name']}")
            st.write(f"מסלול / Tier: {info['tier']}")
        else:
            st.write("הפרטים נאספים בשיחה. / Details are collected in the chat.")

        if st.button("שיחה חדשה / New chat"):
            st.session_state.clear()
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="HMO Services Chatbot", page_icon="🏥")
    st.markdown(RTL_CSS, unsafe_allow_html=True)
    init_state()
    render_sidebar()

    st.title("שירותי קופות החולים / HMO Services")
    st.caption("כתבו הודעה כדי להתחיל. / Send a message to start.")

    for message in st.session_state.display:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    text = st.chat_input("הקלידו הודעה... / Type a message...")
    if text:
        with st.chat_message("user"):
            st.markdown(text)
        with st.spinner("רגע... / One moment..."):
            succeeded = handle_message(text)
        if succeeded:
            st.rerun()


main()