"""
PDF 기반 멀티유저 멀티세션 RAG 챗봇 — Supabase Auth + 세션·벡터 + Streamlit

환경 변수(Streamlit Cloud Secrets → os.getenv):
  SUPABASE_URL
  SUPABASE_ANON_KEY 또는 SUPABASE_SERVICE_ROLE_KEY

LLM API 키는 사이드바 상단에서 입력(멀티유저 공유 .env 사용 안 함).
선택: Perplexity(인터넷 검색) 키도 사이드바에서 입력.

DB 스키마: 동일 폴더의 multi-users-ref.sql 실행 (auth.users 연동 + RLS)
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_perplexity import ChatPerplexity
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

try:
    from langchain_anthropic import ChatAnthropic
except ImportError:
    ChatAnthropic = None  # type: ignore

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:
    ChatGoogleGenerativeAI = None  # type: ignore


load_dotenv()

BATCH_SIZE = 10


def setup_page() -> None:
    st.set_page_config(
        page_title="PDF 멀티유저 멀티세션 RAG",
        page_icon="📚",
        layout="wide",
    )


def setup_logging() -> None:
    logs_dir = os.path.join(os.getcwd(), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log_filename = datetime.now().strftime("multisession_%Y%m%d.log")
    log_path = os.path.join(logs_dir, log_filename)
    logger = logging.getLogger()
    logger.setLevel(logging.WARNING)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    )
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.WARNING)
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    for name in (
        "httpx",
        "httpcore",
        "urllib3",
        "openai",
        "langchain",
        "langchain_openai",
    ):
        nl = logging.getLogger(name)
        nl.setLevel(logging.ERROR)
        nl.propagate = False


def inject_css() -> None:
    css = """
    <style>
    h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
    h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
    h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
    .chat-user {
        background-color: #f0f2f6;
        padding: 0.75rem 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .chat-assistant {
        background-color: #fff8fb;
        padding: 0.75rem 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
        border-left: 4px solid #ff69b4;
    }
    .stButton>button {
        background-color: #ff69b4;
        color: white;
        border-radius: 4px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #ff4fa2;
        color: white;
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def get_logo_path() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for base in (script_dir, os.path.join(os.path.dirname(script_dir), "..", "4주차", "code")):
        base = os.path.normpath(base)
        path = os.path.join(base, "대전광역시.png")
        if os.path.exists(path):
            return path
    return ""


def render_header() -> None:
    cols = st.columns([1, 2, 1])
    with cols[0]:
        logo_path = get_logo_path()
        if logo_path:
            st.image(logo_path, width=180)
        else:
            st.markdown("<div style='font-size:3rem'>📚</div>", unsafe_allow_html=True)
    with cols[1]:
        title_html = """
        <div style="text-align:center; font-size:2.6rem !important; font-weight:700;">
            <span style="color:#1f77b4;">PDF 기반 멀티유저</span>
            <span style="color:#ffd700;"> 멀티세션 RAG 챗봇</span>
        </div>
        """
        st.markdown(title_html, unsafe_allow_html=True)
    with cols[2]:
        st.write("")


def get_supabase_credentials() -> Tuple[str, str]:
    url = os.getenv("SUPABASE_URL", "").strip()
    key = (
        os.getenv("SUPABASE_ANON_KEY", "").strip()
        or os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    )
    if not url or not key:
        raise RuntimeError(
            "SUPABASE_URL 과 SUPABASE_ANON_KEY (또는 SUPABASE_SERVICE_ROLE_KEY)를 "
            "환경 변수 또는 Streamlit Secrets에 설정해 주세요."
        )
    return url, key


def create_supabase_client() -> Client:
    url, key = get_supabase_credentials()
    client = create_client(url, key)
    at = st.session_state.get("sb_access_token")
    rt = st.session_state.get("sb_refresh_token")
    if at and rt:
        try:
            client.auth.set_session(at, rt)
        except Exception as e:
            logging.warning("Supabase 세션 복원 실패: %s", e)
            st.session_state.sb_access_token = None
            st.session_state.sb_refresh_token = None
    return client


def get_logged_in_user_id(client: Client) -> Optional[str]:
    try:
        sess = client.auth.get_session()
        if sess is not None and getattr(sess, "user", None) is not None:
            uid = getattr(sess.user, "id", None)
            if uid:
                return str(uid)
    except Exception:
        pass
    try:
        resp = client.auth.get_user()
        if resp is not None and getattr(resp, "user", None) is not None:
            uid = getattr(resp.user, "id", None)
            if uid:
                return str(uid)
    except Exception:
        pass
    return None


def init_session_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "conversation_memory" not in st.session_state:
        st.session_state.conversation_memory = []
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []
    if "model_name" not in st.session_state:
        st.session_state.model_name = "gpt-4o-mini"
    if "internet_option" not in st.session_state:
        st.session_state.internet_option = "사용 안 함"
    if "rag_option" not in st.session_state:
        st.session_state.rag_option = "사용 안 함"
    if "current_session_id" not in st.session_state:
        st.session_state.current_session_id = None
    if "_ms_prev_session_key" not in st.session_state:
        st.session_state._ms_prev_session_key = None
    if "show_vectordb_panel" not in st.session_state:
        st.session_state.show_vectordb_panel = False
    if "sb_access_token" not in st.session_state:
        st.session_state.sb_access_token = None
    if "sb_refresh_token" not in st.session_state:
        st.session_state.sb_refresh_token = None


def remove_separators(text: str) -> str:
    text = re.sub(r"~~.*?~~", "", text, flags=re.DOTALL)
    lines = text.splitlines()
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped in ("---", "===", "___"):
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def format_system_instruction() -> str:
    return (
        "당신은 업로드된 문서와 일반 지식을 바탕으로 도움을 주는 한국어 전문 챗봇입니다. "
        "모든 답변은 반드시 마크다운 헤딩을 사용하여 구조화해야 합니다.\n"
        "- 주요 주제는 # (H1)\n"
        "- 세부 내용은 ## (H2)\n"
        "- 구체적 설명은 ### (H3)\n"
        "답변은 모두 존댓말을 사용하고, 완전한 문장으로 서술해 주세요.\n"
        "구분선(---, ===, ___)과 취소선(~~텍스트~~)은 사용하지 마세요.\n"
        "참조 표시나 출처 문구도 포함하지 마세요."
    )


def get_llm(model_name: str, temperature: float = 0.7) -> Any:
    if model_name == "gpt-4o-mini":
        return ChatOpenAI(model="gpt-4o-mini", temperature=temperature)
    if model_name == "claude-sonnet-4-5":
        if ChatAnthropic is None:
            raise RuntimeError("langchain-anthropic 패키지가 설치되어 있지 않습니다.")
        return ChatAnthropic(model="claude-sonnet-4-5", temperature=temperature)
    if model_name == "gemini-3-pro-preview":
        if ChatGoogleGenerativeAI is None:
            raise RuntimeError("langchain-google-genai 패키지가 설치되어 있지 않습니다.")
        return ChatGoogleGenerativeAI(model="gemini-3-pro-preview", temperature=temperature)
    raise ValueError(f"지원하지 않는 모델입니다: {model_name}")


def chunk_text_from_llm_chunk(chunk: Any) -> str:
    if chunk is None:
        return ""
    if hasattr(chunk, "content"):
        c = getattr(chunk, "content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            parts: List[str] = []
            for block in c:
                if isinstance(block, str):
                    parts.append(block)
                elif hasattr(block, "text"):
                    parts.append(str(getattr(block, "text", "") or ""))
                elif isinstance(block, dict) and "text" in block:
                    parts.append(str(block["text"]))
            return "".join(parts)
    if isinstance(chunk, str):
        return chunk
    return ""


def stream_llm_response(llm: Any, messages: List[Dict[str, str]]) -> str:
    full_text = ""
    placeholder = st.empty()
    try:
        for chunk in llm.stream(messages):
            full_text += chunk_text_from_llm_chunk(chunk)
            placeholder.markdown(remove_separators(full_text))
    except Exception as e:
        logging.error("LLM 스트리밍 중 오류: %s", e)
        placeholder.markdown("답변 생성 중 오류가 발생했습니다. 잠시 후 다시 시도해 주시기 바랍니다.")
    return remove_separators(full_text)


def build_chat_history_messages(max_turns: int = 50, drop_trailing_user: bool = True) -> List[Dict[str, str]]:
    raw = st.session_state.conversation_memory[-max_turns:]
    cleaned: List[Dict[str, str]] = []
    last_role: Optional[str] = None
    for turn in raw:
        role = (turn.get("role") or "").strip()
        if role not in ("user", "assistant"):
            continue
        content = str(turn.get("content", "") or "")
        if not content.strip():
            continue
        if last_role == role and cleaned:
            cleaned[-1] = {"role": role, "content": content}
        else:
            cleaned.append({"role": role, "content": content})
        last_role = role
    if drop_trailing_user and cleaned and cleaned[-1]["role"] == "user":
        cleaned = cleaned[:-1]
    return cleaned


def list_sessions(client: Client, user_id: str) -> List[Dict[str, Any]]:
    try:
        res = (
            client.table("chat_sessions")
            .select("id,title,created_at,updated_at")
            .eq("user_id", user_id)
            .order("updated_at", desc=True)
            .execute()
        )
        return list(res.data or [])
    except Exception as e:
        logging.error("세션 목록 조회 실패: %s", e)
        return []


def ensure_session_row(client: Client, user_id: str) -> str:
    if st.session_state.current_session_id:
        return str(st.session_state.current_session_id)
    row = (
        client.table("chat_sessions")
        .insert({"title": "새 세션", "user_id": user_id})
        .execute()
    )
    if not row.data:
        raise RuntimeError("세션 생성에 실패했습니다.")
    sid = str(row.data[0]["id"])
    st.session_state.current_session_id = sid
    return sid


def replace_messages_for_session(client: Client, session_id: str) -> None:
    client.table("chat_messages").delete().eq("session_id", session_id).execute()
    rows = []
    for i, turn in enumerate(st.session_state.chat_history):
        role = turn.get("role")
        if role not in ("user", "assistant"):
            continue
        content = str(turn.get("content", "") or "")
        if not content.strip():
            continue
        rows.append(
            {
                "session_id": session_id,
                "role": role,
                "content": content,
                "turn_order": i,
            }
        )
    if rows:
        client.table("chat_messages").insert(rows).execute()


def auto_save_session(client: Client, user_id: str) -> None:
    if not st.session_state.chat_history and not st.session_state.current_session_id:
        return
    sid = ensure_session_row(client, user_id)
    replace_messages_for_session(client, sid)
    client.table("chat_sessions").update({"updated_at": datetime.utcnow().isoformat()}).eq(
        "id", sid
    ).execute()
    maybe_update_session_title_llm(client, sid)


def maybe_update_session_title_llm(client: Client, session_id: str) -> None:
    hist = st.session_state.chat_history
    if len(hist) < 2:
        return
    first_user = next((h for h in hist if h.get("role") == "user"), None)
    first_asst = next((h for h in hist if h.get("role") == "assistant"), None)
    if not first_user or not first_asst:
        return
    try:
        cur = (
            client.table("chat_sessions")
            .select("title")
            .eq("id", session_id)
            .single()
            .execute()
        )
        title = (cur.data or {}).get("title") or ""
        if title and title not in ("새 세션", "임시 세션"):
            return
    except Exception:
        pass
    try:
        llm = get_llm("gpt-4o-mini", temperature=0.3)
        q = str(first_user.get("content", ""))[:2000]
        a = str(first_asst.get("content", ""))[:2000]
        msg = [
            {
                "role": "user",
                "content": (
                    "다음은 챗봇의 첫 질문과 첫 답변입니다. "
                    "30자 이내의 간결한 한국어 세션 제목을 한 줄로만 출력하세요. "
                    "따옴표나 부가 설명 없이 제목 텍스트만.\n\n"
                    f"질문: {q}\n\n답변: {a}"
                ),
            }
        ]
        out = llm.invoke(msg)
        new_title = remove_separators(
            getattr(out, "content", str(out) or "").strip().split("\n")[0][:80]
        )
        if new_title:
            client.table("chat_sessions").update({"title": new_title}).eq("id", session_id).execute()
    except Exception as e:
        logging.warning("세션 제목 자동 생성 실패: %s", e)


def load_session_into_ui(client: Client, session_id: str) -> None:
    st.session_state.current_session_id = session_id
    res = (
        client.table("chat_messages")
        .select("role,content,turn_order")
        .eq("session_id", session_id)
        .order("turn_order")
        .execute()
    )
    rows = res.data or []
    st.session_state.chat_history = [
        {"role": r["role"], "content": r["content"]} for r in rows
    ]
    st.session_state.conversation_memory = [dict(x) for x in st.session_state.chat_history]
    try:
        vres = (
            client.table("vector_documents")
            .select("file_name")
            .eq("session_id", session_id)
            .execute()
        )
        names = sorted({str(r.get("file_name") or "") for r in (vres.data or []) if r.get("file_name")})
        st.session_state.processed_files = names
    except Exception:
        st.session_state.processed_files = []


def delete_session_db(client: Client, session_id: str) -> None:
    client.table("chat_sessions").delete().eq("id", session_id).execute()


def embed_texts(embeddings: OpenAIEmbeddings, texts: List[str]) -> List[List[float]]:
    return embeddings.embed_documents(texts)


def persist_pdf_to_supabase(
    client: Client,
    session_id: str,
    uploaded_files: List[Any],
    embeddings: OpenAIEmbeddings,
) -> List[str]:
    if not uploaded_files:
        return []
    docs: List[Document] = []
    file_names: List[str] = []
    for uploaded in uploaded_files:
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getvalue() if hasattr(uploaded, "getvalue") else uploaded.read())
                tmp_path = tmp.name
            name = getattr(uploaded, "name", "document.pdf")
            loader = PyPDFLoader(tmp_path)
            file_docs = loader.load()
            for d in file_docs:
                d.metadata = d.metadata or {}
                d.metadata["source"] = name
                d.metadata["file_name"] = name
            docs.extend(file_docs)
            file_names.append(name)
        except Exception as e:
            logging.error("PDF 처리 중 오류: %s", e)
        finally:
            if tmp_path:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
    if not docs:
        return []
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    split_docs = splitter.split_documents(docs)
    texts = [d.page_content for d in split_docs]
    metas = [d.metadata for d in split_docs]
    all_rows: List[Dict[str, Any]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[i : i + BATCH_SIZE]
        batch_meta = metas[i : i + BATCH_SIZE]
        vectors = embed_texts(embeddings, batch_texts)
        for text, vec, meta in zip(batch_texts, vectors, batch_meta):
            fn = str(meta.get("file_name") or meta.get("source") or "unknown.pdf")
            safe_meta = {k: str(v) for k, v in (meta or {}).items() if v is not None}
            all_rows.append(
                {
                    "session_id": session_id,
                    "content": text,
                    "embedding": vec,
                    "file_name": fn,
                    "metadata": safe_meta,
                }
            )
    for i in range(0, len(all_rows), BATCH_SIZE):
        batch = all_rows[i : i + BATCH_SIZE]
        client.table("vector_documents").insert(batch).execute()
    return sorted(set(file_names))


def retrieve_with_rpc(
    client: Client,
    embeddings: OpenAIEmbeddings,
    query: str,
    session_id: str,
    k: int = 10,
) -> List[Document]:
    qvec = embeddings.embed_query(query)
    try:
        res = client.rpc(
            "match_vector_documents",
            {
                "query_embedding": qvec,
                "match_count": k,
                "filter_session_id": session_id,
            },
        ).execute()
        out: List[Document] = []
        for row in res.data or []:
            meta = dict(row.get("metadata") or {})
            meta["file_name"] = row.get("file_name")
            out.append(
                Document(page_content=str(row.get("content") or ""), metadata=meta)
            )
        return out
    except Exception as e:
        logging.error("RPC 검색 실패, 대체 조회 시도: %s", e)
        return retrieve_fallback(client, query, session_id, k, embeddings)


def retrieve_fallback(
    client: Client,
    query: str,
    session_id: str,
    k: int,
    embeddings: OpenAIEmbeddings,
) -> List[Document]:
    res = (
        client.table("vector_documents")
        .select("content,file_name,metadata,embedding")
        .eq("session_id", session_id)
        .limit(200)
        .execute()
    )
    rows = res.data or []
    if not rows:
        return []
    try:
        import math

        q = embeddings.embed_query(query)
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for row in rows:
            emb = row.get("embedding")
            if isinstance(emb, str):
                try:
                    emb = json.loads(emb)
                except json.JSONDecodeError:
                    continue
            if not isinstance(emb, list) or len(emb) != len(q):
                continue
            dot = sum(float(a) * float(b) for a, b in zip(q, emb))
            na = math.sqrt(sum(float(a) * float(a) for a in q))
            nb = math.sqrt(sum(float(b) * float(b) for b in emb))
            sim = dot / (na * nb) if na and nb else 0.0
            scored.append((sim, row))
        scored.sort(key=lambda x: x[0], reverse=True)
        docs: List[Document] = []
        for _, row in scored[:k]:
            meta = dict(row.get("metadata") or {})
            meta["file_name"] = row.get("file_name")
            docs.append(Document(page_content=str(row.get("content") or ""), metadata=meta))
        return docs
    except Exception as e2:
        logging.error("대체 검색 실패: %s", e2)
        return []


def rag_answer_stream(
    client: Client,
    user_input: str,
    llm: Any,
    session_id: str,
    embeddings: OpenAIEmbeddings,
) -> str:
    docs = retrieve_with_rpc(client, embeddings, user_input, session_id, k=10)
    if not docs:
        return (
            "RAG가 활성화되어 있으나 현재 세션에 저장된 벡터 문서가 없습니다. "
            "사이드바에서 PDF를 업로드하고 처리해 주세요."
        )
    context_texts = "\n\n".join(d.page_content for d in docs)
    system_instruction = format_system_instruction()
    rag_prompt = (
        f"{system_instruction}\n\n"
        "아래는 참고용 문서 내용입니다. 문서를 우선 참고하여 답변해 주세요.\n\n"
        f"{context_texts}\n\n"
        f"질문: {user_input}"
    )
    history_messages = build_chat_history_messages(50, drop_trailing_user=True)
    messages = [
        {"role": "system", "content": system_instruction},
        *history_messages,
        {"role": "user", "content": rag_prompt},
    ]
    return stream_llm_response(llm, messages)


def direct_llm_answer_stream(user_input: str, llm: Any) -> str:
    system_instruction = format_system_instruction()
    history_messages = build_chat_history_messages(50, drop_trailing_user=True)
    messages = [
        {"role": "system", "content": system_instruction},
        *history_messages,
        {"role": "user", "content": user_input},
    ]
    return stream_llm_response(llm, messages)


def perplexity_search_stream(user_input: str) -> str:
    api_key = os.getenv("PERPLEXITY_API_KEY")
    if not api_key:
        raise RuntimeError("PERPLEXITY_API_KEY 환경 변수가 설정되어 있지 않습니다.")
    system_prompt = format_system_instruction()
    chat = ChatPerplexity(model="sonar", temperature=0.7, api_key=api_key)
    history_messages = build_chat_history_messages(50, drop_trailing_user=True)
    messages = [
        {"role": "system", "content": system_prompt},
        *history_messages,
        {"role": "user", "content": user_input},
    ]
    return stream_llm_response(chat, messages)


def generate_followup_questions_llm(user_input: str, answer_snippet: str, llm: Any) -> str:
    base_title = "💡 다음에 물어볼 수 있는 질문들"
    try:
        messages = [
            {
                "role": "user",
                "content": (
                    "사용자 질문과 챗봇 답변 일부를 바탕으로, "
                    "이어서 물어보면 좋은 후속 질문을 정확히 3개만 한국어로 작성하세요. "
                    "형식: 각 줄에 '1. ', '2. ', '3. ' 로 시작.\n\n"
                    f"질문: {user_input[:1500]}\n\n답변 일부: {answer_snippet[:2000]}"
                ),
            }
        ]
        out = llm.invoke(messages)
        body = remove_separators(getattr(out, "content", str(out) or "").strip())
        return f"### {base_title}\n{body}"
    except Exception as e:
        logging.warning("후속 질문 생성 실패: %s", e)
        lines = [
            f"### {base_title}",
            f"1. {user_input}에 대해 좀 더 구체적인 예시를 들어 주실 수 있나요?",
            "2. 관련 규정이나 절차를 더 알고 싶습니다.",
            "3. 실무에서 주의할 점이 있다면 알려 주세요.",
        ]
        return "\n".join(lines)


def copy_session_snapshot_insert(
    client: Client, source_session_id: str, user_id: str
) -> Optional[str]:
    hist = st.session_state.chat_history
    if not hist:
        st.warning("저장할 대화 내용이 없습니다.")
        return None
    first_user = next((h for h in hist if h.get("role") == "user"), None)
    first_asst = next((h for h in hist if h.get("role") == "assistant"), None)
    title = "새 세션"
    if first_user and first_asst:
        try:
            llm = get_llm("gpt-4o-mini", temperature=0.3)
            q = str(first_user.get("content", ""))[:2000]
            a = str(first_asst.get("content", ""))[:2000]
            msg = [
                {
                    "role": "user",
                    "content": (
                        "다음 첫 질문과 첫 답변을 요약해 30자 이내 한국어 세션 제목을 한 줄만 출력.\n\n"
                        f"질문: {q}\n\n답변: {a}"
                    ),
                }
            ]
            out = llm.invoke(msg)
            title = remove_separators(
                getattr(out, "content", str(out) or "").strip().split("\n")[0][:80]
            ) or title
        except Exception as e:
            logging.warning("세션 제목 생성 실패: %s", e)
    ins = client.table("chat_sessions").insert({"title": title, "user_id": user_id}).execute()
    if not ins.data:
        st.error("세션 INSERT에 실패했습니다.")
        return None
    new_id = str(ins.data[0]["id"])
    rows = []
    for i, turn in enumerate(hist):
        role = turn.get("role")
        if role not in ("user", "assistant"):
            continue
        rows.append(
            {
                "session_id": new_id,
                "role": role,
                "content": str(turn.get("content", "")),
                "turn_order": i,
            }
        )
    if rows:
        client.table("chat_messages").insert(rows).execute()
    try:
        vres = (
            client.table("vector_documents")
            .select("content,embedding,file_name,metadata")
            .eq("session_id", source_session_id)
            .execute()
        )
        vrows = vres.data or []
        batch_insert: List[Dict[str, Any]] = []
        for row in vrows:
            batch_insert.append(
                {
                    "session_id": new_id,
                    "content": row["content"],
                    "embedding": row["embedding"],
                    "file_name": row["file_name"],
                    "metadata": row.get("metadata") or {},
                }
            )
        for i in range(0, len(batch_insert), BATCH_SIZE):
            client.table("vector_documents").insert(batch_insert[i : i + BATCH_SIZE]).execute()
    except Exception as e:
        logging.error("벡터 복제 중 오류: %s", e)
        st.warning("대화는 저장되었으나 벡터 복제 중 오류가 있었습니다.")
    st.success(f"새 세션으로 저장되었습니다. (ID: {new_id[:8]}…)")
    return new_id


def get_vectordb_file_names(client: Client, session_id: Optional[str]) -> List[str]:
    if not session_id:
        return []
    res = (
        client.table("vector_documents")
        .select("file_name")
        .eq("session_id", session_id)
        .execute()
    )
    return sorted({str(r["file_name"]) for r in (res.data or []) if r.get("file_name")})


def render_sidebar(client: Client) -> Tuple[Optional[str], Dict[str, Any], Optional[OpenAIEmbeddings]]:
    embeddings: Optional[OpenAIEmbeddings] = None
    empty_opts: Dict[str, Any] = {
        "model_name": st.session_state.model_name,
        "internet_option": st.session_state.internet_option,
        "rag_option": st.session_state.rag_option,
    }

    with st.sidebar:
        st.markdown("### API 키")
        st.caption("멀티유저 환경용 — OpenAI / Anthropic / Gemini 키를 여기에 입력하세요.")
        st.text_input("OpenAI API Key", type="password", key="mu_openai_key")
        st.text_input("Anthropic API Key", type="password", key="mu_anthropic_key")
        st.text_input("Google (Gemini) API Key", type="password", key="mu_google_key")
        st.text_input("Perplexity API Key (인터넷 검색, 선택)", type="password", key="mu_perplexity_key")

        if st.session_state.get("mu_openai_key"):
            os.environ["OPENAI_API_KEY"] = str(st.session_state.mu_openai_key).strip()
        if st.session_state.get("mu_anthropic_key"):
            os.environ["ANTHROPIC_API_KEY"] = str(st.session_state.mu_anthropic_key).strip()
        if st.session_state.get("mu_google_key"):
            os.environ["GOOGLE_API_KEY"] = str(st.session_state.mu_google_key).strip()
        if st.session_state.get("mu_perplexity_key"):
            os.environ["PERPLEXITY_API_KEY"] = str(st.session_state.mu_perplexity_key).strip()

        st.divider()
        st.subheader("로그인 / 회원가입")
        user_id = get_logged_in_user_id(client)
        if not user_id:
            login_email = st.text_input("로그인 ID (이메일)", key="mu_login_email")
            login_pw = st.text_input("비밀번호", type="password", key="mu_login_pw")
            bc1, bc2 = st.columns(2)
            with bc1:
                if st.button("로그인", key="mu_btn_signin", width="stretch"):
                    try:
                        r = client.auth.sign_in_with_password(
                            {"email": login_email.strip(), "password": login_pw}
                        )
                        if r.session:
                            st.session_state.sb_access_token = r.session.access_token
                            st.session_state.sb_refresh_token = r.session.refresh_token
                            st.rerun()
                        else:
                            st.error("세션을 받지 못했습니다.")
                    except Exception as e:
                        st.error(str(e))
            with bc2:
                if st.button("회원가입", key="mu_btn_signup", width="stretch"):
                    try:
                        client.auth.sign_up(
                            {"email": login_email.strip(), "password": login_pw}
                        )
                        st.success(
                            "가입 요청이 완료되었습니다. "
                            "프로젝트에서 이메일 확인을 켠 경우 메일 인증 후 로그인하세요."
                        )
                    except Exception as e:
                        st.error(str(e))
            st.info("로그인 후 세션 저장·RAG·채팅을 사용할 수 있습니다.")
            logo_path = get_logo_path()
            if logo_path:
                st.image(logo_path, width="stretch")
            return None, empty_opts, None

        st.success("로그인됨")
        if st.button("로그아웃", key="mu_btn_signout", width="stretch"):
            try:
                client.auth.sign_out()
            except Exception:
                pass
            st.session_state.sb_access_token = None
            st.session_state.sb_refresh_token = None
            st.session_state.current_session_id = None
            st.session_state._ms_prev_session_key = None
            st.session_state.chat_history = []
            st.session_state.conversation_memory = []
            st.session_state.processed_files = []
            if "mu_session_select_idx" in st.session_state:
                del st.session_state.mu_session_select_idx
            st.rerun()

        if os.getenv("OPENAI_API_KEY"):
            try:
                embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            except Exception as e:
                st.warning(f"임베딩 초기화 실패: {e}")
        else:
            st.warning("OpenAI API 키를 입력해 주세요. (임베딩·RAG·일부 제목 생성에 필요)")

        logo_path = get_logo_path()
        if logo_path:
            st.image(logo_path, width="stretch")
        st.subheader("설정")

        model_name = st.radio(
            "LLM 모델 선택",
            options=["gpt-4o-mini", "gemini-3-pro-preview", "claude-sonnet-4-5"],
            index=["gpt-4o-mini", "gemini-3-pro-preview", "claude-sonnet-4-5"].index(
                st.session_state.model_name
            )
            if st.session_state.model_name
            in ["gpt-4o-mini", "gemini-3-pro-preview", "claude-sonnet-4-5"]
            else 0,
            key="model_name_radio_mu",
        )
        st.session_state.model_name = model_name

        internet_option = st.radio(
            "인터넷 검색 선택",
            options=["사용 안 함", "Perplexity 사용"],
            index=["사용 안 함", "Perplexity 사용"].index(st.session_state.internet_option),
            key="internet_option_radio_mu",
        )
        st.session_state.internet_option = internet_option

        rag_option = st.radio(
            "RAG (PDF 검색) 선택",
            options=["사용 안 함", "RAG 사용"],
            index=["사용 안 함", "RAG 사용"].index(st.session_state.rag_option),
            key="rag_option_radio_mu",
        )
        st.session_state.rag_option = rag_option

        st.divider()
        st.subheader("세션 관리")
        sessions = list_sessions(client, user_id)
        # (key, label) — key == "__draft__" 이면 새 대화(자동 저장 시 DB 세션 생성)
        options: List[Tuple[str, str]] = [("__draft__", "— 새 대화 —")]
        for s in sessions:
            sid = str(s["id"])
            title = str(s.get("title") or "제목 없음")
            created = str(s.get("updated_at") or s.get("created_at") or "")[:19]
            options.append((sid, f"{title} · {created}"))

        if len(options) <= 1:
            st.caption("저장된 세션이 없습니다. 대화·PDF 처리 시 세션이 자동 생성·저장됩니다.")

        keys_sel = [x[0] for x in options]
        labels = [x[1] for x in options]

        cur = st.session_state.current_session_id
        if cur and cur in keys_sel:
            default_idx = keys_sel.index(cur)
        else:
            default_idx = 0

        choice_idx = st.selectbox(
            "세션 선택 (다른 항목으로 바꾸면 자동 로드)",
            range(len(labels)),
            index=min(default_idx, len(labels) - 1),
            format_func=lambda i: labels[i],
            key="mu_session_select_idx",
        )
        chosen_key = keys_sel[choice_idx]

        prev_key = st.session_state.get("_ms_prev_session_key")
        if prev_key is not None and prev_key != chosen_key:
            if chosen_key == "__draft__":
                st.session_state.current_session_id = None
                st.session_state.chat_history = []
                st.session_state.conversation_memory = []
                st.session_state.processed_files = []
            else:
                load_session_into_ui(client, chosen_key)
        st.session_state._ms_prev_session_key = chosen_key

        chosen_id = None if chosen_key == "__draft__" else chosen_key

        c1, c2 = st.columns(2)
        with c1:
            if st.button("세션저장", width="stretch"):
                src = st.session_state.current_session_id
                if not src and st.session_state.chat_history:
                    src = ensure_session_row(client, user_id)
                if not src and chosen_id:
                    src = chosen_id
                if not src:
                    st.warning("먼저 대화를 시작하거나 세션을 선택하세요.")
                else:
                    copy_session_snapshot_insert(client, src, user_id)
        with c2:
            if st.button("세션로드", width="stretch"):
                if not chosen_id or chosen_key == "__draft__":
                    st.warning("로드할 세션을 목록에서 선택하세요.")
                else:
                    load_session_into_ui(client, chosen_id)
                    st.success("세션을 불러왔습니다.")
                    st.rerun()

        c3, c4 = st.columns(2)
        with c3:
            if st.button("세션삭제", width="stretch"):
                target = st.session_state.current_session_id or chosen_id
                if not target:
                    st.warning("삭제할 세션을 선택하세요.")
                else:
                    delete_session_db(client, target)
                    st.session_state.current_session_id = None
                    st.session_state.chat_history = []
                    st.session_state.conversation_memory = []
                    st.session_state.processed_files = []
                    st.session_state._ms_prev_session_key = None
                    st.success("세션이 삭제되었습니다.")
                    st.rerun()
        with c4:
            if st.button("화면초기화", width="stretch"):
                st.session_state.chat_history = []
                st.session_state.conversation_memory = []
                st.session_state.processed_files = []
                st.session_state.current_session_id = None
                st.session_state._ms_prev_session_key = None
                if "mu_session_select_idx" in st.session_state:
                    del st.session_state.mu_session_select_idx
                st.success("화면이 초기화되었습니다.")
                st.rerun()

        if st.button("vectordb"):
            st.session_state.show_vectordb_panel = True

        st.divider()
        uploaded_files = st.file_uploader(
            "PDF 파일 업로드",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if st.button("파일 처리하기"):
            try:
                if embeddings is None:
                    st.error("OpenAI API 키로 임베딩을 초기화한 뒤 PDF를 처리할 수 있습니다.")
                else:
                    sid = ensure_session_row(client, user_id)
                    names = persist_pdf_to_supabase(
                        client, sid, list(uploaded_files or []), embeddings
                    )
                    st.session_state.processed_files = sorted(
                        set(st.session_state.processed_files or []) | set(names)
                    )
                    auto_save_session(client, user_id)
                    if names:
                        st.success("PDF 처리 및 Supabase 벡터 저장이 완료되었습니다.")
                    else:
                        st.warning("처리할 수 있는 PDF가 없습니다.")
            except Exception as e:
                logging.error("파일 처리 오류: %s", e)
                st.error(str(e))

        if st.session_state.processed_files:
            st.markdown("**처리된 파일 목록 (현재 세션)**")
            for name in st.session_state.processed_files:
                st.text(f"- {name}")

        if st.button("대화 초기화", key="btn_reset_chat_only"):
            st.session_state.chat_history = []
            st.session_state.conversation_memory = []
            st.rerun()

        st.markdown("**현재 설정**")
        st.text(
            f"모델: {st.session_state.model_name}\n"
            f"인터넷: {st.session_state.internet_option}\n"
            f"RAG: {st.session_state.rag_option}\n"
            f"현재 세션 ID: {st.session_state.current_session_id or '없음'}\n"
            f"대화 수: {len(st.session_state.chat_history)}\n"
            f"사용자 ID: {user_id[:8]}…"
        )

    return (
        user_id,
        {
            "model_name": st.session_state.model_name,
            "internet_option": st.session_state.internet_option,
            "rag_option": st.session_state.rag_option,
        },
        embeddings,
    )


def render_chat_history() -> None:
    for turn in st.session_state.chat_history:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        with st.chat_message("user" if role == "user" else "assistant"):
            st.markdown(content)


def main() -> None:
    setup_page()
    setup_logging()
    inject_css()
    init_session_state()

    try:
        client = create_supabase_client()
    except Exception as e:
        st.error(str(e))
        st.stop()

    render_header()
    user_id, options, embeddings = render_sidebar(client)

    if not user_id:
        st.stop()

    if not os.getenv("OPENAI_API_KEY"):
        st.error("사이드바 상단에 OpenAI API 키를 입력해 주세요.")
        st.stop()

    if embeddings is None:
        st.error("OpenAI 임베딩을 초기화할 수 없습니다. API 키를 확인해 주세요.")
        st.stop()

    if st.session_state.show_vectordb_panel:
        st.session_state.show_vectordb_panel = False
        sid = st.session_state.current_session_id
        names = get_vectordb_file_names(client, sid)
        with st.expander("현재 세션 vectordb 파일명", expanded=True):
            if not sid:
                st.info("활성 세션이 없습니다. PDF 처리 또는 세션 로드 후 확인하세요.")
            elif not names:
                st.info("이 세션에 저장된 벡터 문서가 없습니다.")
            else:
                for n in names:
                    st.markdown(f"- `{n}`")

    render_chat_history()

    user_input = st.chat_input("문서에 대해 무엇이든 물어보세요.")
    if not user_input:
        return

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.conversation_memory.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    assistant_text = ""
    with st.chat_message("assistant"):
        try:
            streamed = False
            sid = ensure_session_row(client, user_id)
            if options["internet_option"] == "Perplexity 사용":
                assistant_text = perplexity_search_stream(user_input)
            else:
                llm = get_llm(options["model_name"], temperature=0.7)
                if options["rag_option"] == "RAG 사용":
                    assistant_text = rag_answer_stream(
                        client, user_input, llm, sid, embeddings
                    )
                    streamed = True
                else:
                    assistant_text = direct_llm_answer_stream(user_input, llm)
                    streamed = True

            fu_llm = get_llm("gpt-4o-mini", temperature=0.5)
            followups = generate_followup_questions_llm(user_input, assistant_text, fu_llm)
            if streamed:
                st.markdown(followups)
                assistant_record = remove_separators(assistant_text + "\n\n" + followups)
            else:
                combined = remove_separators(assistant_text + "\n\n" + followups)
                st.markdown(combined)
                assistant_record = combined
        except Exception as e:
            logging.error("답변 생성 중 오류: %s", e)
            error_msg = "답변 생성 중 오류가 발생했습니다. 잠시 후 다시 시도해 주시기 바랍니다."
            st.markdown(error_msg)
            assistant_record = error_msg

    st.session_state.chat_history.append({"role": "assistant", "content": assistant_record})
    st.session_state.conversation_memory.append(
        {"role": "assistant", "content": assistant_record}
    )
    try:
        auto_save_session(client, user_id)
    except Exception as e:
        logging.error("자동 저장 실패: %s", e)


if __name__ == "__main__":
    main()
