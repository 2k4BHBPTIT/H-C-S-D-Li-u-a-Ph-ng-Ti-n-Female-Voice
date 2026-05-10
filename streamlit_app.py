import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

# Allow importing modules from ./src when running from project root
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from main import VoiceRetrievalSystem  # noqa: E402


st.set_page_config(
    page_title="Voice Retrieval System",
    page_icon="🔎",
    layout="wide",
)


@st.cache_resource
def get_system() -> VoiceRetrievalSystem:
    return VoiceRetrievalSystem()


def _save_uploaded_file(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(uploaded_file.getbuffer())
        return f.name


def _resolve_result_audio_path(meta: dict) -> str | None:
    """
    Resolve a playable audio path for a search result.
    Priority:
    1) MongoDB metadata `filepath` if available
    2) PROJECT_ROOT/data/<filename> fallback (useful when MongoDB is not used)
    """
    if not meta:
        return None

    fp = meta.get("filepath")
    if isinstance(fp, str) and fp and os.path.isfile(fp):
        return fp

    fn = meta.get("filename")
    if isinstance(fn, str) and fn:
        candidate = PROJECT_ROOT / "data" / fn
        if candidate.is_file():
            return str(candidate)

    return None


def page_index(system: VoiceRetrievalSystem) -> None:
    st.subheader("Index audio directory")
    st.caption("Nhập đường dẫn thư mục chứa file .wav/.mp3/.flac để tạo FAISS index.")

    directory = st.text_input("Directory path", value=str(PROJECT_ROOT / "data"))
    col1, col2 = st.columns([1, 3])
    with col1:
        start = st.button("Start indexing", type="primary")
    with col2:
        st.write("Index sẽ được lưu ở `index/speaker_index.index`.")

    if start:
        if not directory or not os.path.isdir(directory):
            st.error("Directory không tồn tại hoặc không hợp lệ.")
            return

        log_box = st.empty()
        logs = []

        def _log(msg: str) -> None:
            logs.append(msg)
            log_box.code("\n".join(logs[-200:]))

        _log(f"Found directory: {directory}")
        try:
            # The underlying code prints to stdout; we show high-level progress here.
            system.index_directory(directory)
            _log("Indexing complete.")
            st.success("Indexing complete.")
        except Exception as e:
            _log(f"ERROR: {e}")
            st.exception(e)


def page_search(system: VoiceRetrievalSystem) -> None:
    st.subheader("Search similar voices")
    st.caption("Upload 1 file audio để tìm Top-K gần nhất trong FAISS index.")

    top_k = st.slider("Top K", min_value=1, max_value=20, value=5, step=1)
    uploaded = st.file_uploader("Audio file (.wav/.mp3/.flac)", type=["wav", "mp3", "flac"])

    col1, col2 = st.columns([1, 2])
    with col1:
        run = st.button("Search", type="primary", disabled=uploaded is None)
    with col2:
        st.write("Nếu chưa index, hãy chạy tab **Index** trước.")

    if run and uploaded is not None:
        tmp_path = _save_uploaded_file(uploaded)
        try:
            with st.expander("Uploaded file analysis", expanded=True):
                try:
                    analysis = system.preprocessor.analyze(tmp_path)
                    st.json(analysis)
                    st.caption(
                        "Các chỉ số này dùng để kiểm tra chất lượng audio (thời lượng, tỉ lệ tiếng nói, clipping, mức năng lượng)."
                    )
                except Exception as e:
                    st.warning(f"Không phân tích được file upload: {e}")

            results = system.search_voice(tmp_path, top_k=top_k)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        if not results:
            st.warning("Không có kết quả (có thể file không có tiếng nói hoặc index rỗng).")
            return

        st.markdown("### Results")
        for i, r in enumerate(results, start=1):
            meta = r.get("metadata") or {}
            filename = meta.get("filename", "Unknown")
            st.write(f"**{i}.** score={r['score']:.4f} | id={r['id']} | file={filename}")

            audio_path = _resolve_result_audio_path(meta)
            if audio_path:
                try:
                    with open(audio_path, "rb") as f:
                        audio_bytes = f.read()
                    st.audio(audio_bytes, format=f"audio/{Path(audio_path).suffix.lstrip('.').lower() or 'wav'}")
                except Exception as e:
                    st.caption(f"Không phát được audio: {e}")
            else:
                st.caption("Không tìm thấy đường dẫn audio để phát (thiếu `filepath` hoặc file không nằm trong `data/`).")


def main() -> None:
    st.title("Advanced Female Voice Retrieval System")

    system = get_system()

    tab_index, tab_search = st.tabs(["Index", "Search"])
    with tab_index:
        page_index(system)
    with tab_search:
        page_search(system)


if __name__ == "__main__":
    main()

