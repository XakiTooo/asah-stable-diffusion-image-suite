import base64
import inspect
import io
import sys
import types
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps


def _ensure_drawable_canvas_compat():
    """Kompatibilitas streamlit-drawable-canvas==0.8.0 pada Streamlit >= 1.40 di Google Colab."""
    def _pil_to_data_url(image, *args, **kwargs):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    if not hasattr(st, "_config") and hasattr(st, "config"):
        setattr(st, "_config", st.config)
    try:
        import streamlit.elements.image as _st_img
    except ModuleNotFoundError:
        _st_img = types.ModuleType("streamlit.elements.image")
        sys.modules["streamlit.elements.image"] = _st_img
        if hasattr(st, "elements"):
            setattr(st.elements, "image", _st_img)
    if not hasattr(_st_img, "image_to_url"):
        _st_img.image_to_url = _pil_to_data_url


_ensure_drawable_canvas_compat()
from streamlit_drawable_canvas import st_canvas
import logic

_IMG_KW = (
    {"use_container_width": True}
    if "use_container_width" in inspect.signature(st.image).parameters
    else {"use_column_width": True}
)

# Config
st.set_page_config(
    page_title="StudioAI",
    layout="wide",
    page_icon="🎨",
)


# Load Models
@st.cache_resource
def get_models():
    return logic.load_models_cached()


try:
    pipe_txt2img, pipe_inpaint = get_models()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

st.title("🎨 StudioAI: Creating Amazing Paint with Stable Diffusion")

with st.sidebar:
    st.header("⚙️ Parameters")
    # Basic
    steps = st.slider(
        "Quality Steps",
        5,
        150,
        logic.SIMPLE_STEPS,
    )
    cfg = st.slider(
        "Creativity (CFG)",
        1.0,
        20.0,
        float(logic.SIMPLE_CFG),
    )
    seed = st.number_input(
        "Seed Control",
        value=logic.SIMPLE_SEED,
        step=1,
    )

    st.divider()

    # Skilled
    st.subheader("🚀 Advanced")
    scheduler_name = st.selectbox(
        "Scheduler",
        ["Euler A", "DPM++", "DDIM"],
    )
    num_images = st.slider(
        "Batch Size (Jumlah Gambar)",
        1,
        4,
        1,
    )

    st.divider()
    if st.button("🧹 Clear Memory"):
        logic.flush_memory()
        st.toast("Memory Cleared!")

# Tab (fitur) yang tersedia
tab_gen, tab_edit = st.tabs(["✨ GENERATE", "🛠️ EDIT"])

# Tab Generate
with tab_gen:
    c1, c2 = st.columns([1, 1], gap="large")

    # Input
    with c1:
        st.subheader("Input Blueprint")
        with st.form(key="gen_form"):
            prompt = st.text_area(
                "Prompt",
                logic.DEFAULT_PROMPT,
                height=150,
            )
            neg_prompt = st.text_input(
                "Negative Prompt",
                logic.DEFAULT_NEGATIVE_PROMPT,
            )
            submit_gen = st.form_submit_button(
                "🚀 Generate",
                type="primary",
            )

        if submit_gen:
            with st.spinner("Processing Image"):
                logic.flush_memory()
                generated_list = logic.generate_image(
                    pipe_txt2img,
                    prompt,
                    neg_prompt,
                    seed,
                    steps,
                    cfg,
                    num_images,
                    scheduler_name,
                )
                st.session_state["generated_images"] = generated_list

                # Mencegah error "List has no attribute .size" di Tab Edit.
                if generated_list:
                    st.session_state["current_image"] = generated_list[0]

            st.rerun()

    # Output
    with c2:
        st.subheader("Visual Output")

        if "generated_images" in st.session_state:
            imgs = st.session_state["generated_images"]

            # Batch image: tampilkan dalam Grid 2 kolom (2x2 untuk 4 gambar)
            if len(imgs) > 1:
                cols = st.columns(2)
                for idx, img in enumerate(imgs):
                    with cols[idx % 2]:
                        st.image(
                            img,
                            caption=f"Img {idx + 1}",
                            **_IMG_KW,
                        )
                        if st.button(
                            f"Select Img {idx + 1}",
                            key=f"sel_{idx}",
                        ):
                            st.session_state["current_image"] = img
                            st.session_state["canvas_key"] = str(
                                int(st.session_state.get("canvas_key", 0)) + 1
                            )
                            st.toast(f"✅ Image {idx + 1} Selected for Editing!")
            elif len(imgs) == 1:
                st.image(
                    imgs[0],
                    caption=f"Result {imgs[0].size}",
                    **_IMG_KW,
                )
        else:
            st.info("👈 Masukkan prompt di panel kiri dan tekan Generate.")

# Tab Edit (Inpainting dan Outpainting)
with tab_edit:
    if "current_image" in st.session_state:
        source_img = st.session_state["current_image"]

        # Validasi tipe data
        if isinstance(source_img, list):
            st.warning(
                "⚠️ Terdeteksi List Gambar. Mengambil gambar pertama secara otomatis."
            )
            source_img = source_img[0]
            st.session_state["current_image"] = source_img

        W, H = source_img.size

        # Pilihan Mode
        mode = st.radio(
            "Select Mode:",
            ["Inpainting (Edit Objek)", "Outpainting (Zoom Out)"],
            horizontal=True,
        )
        st.divider()

        # Mode Inpainting
        if mode == "Inpainting (Edit Objek)":
            col_tools, col_result = st.columns([1, 1], gap="large")

            if "canvas_key" not in st.session_state:
                st.session_state["canvas_key"] = 0

            img_id = str(id(source_img))
            dynamic_key = f"canvas_{st.session_state['canvas_key']}_{img_id}"

            with col_tools:
                st.subheader("✍️ Draw Mask")
                st.caption("Warnai area yang ingin diubah dengan kuas putih.")

                canvas_w = min(W, 512)
                canvas_h = max(64, int(round(H * canvas_w / W)))
                canvas_bg = (
                    source_img
                    if (canvas_w, canvas_h) == (W, H)
                    else source_img.resize(
                        (canvas_w, canvas_h),
                        resample=Image.Resampling.LANCZOS,
                    )
                )

                canvas_result = st_canvas(
                    fill_color="rgba(255, 255, 255, 1.0)",
                    stroke_width=20,
                    stroke_color="#FFFFFF",
                    background_image=canvas_bg,
                    update_streamlit=True,
                    height=canvas_h,
                    width=canvas_w,
                    drawing_mode="freedraw",
                    key=dynamic_key,
                )

            with col_result:
                st.subheader("Settings")

                with st.form("inpaint_input"):
                    edit_prompt = st.text_area(
                        "Prompt Baru (Ganti jadi apa?)",
                        logic.DEFAULT_INPAINT_PROMPT,
                        height=110,
                    )
                    strength = st.slider(
                        "Strength (Seberapa kuat perubahannya?)",
                        0.1,
                        1.0,
                        1.0,
                    )
                    submit_inpaint = st.form_submit_button(
                        "⚡ Execute Inpainting",
                        type="primary",
                    )

                if submit_inpaint:
                    if (
                        canvas_result.image_data is not None
                        and np.max(canvas_result.image_data) > 0
                    ):
                        with st.spinner("Processing Inpainting..."):
                            logic.flush_memory()

                            # Ambil Alpha Channel dari coretan kanvas
                            mask_data = canvas_result.image_data[:, :, 3].copy()
                            mask_data[mask_data > 0] = 255
                            mask_image = Image.fromarray(
                                mask_data.astype("uint8"),
                                mode="L",
                            )

                            # Samakan ukuran mask dengan gambar asli
                            if mask_image.size != source_img.size:
                                mask_image = mask_image.resize(
                                    source_img.size,
                                    resample=Image.Resampling.NEAREST,
                                )

                            # Pertegas area mask sesuai template
                            mask_image = mask_image.filter(
                                ImageFilter.MaxFilter(15)
                            )

                            with st.expander("🕵️ Lihat Masker Final (Debug)"):
                                st.image(
                                    mask_image,
                                    caption="Masker Tajam (Tanpa Blur)",
                                    width=200,
                                )

                            try:
                                result_img = logic.run_inpainting(
                                    pipe_inpaint,
                                    source_img,
                                    mask_image,
                                    edit_prompt,
                                    strength,
                                )
                                st.session_state["current_image"] = result_img
                                st.session_state["canvas_key"] = str(
                                    int(st.session_state.get("canvas_key", 0)) + 1
                                )
                                st.success("Inpainting Selesai!")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Error pada logic: {e}")
                    else:
                        st.warning("⚠️ Silakan coret gambar terlebih dahulu!")

        # Mode Outpainting
        elif mode == "Outpainting (Zoom Out)":
            c_out_1, c_out_2 = st.columns([1, 1], gap="large")

            with c_out_1:
                st.subheader("Original")
                st.image(
                    source_img,
                    caption=f"Gambar saat ini {source_img.size}",
                    **_IMG_KW,
                )

            with c_out_2:
                st.subheader("Expansion")
                with st.form("outpaint_input"):
                    st.info(
                        f"Gambar akan diperluas {logic.ZOOM_EXPAND}px ke segala arah "
                        "menggunakan alur Zoom Out bertahap Pipeline."
                    )
                    out_prompt = st.text_area(
                        "Prompt Deskriptif (Jelaskan kelanjutan lanskap)",
                        logic.DEFAULT_OUTPAINT_PROMPT,
                        height=110,
                    )
                    submit_outpaint = st.form_submit_button(
                        "🔍 Zoom Out (Expand)",
                        type="primary",
                    )

                if submit_outpaint:
                    with st.spinner("Expanding Canvas..."):
                        logic.flush_memory()
                        try:
                            canvas_ready, mask_ready = logic.prepare_outpainting(
                                source_img,
                                expand_pixels=logic.ZOOM_EXPAND,
                            )
                            final_result = logic.run_inpainting(
                                pipe_inpaint,
                                canvas_ready,
                                mask_ready,
                                out_prompt,
                                1.0,
                            )
                            st.session_state["current_image"] = final_result
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error pada logic Outpainting: {e}")
                            st.caption(
                                "Pastikan fungsi prepare_outpainting di logic.py sudah benar."
                            )
    else:
        st.info(
            "👈 Belum ada gambar. Silakan ke Tab 'GENERATE' dan buat gambar dulu."
        )