import sqlite3

import streamlit as st

from logic import colour_name, dominant_rgb, suggest

CATEGORIES = ["top", "bottom", "jacket", "shoes", "dress"]
OCCASIONS = ["casual", "office", "wedding", "university"]
COLOURS = ["black", "white", "grey", "beige", "navy", "brown", "red", "orange",
           "yellow", "green", "blue", "purple", "pink"]
LABELS = {"a photo of a shirt or t-shirt": "top", "a photo of trousers or jeans": "bottom",
          "a photo of a jacket or coat": "jacket", "a photo of shoes": "shoes",
          "a photo of a dress": "dress"}

st.set_page_config(page_title="AI Virtual Wardrobe", page_icon="👕", layout="wide")


def db():
    con = sqlite3.connect("wardrobe.db")
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, name TEXT, "
                "category TEXT, colour TEXT, occasions TEXT, image BLOB)")
    return con


def run(sql, args=()):
    con = db()
    with con:
        rows = [dict(r) for r in con.execute(sql, args)]
    con.close()
    return rows


@st.cache_resource(show_spinner="Loading AI model (first time only)...")
def load_model():
    try:
        from transformers import pipeline
        return pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")
    except Exception:
        return None


def guess_category(data):
    model = load_model()
    if model is None:
        return None
    import io
    from PIL import Image
    result = model(Image.open(io.BytesIO(data)).convert("RGB"), candidate_labels=list(LABELS))
    return LABELS[result[0]["label"]]


st.title("👕 AI Virtual Wardrobe")
st.caption("Decide what to wear using clothes you already own.")
add, closet, outfit = st.tabs(["Add clothes", "My wardrobe", "Outfit ideas"])

with add:
    file = st.file_uploader("Upload a clothing photo", type=["jpg", "jpeg", "png"])
    if file:
        data = file.getvalue()
        try:
            detected = colour_name(dominant_rgb(data))
        except ValueError as err:
            st.error(str(err))
            st.stop()
        guess = guess_category(data)
        left, right = st.columns([1, 2])
        left.image(data)
        with right.form(f"save-{file.name}-{file.size}"):
            if guess is None:
                st.info("AI model not installed, so please choose the type yourself.")
            name = st.text_input("Name", file.name.rsplit(".", 1)[0])
            category = st.selectbox("Type", CATEGORIES, CATEGORIES.index(guess or "top"))
            colour = st.selectbox("Colour (check and correct)", COLOURS, COLOURS.index(detected))
            occasions = st.multiselect("Good for", OCCASIONS, ["casual"])
            if st.form_submit_button("Save to wardrobe"):
                run("INSERT INTO items (name, category, colour, occasions, image) VALUES (?,?,?,?,?)",
                    (name, category, colour, ",".join(occasions), data))
                st.success(f"{name} saved.")

items = run("SELECT * FROM items ORDER BY id DESC")

with closet:
    if not items:
        st.info("Your wardrobe is empty. Add a photo first.")
    cols = st.columns(4)
    for i, item in enumerate(items):
        with cols[i % 4]:
            st.image(item["image"])
            st.write(f"**{item['name']}**  \n{item['colour']} {item['category']}")
            if st.button("Delete", key=f"del{item['id']}"):
                run("DELETE FROM items WHERE id=?", (item["id"],))
                st.rerun()

with outfit:
    wearable = {i["id"]: i for i in items if i["category"] in ("top", "bottom")}
    if not wearable:
        st.info("Add at least one top and one bottom.")
    else:
        occasion = st.selectbox("Occasion", OCCASIONS)
        chosen = st.selectbox("I want to wear", list(wearable),
                              format_func=lambda k: f"{wearable[k]['name']} ({wearable[k]['colour']})")
        results = suggest(wearable[chosen], items, occasion)
        if not results:
            st.warning("No matching item is tagged for this occasion yet.")
        else:
            for col, (item, reason) in zip(st.columns(3), results):
                col.image(item["image"])
                col.write(f"**{item['name']}**  \n{reason}")
