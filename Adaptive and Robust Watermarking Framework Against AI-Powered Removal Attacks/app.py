from flask import Flask, render_template, request, send_from_directory, redirect, url_for
import torch, os, numpy as np
from PIL import Image, ImageDraw, ImageFont
from model import Encoder, Decoder
import torchvision.transforms as T

# Flask Setup
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/outputs"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Model Loading Helpers
def load_model_with_fallback(model_cls, path):
    model = model_cls().to(device)
    state = torch.load(path, map_location=device)

    # handle conv/net mismatch if any
    new_state = {}
    for k, v in state.items():
        if k.startswith("conv."):
            new_state[k.replace("conv", "net")] = v
        else:
            new_state[k] = v

    model.load_state_dict(new_state, strict=False)
    model.eval()
    return model

encoder = load_model_with_fallback(Encoder, "encoder_finetuned.pth")
decoder = load_model_with_fallback(Decoder, "decoder_finetuned.pth")

# Utilities
transform = T.Compose([T.Resize((256, 256)), T.ToTensor()])

def pil_to_tensor(path):
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0)

def tensor_to_pil(tensor):
    arr = (tensor.squeeze(0).permute(1,2,0).cpu().numpy() * 255).astype("uint8")
    return Image.fromarray(arr)

def generate_text_watermark(text="© Copyrighted Image", size=256, font_size=32):
    """Create grayscale watermark tensor from text input."""
    img = Image.new("L", (size, size), color=0)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = (size - text_w) // 2
    y = (size - text_h) // 2
    draw.text((x, y), text, fill=255, font=font)
    return T.ToTensor()(img).unsqueeze(0)

def overlay_text_on_image(image_path, text, output_path):
    """Overlay readable diagonal watermark across the image (fixed size-safe)."""
    img = Image.open(image_path).convert("RGBA")
    w, h = img.size

    # Create transparent overlay
    overlay = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)

    try:
        font = ImageFont.truetype("arial.ttf", int(min(w, h) / 8))
    except:
        font = ImageFont.load_default()

    # Create text image same size as base
    text_img = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    text_draw = ImageDraw.Draw(text_img)

    bbox = text_draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = (w - text_w) / 2
    y = (h - text_h) / 2

    # Draw text semi-transparent red
    text_draw.text((x, y), text, font=font, fill=(255, 0, 0, 90))

    # Rotate around center (keep same size)
    rotated_text = text_img.rotate(30, expand=False, resample=Image.BICUBIC)

    # Composite overlay and rotated text (now same size)
    overlay = Image.alpha_composite(overlay, rotated_text)

    # Merge overlay with original
    combined = Image.alpha_composite(img, overlay)
    combined.convert("RGB").save(output_path)

# Routes
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST" and "embed_image" in request.files:
        f = request.files["embed_image"]
        wm_text = request.form.get("wm_text", "© Copyrighted Image")

        if f:
            fname = f.filename
            in_path = os.path.join(app.config["UPLOAD_FOLDER"], fname)
            f.save(in_path)

            img_t = pil_to_tensor(in_path).to(device)
            wm_mask = generate_text_watermark(wm_text).to(device)

            with torch.no_grad():
                wm_img_raw = encoder(img_t, wm_mask)
                delta = wm_img_raw - img_t
                wm_img = (img_t + 0.03 * delta).clamp(0, 1)

            out_name = f"watermarked_{fname}"
            out_path = os.path.join(app.config["UPLOAD_FOLDER"], out_name)
            tensor_to_pil(wm_img).save(out_path)

            return render_template("index.html",
                                   original=fname,
                                   watermarked=out_name,
                                   watermark_text=wm_text)
    return render_template("index.html")

@app.route("/reveal_from_existing", methods=["POST"])
def reveal_from_existing():
    fname = request.form.get("filename")
    text = request.form.get("watermark_text", "").strip() or "© Copyrighted Image"

    if not fname:
        return redirect(url_for("index"))

    in_path = os.path.join(app.config["UPLOAD_FOLDER"], fname)

    # Create visible overlay with user-entered text
    overlay_name = f"overlay_{os.path.splitext(fname)[0]}.png"
    overlay_path = os.path.join(app.config["UPLOAD_FOLDER"], overlay_name)
    overlay_text_on_image(in_path, text, overlay_path)

    return render_template("index.html",
                           original=fname,
                           watermarked=fname,
                           overlay=overlay_name,
                           watermark_text=text)

@app.route("/static/outputs/<filename>")
def get_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

if __name__ == "__main__":
    app.run(debug=True)
